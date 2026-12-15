"""Benchmark for Task 2.2: an open-source captioner on our test split, scored with our metrics.

BLIP (Li et al. 2022, "BLIP: Bootstrapping Language-Image Pre-training") is a
ViT image encoder + BERT-style text decoder, pretrained on ~129M web
image-text pairs and fine-tuned for captioning on COCO. It is used zero-shot:
it has never seen a CUB caption. For a fair comparison it gets:

    the same images     the test split of src/data/caption_data.py
    the same references the cleaned 10 captions per image (load_captions)
    the same cleaning   its output goes through clean_caption, like the references
    the same metrics    caption_scores: BLEU-1..4, ROUGE-L, CIDEr-D
    the same decoding   beam search, beam 3 by default

Expect it to score lower: COCO captions describe the scene ("a bird sitting
on a branch"), CUB references describe the plumage part by part ("this bird
has a red crown and black wings"). A text prompt steers the style: with
--prompt "this bird has" BLIP continues that sentence, and the prompt words
count as part of the caption, as they would for any reader.

    python -m src.cli benchmark --task captioning --model blip-base --split test
    python -m src.cli benchmark --task captioning --model blip-base --prompt "this bird has"
"""

import torch
from tqdm.auto import tqdm

from src.data.captions import MAX_WORDS, clean_caption

MODELS = {
    "blip-base": "Salesforce/blip-image-captioning-base",     # ~250M parameters
    "blip-large": "Salesforce/blip-image-captioning-large",   # ~470M parameters
}


def load_blip(model, device):
    """(processor, model) for a key of MODELS or any Hugging Face BLIP captioning id."""
    from transformers import BlipForConditionalGeneration, BlipProcessor

    name = MODELS.get(model, model)
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    processor = BlipProcessor.from_pretrained(name)
    blip = BlipForConditionalGeneration.from_pretrained(name, torch_dtype=dtype).to(device).eval()
    return processor, blip


@torch.no_grad()
def blip_captions(processor, blip, images, device, prompt=None, beam_size=3, batch_size=32,
                  max_new_tokens=2 * MAX_WORDS):
    """PIL images -> cleaned caption strings (lower-case, no punctuation), in order.

    max_new_tokens counts word pieces, so it allows about MAX_WORDS words.
    """
    dtype = next(blip.parameters()).dtype
    texts = []
    for start in tqdm(range(0, len(images), batch_size), desc="BLIP", leave=False):
        batch = [im.convert("RGB") for im in images[start:start + batch_size]]
        text = [prompt] * len(batch) if prompt else None
        inputs = processor(images=batch, text=text, return_tensors="pt")
        # pixels in the model's dtype (fp16 on GPU); token ids stay integers
        inputs = {k: v.to(device, dtype) if v.is_floating_point() else v.to(device) for k, v in inputs.items()}
        out = blip.generate(**inputs, num_beams=beam_size, max_new_tokens=max_new_tokens)
        texts += [clean_caption(t) for t in processor.batch_decode(out, skip_special_tokens=True)]
    return texts


class _LazyImages:
    """The image column of a Hugging Face split, decoded one slice at a time."""

    def __init__(self, split):
        self.split = split

    def __len__(self):
        return len(self.split)

    def __getitem__(self, s):
        return self.split[s]["image"]


def run_blip_benchmark(model="blip-base", split="test", device=None, prompt=None, beam_size=3,
                       batch_size=32, limit=None):
    """(ids, captions, references, scores) of BLIP on a CUB split.

    limit: only the first `limit` images, for a quick check.
    """
    from src.data.caption_data import caption_splits, load_captions
    from src.evaluation.caption_metrics import caption_scores

    device = torch.device(device) if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cub = caption_splits()
    references = load_captions(cub)[split]
    data = cub[split] if limit is None else cub[split].select(range(min(limit, len(cub[split]))))
    ids = list(data["id"])

    processor, blip = load_blip(model, device)
    hyps = blip_captions(processor, blip, _LazyImages(data), device, prompt, beam_size, batch_size)
    refs = [references[i] for i in ids]
    return ids, hyps, refs, caption_scores(hyps, refs)
