import unittest

import torch

from src.data.caption_data import CaptionPairs
from src.data.captions import Vocabulary, clean_caption, split_captions
from src.evaluation.caption_metrics import cider_d, corpus_bleu, rouge_l
from src.models.caption_transformer import CaptionTransformer
from src.training.captioning.caption_train import run_epoch


class TestCaptionText(unittest.TestCase):

    def test_split_drops_trailing_empty_caption(self):
        description = "first caption.\nsecond caption\n"
        self.assertEqual(split_captions(description), ["first caption.", "second caption"])

    def test_clean_fixes_audit_flaws(self):
        cases = {
            "this��bird��has": "this bird has",          # mis-encoded spaces
            "a long beak, white face.": "a long beak white face",            # punctuation
            "it's color and the bird's beak": "its color and the birds beak",  # no stray "s"
            "black & white": "black and white",
            "a gray bird with retrices": "a grey bird with rectrices",       # spelling map
            "with agrayish body": "with a greyish body",                     # glued word
            '"quoted"  caption ': "quoted caption",
        }
        for raw, expected in cases.items():
            self.assertEqual(clean_caption(raw), expected, raw)


class TestVocabulary(unittest.TestCase):

    def setUp(self):
        self.vocab = Vocabulary.build(["a red bird", "a blue bird", "a bird"], min_freq=2)

    def test_specials_and_frequency_order(self):
        self.assertEqual(self.vocab.itos, ["<pad>", "<unk>", "<bos>", "<eos>", "a", "bird"])

    def test_encode_decode(self):
        ids = self.vocab.encode("a red bird")
        self.assertEqual(ids, [2, 4, 1, 5, 3])                     # red -> <unk>
        self.assertEqual(self.vocab.decode(ids + [0, 0]), "a <unk> bird")
        self.assertEqual(len(self.vocab.encode("a " * 40, max_words=25)), 27)

    def test_round_trip(self):
        self.assertEqual(Vocabulary.from_dict(self.vocab.to_dict()).itos, self.vocab.itos)


class TestCaptionPairs(unittest.TestCase):

    def test_one_row_per_caption_padded(self):
        vocab = Vocabulary(["a", "bird"])
        pairs = CaptionPairs([10, 20], {20: ["a bird", "bird"], 10: ["a"]}, vocab, max_words=3)
        self.assertEqual(len(pairs), 3)
        row, tokens = pairs[0]
        self.assertEqual(int(row), 1)                              # id 20 is feature row 1
        self.assertEqual(tokens.tolist(), [2, 4, 5, 3, 0])


class TestMetrics(unittest.TestCase):

    def test_perfect_match(self):
        refs = [["a small red bird with a black beak"]]
        scores = corpus_bleu(["a small red bird with a black beak"], refs)
        self.assertAlmostEqual(scores["bleu4"], 1.0)
        self.assertAlmostEqual(rouge_l("a small red bird", ["a small red bird"]), 1.0)

    def test_known_values(self):
        # 3 of 4 unigrams, 1 of 3 bigrams match; same length, so no brevity penalty
        scores = corpus_bleu(["the red bird flies"], [["a red bird sits", "the bird"]])
        self.assertAlmostEqual(scores["bleu1"], 0.75)
        self.assertAlmostEqual(scores["bleu2"], (0.75 * 1 / 3) ** 0.5)
        self.assertEqual(rouge_l("x y", ["a b"]), 0.0)

    def test_cider_perfect_match(self):
        # no word shared between the images, every n-gram order present: cosine 1 for n = 1..4
        refs = [["a small red bird"], ["the blue fish swims"]]
        self.assertAlmostEqual(cider_d(["a small red bird", "the blue fish swims"], refs), 10.0)
        self.assertEqual(cider_d(["the blue fish swims", "a small red bird"], refs), 0.0)

    def test_cider_ignores_ngrams_every_image_shares(self):
        # "this bird is" is in the references of every image: IDF 0, so no credit
        refs = [["this bird is red"], ["this bird is blue"]]
        self.assertEqual(cider_d(["this bird is", "this bird is"], refs), 0.0)
        self.assertGreater(cider_d(["this bird is red", "this bird is blue"], refs), 0.0)


class TestCaptionTransformer(unittest.TestCase):

    def setUp(self):
        torch.manual_seed(0)
        self.model = CaptionTransformer(vocab_size=30, feature_dim=16, grid=3, d_model=32, heads=4,
                                        layers=2, ff_dim=64, max_len=8).eval()
        self.features = torch.randn(2, 9, 16)

    def test_forward_shape(self):
        tokens = torch.randint(4, 30, (2, 6))
        self.assertEqual(self.model(self.features, tokens).shape, (2, 6, 30))

    def test_future_tokens_do_not_change_earlier_logits(self):
        tokens = torch.randint(4, 30, (1, 6))
        changed = tokens.clone()
        changed[0, 4:] = torch.randint(4, 30, (2,))
        a = self.model(self.features[:1], tokens)
        b = self.model(self.features[:1], changed)
        self.assertTrue(torch.allclose(a[:, :4], b[:, :4], atol=1e-5))
        self.assertFalse(torch.allclose(a[:, 4:], b[:, 4:]))

    def test_output_tied_to_embedding(self):
        self.assertIs(self.model.out.weight, self.model.embed.weight)

    def test_generate(self):
        for beam in (1, 3):
            out = self.model.generate(self.features, beam_size=beam)
            self.assertEqual(out.shape[0], 2)
            self.assertLessEqual(out.shape[1], 8)
            self.assertTrue((out[:, 0] == self.model.bos_id).all())


class TestFlipFeatures(unittest.TestCase):

    def test_training_with_flipped_features_leaves_the_cache_unchanged(self):
        torch.manual_seed(0)
        vocab = Vocabulary(["a", "bird"])
        pairs = CaptionPairs([10, 20], {10: ["a bird"], 20: ["bird"]}, vocab, max_words=3)
        loader = torch.utils.data.DataLoader(pairs, batch_size=2)
        model = CaptionTransformer(len(vocab), feature_dim=8, grid=2, d_model=16, heads=2, layers=1,
                                   ff_dim=32, max_len=5)
        features, flipped = torch.zeros(2, 4, 8), torch.ones(2, 4, 8)
        optimizer = torch.optim.AdamW(model.parameters())
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0)
        scaler = torch.amp.GradScaler("cuda", enabled=False)
        loss = run_epoch(model, loader, features, torch.device("cpu"), vocab.pad_id, optimizer,
                         scheduler, scaler, flipped=flipped)
        self.assertTrue(loss > 0)
        self.assertTrue((features == 0).all())


class _FakeProcessor:
    """Stands in for BlipProcessor: records the prompts, decodes token ids to fixed texts."""

    def __init__(self):
        self.prompts = []

    def __call__(self, images, text=None, return_tensors="pt"):
        self.prompts.append(text)
        return {"pixel_values": torch.zeros(len(images), 3, 4, 4),
                "input_ids": torch.ones(len(images), 2, dtype=torch.long)}

    def batch_decode(self, ids, skip_special_tokens=True):
        return [f"This bird has a Red crown, {int(i[0])}." for i in ids]


class _FakeBlip(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.zeros(1))
        self.seen = 0

    def generate(self, pixel_values, input_ids=None, **kwargs):
        self.assertions = (pixel_values.dtype, input_ids.dtype)
        n = len(pixel_values)
        out = torch.arange(self.seen, self.seen + n).unsqueeze(1)
        self.seen += n
        return out


class TestBlipBenchmark(unittest.TestCase):

    def test_captions_are_cleaned_batched_and_in_order(self):
        from PIL import Image
        from src.evaluation.caption_benchmark import blip_captions

        processor, blip = _FakeProcessor(), _FakeBlip()
        images = [Image.new("L", (8, 8)) for _ in range(5)]            # grayscale -> RGB inside
        texts = blip_captions(processor, blip, images, torch.device("cpu"), prompt="this bird has",
                              batch_size=2)
        self.assertEqual(texts, [f"this bird has a red crown {i}" for i in range(5)])
        self.assertEqual([len(p) for p in processor.prompts], [2, 2, 1])  # one prompt per image
        self.assertEqual(blip.assertions, (torch.float32, torch.long))  # ids not cast to float

    def test_no_prompt(self):
        from PIL import Image
        from src.evaluation.caption_benchmark import blip_captions

        processor = _FakeProcessor()
        blip_captions(processor, _FakeBlip(), [Image.new("RGB", (8, 8))], torch.device("cpu"))
        self.assertEqual(processor.prompts, [None])


if __name__ == "__main__":
    unittest.main()
