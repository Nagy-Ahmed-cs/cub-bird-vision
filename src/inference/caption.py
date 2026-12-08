"""Generate captions with a trained CaptionTransformer.

From cached features (evaluation):
    texts = captions_from_features(decoder, features, vocab, device, beam_size=3)

From images (needs the ConvNeXt checkpoint too):
    captioner, vocab, img_size = load_captioner("checkpoints/caption_transformer.pt")
    caption_images(captioner, vocab, ["bird.jpg"], img_size)   # ["a small bird with ..."]
"""

from pathlib import Path

import torch
from PIL import Image

from src.data.captions import Vocabulary
from src.data.transforms import convnext_eval_transforms
from src.models.caption_transformer import CaptionTransformer, ConvNeXtFeatures, ImageCaptioner

REPO_ROOT = Path(__file__).resolve().parents[2]
ENCODER_WEIGHTS = REPO_ROOT / "checkpoints" / "convnext_tiny_448.pt"


@torch.no_grad()
def captions_from_features(decoder, features, vocab, device, beam_size=3, batch_size=128):
    """N x 196 x 768 features (any device / dtype) -> N caption strings."""
    decoder.eval()
    texts = []
    for start in range(0, len(features), batch_size):
        batch = features[start:start + batch_size].to(device).float()
        texts += [vocab.decode(ids) for ids in decoder.generate(batch, beam_size=beam_size).tolist()]
    return texts


def load_decoder(weights, device="cpu"):
    """The trained CaptionTransformer (eval mode), its vocabulary and the checkpoint dict."""
    checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
    decoder = CaptionTransformer(**checkpoint["config"])
    decoder.load_state_dict(checkpoint["model_state_dict"])
    vocab = Vocabulary.from_dict(checkpoint["vocab"])
    return decoder.to(device).eval(), vocab, checkpoint


def load_captioner(weights, encoder_weights=None, device="cpu"):
    """ConvNeXt encoder + trained decoder, the vocabulary, and the image size."""
    decoder, vocab, checkpoint = load_decoder(weights, device)
    encoder = ConvNeXtFeatures(encoder_weights or ENCODER_WEIGHTS)
    if Path(encoder_weights or ENCODER_WEIGHTS).name != checkpoint.get("encoder"):
        print(f"warning: the decoder was trained on features of {checkpoint.get('encoder')}")
    return ImageCaptioner(encoder, decoder).to(device).eval(), vocab, checkpoint.get("img_size", 448)


@torch.no_grad()
def caption_images(captioner, vocab, images, img_size=448, beam_size=3):
    """Paths or PIL images -> caption strings."""
    device = next(captioner.decoder.parameters()).device
    transform = convnext_eval_transforms(img_size)
    images = [im if isinstance(im, Image.Image) else Image.open(im) for im in images]
    batch = torch.stack([transform(im.convert("RGB")) for im in images]).to(device)
    return [vocab.decode(ids) for ids in captioner(batch, beam_size=beam_size).tolist()]
