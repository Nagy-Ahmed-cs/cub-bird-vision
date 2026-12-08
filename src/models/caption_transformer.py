"""Captioning model for Task 2.2: frozen ConvNeXt-T + Transformer decoder.

Follows report/diagrams/convnext_captioning.pdf:

    image 3 x 448 x 448
      -> ConvNeXt-T stem + stages 1-4 (our CUB checkpoint, frozen)   768 x 14 x 14
      -> flatten the grid                                            196 x 768
      -> bridge: Linear 768 -> 512 + LayerNorm + learned 2D position  196 x 512  = memory
    caption so far (T tokens)
      -> word embedding + learned 1D position                          T x 512
      -> 4 pre-LN decoder layers: masked self-attention,
         cross-attention to the memory, feed-forward (GELU)            T x 512
      -> LayerNorm -> Linear 512 -> |V| (tied to the word embedding)  T x |V|

`ConvNeXtFeatures` is the frozen encoder; it is run once per image to cache
features (src/data/caption_data.py). `CaptionTransformer` is everything that
trains: the bridge and the decoder. `ImageCaptioner` puts the two together
for inference on raw images.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.convnext import build_convnext

CONVNEXT_NAME = "convnext_tiny.fb_in22k_ft_in1k"


class ConvNeXtFeatures(nn.Module):
    """ConvNeXt-T without pooling and head: normalized RGB -> B x (H/32 * W/32) x 768.

    weights: our CUB classifier checkpoint (checkpoints/convnext_tiny_448.pt).
    Always frozen and in eval mode (no drop path).
    """

    def __init__(self, weights):
        super().__init__()
        checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
        state_dict = checkpoint.get("model_state_dict", checkpoint)
        state_dict = {k.removeprefix("module."): v for k, v in state_dict.items()}
        convnext = build_convnext(checkpoint.get("model_name", CONVNEXT_NAME), num_classes=200,
                                  drop_path=0.0, pretrained=False)
        convnext.load_state_dict(state_dict)

        self.img_size = checkpoint.get("img_size", 448)
        self.stem, self.stages = convnext.stem, convnext.stages
        self.requires_grad_(False)
        self.eval()

    def train(self, mode=True):
        return super().train(False)   # stays in eval mode

    @torch.no_grad()
    def forward(self, x):
        x = self.stages(self.stem(x))        # B x 768 x 14 x 14
        return x.flatten(2).transpose(1, 2)  # B x 196 x 768 (row by row)


class CaptionTransformer(nn.Module):
    """Bridge + Transformer decoder. Input: cached features and token ids."""

    def __init__(self, vocab_size, feature_dim=768, grid=14, d_model=512, heads=8, layers=4,
                 ff_dim=2048, dropout=0.1, max_len=27, pad_id=0, bos_id=2, eos_id=3):
        super().__init__()
        self.config = dict(vocab_size=vocab_size, feature_dim=feature_dim, grid=grid, d_model=d_model,
                           heads=heads, layers=layers, ff_dim=ff_dim, dropout=dropout, max_len=max_len,
                           pad_id=pad_id, bos_id=bos_id, eos_id=eos_id)
        self.max_len, self.pad_id, self.bos_id, self.eos_id = max_len, pad_id, bos_id, eos_id

        # ---- bridge: CNN features -> decoder width, plus where each cell is in the grid
        self.bridge = nn.Sequential(nn.Linear(feature_dim, d_model), nn.LayerNorm(d_model))
        self.row_pos = nn.Parameter(torch.randn(grid, 1, d_model) * 0.02)
        self.col_pos = nn.Parameter(torch.randn(1, grid, d_model) * 0.02)

        # ---- decoder
        self.embed = nn.Embedding(vocab_size, d_model)
        self.pos = nn.Embedding(max_len, d_model)
        self.dropout = nn.Dropout(dropout)
        layer = nn.TransformerDecoderLayer(d_model, heads, ff_dim, dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.decoder = nn.TransformerDecoder(layer, layers, norm=nn.LayerNorm(d_model))
        self.out = nn.Linear(d_model, vocab_size, bias=False)
        nn.init.normal_(self.embed.weight, std=0.02)
        nn.init.normal_(self.pos.weight, std=0.02)
        self.out.weight = self.embed.weight   # weight tying

    # ------------------------------------------------------------ forward

    def encode(self, features):
        """B x 196 x 768 features -> B x 196 x 512 memory."""
        grid_pos = (self.row_pos + self.col_pos).flatten(0, 1)   # 196 x 512, row by row
        return self.dropout(self.bridge(features.float()) + grid_pos)

    def decode(self, memory, tokens):
        """Logits for the next word at every position: B x T x |V|."""
        T = tokens.shape[1]
        x = self.embed(tokens) + self.pos(torch.arange(T, device=tokens.device))
        causal = torch.triu(torch.ones(T, T, dtype=torch.bool, device=tokens.device), diagonal=1)
        x = self.decoder(self.dropout(x), memory, tgt_mask=causal, tgt_is_causal=True,
                         tgt_key_padding_mask=tokens == self.pad_id)
        return self.out(x)

    def forward(self, features, tokens):
        """Teacher forcing: `tokens` is <bos> + caption (shifted right)."""
        return self.decode(self.encode(features), tokens)

    # ------------------------------------------------------------ generation

    @torch.no_grad()
    def generate(self, features, beam_size=1, max_len=None, length_penalty=0.7):
        """Token ids (B x <= max_len, starting with <bos>) for a batch of features.

        beam_size 1 is greedy. With beams, the finished captions are ranked by
        log-probability / length ** length_penalty, so that short captions are
        not favoured just because they multiply fewer probabilities.
        """
        memory = self.encode(features)
        max_len = max_len or self.max_len
        if beam_size == 1:
            return self._greedy(memory, max_len)
        return self._beam(memory, beam_size, max_len, length_penalty)

    def _greedy(self, memory, max_len):
        B = memory.shape[0]
        tokens = torch.full((B, 1), self.bos_id, dtype=torch.long, device=memory.device)
        done = torch.zeros(B, dtype=torch.bool, device=memory.device)
        for _ in range(max_len - 1):
            next_word = self.decode(memory, tokens)[:, -1].argmax(-1)
            next_word = next_word.masked_fill(done, self.pad_id)
            tokens = torch.cat([tokens, next_word[:, None]], dim=1)
            done |= next_word == self.eos_id
            if done.all():
                break
        return tokens

    def _beam(self, memory, k, max_len, length_penalty):
        B, device = memory.shape[0], memory.device
        memory = memory.repeat_interleave(k, dim=0)                 # (B*k) x 196 x d
        tokens = torch.full((B * k, 1), self.bos_id, dtype=torch.long, device=device)
        scores = torch.full((B, k), float("-inf"), device=device)
        scores[:, 0] = 0.0                                          # one live beam at the start
        done = torch.zeros(B * k, dtype=torch.bool, device=device)
        lengths = torch.ones(B * k, device=device)

        for _ in range(max_len - 1):
            logp = F.log_softmax(self.decode(memory, tokens)[:, -1].float(), dim=-1)   # (B*k) x V
            # A finished beam can only continue with <pad>, at no cost.
            logp[done] = float("-inf")
            logp[done, self.pad_id] = 0.0
            V = logp.shape[-1]
            candidates = (scores.view(-1, 1) + logp).view(B, k * V)
            scores, flat = candidates.topk(k, dim=-1)              # B x k
            parent = (flat // V) + torch.arange(B, device=device)[:, None] * k
            word = (flat % V).view(-1)
            parent = parent.view(-1)

            tokens = torch.cat([tokens[parent], word[:, None]], dim=1)
            was_done = done[parent]
            lengths = lengths[parent] + (~was_done).float()
            done = was_done | (word == self.eos_id)
            if done.all():
                break

        normalized = scores.view(-1) / lengths.pow(length_penalty)
        best = normalized.view(B, k).argmax(-1) + torch.arange(B, device=device) * k
        return tokens[best]


class ImageCaptioner(nn.Module):
    """Frozen ConvNeXt + trained CaptionTransformer: normalized images -> token ids."""

    def __init__(self, encoder, decoder):
        super().__init__()
        self.encoder, self.decoder = encoder, decoder

    @torch.no_grad()
    def forward(self, images, beam_size=3):
        return self.decoder.generate(self.encoder(images), beam_size=beam_size)


def count_parameters(module):
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def grid_size(num_cells):
    side = math.isqrt(num_cells)
    assert side * side == num_cells, f"feature map is not square: {num_cells} cells"
    return side
