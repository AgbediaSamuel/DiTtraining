"""
Stroke DiT v4: Channel-dimension concatenation for text + style conditioning.
Inspired by DiffInk (Pan et al., ICLR 2026): text features are fused into every
token's feature vector via channel-dim concat, not appended as separate tokens.

Key difference from v3 (sequence-dim concat):
  v3: [noisy(500) | style(500) | text(64)] = 1064 tokens, self-attn over all
  v4: [noisy(500,256) | style(500,256) | text(500,128)] concat along features
      = (500, 640) → linear → (500, 384) → transformer
  Text cannot be ignored because it's baked into every token from layer 1.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dit_v2 import SinusoidalPosEmb, DiTBlock
from iam_vocab import IAM_CHARS, CHAR_TO_IDX, PAD_IDX, UNCOND_IDX, VOCAB_SIZE, MAX_TEXT_LEN


class ContentEncoder(nn.Module):
    """Encodes text characters into position-aligned features.
    Expands short text (e.g., 5 chars) to match latent sequence length (500 tokens)
    via proportional repetition, then smooths with 1D convolutions."""
    def __init__(self, vocab_size=VOCAB_SIZE, d_text=128, max_tokens=500, kernel_size=7):
        super().__init__()
        self.max_tokens = max_tokens
        self.d_text = d_text
        self.embed = nn.Embedding(vocab_size, d_text)
        self.pad_idx = PAD_IDX
        # conv layers to smooth character boundaries (simplified ConvNeXt-V2)
        self.conv = nn.Sequential(
            nn.Conv1d(d_text, d_text, kernel_size, padding=kernel_size // 2, groups=d_text),
            nn.GroupNorm(8, d_text),
            nn.SiLU(),
            nn.Conv1d(d_text, d_text, 1),
            nn.Conv1d(d_text, d_text, kernel_size, padding=kernel_size // 2, groups=d_text),
            nn.GroupNorm(8, d_text),
            nn.SiLU(),
            nn.Conv1d(d_text, d_text, 1),
        )

    def forward(self, text_indices, text_lengths=None):
        """
        text_indices: (B, max_text_len) padded character indices
        text_lengths: (B,) actual text lengths (optional, inferred from non-pad)
        Returns: (B, max_tokens, d_text) position-aligned text features
        """
        B = text_indices.shape[0]
        device = text_indices.device

        if text_lengths is None:
            text_lengths = (text_indices != self.pad_idx).sum(dim=1).clamp(min=1)

        emb = self.embed(text_indices)  # (B, max_text_len, d_text)

        # expand each character proportionally to fill max_tokens positions
        expanded = torch.zeros(B, self.max_tokens, self.d_text, device=device)
        for b in range(B):
            tl = text_lengths[b].item()
            if tl == 0:
                continue
            chars = emb[b, :tl]  # (tl, d_text)
            # repeat each char to fill proportional positions
            positions = torch.arange(self.max_tokens, device=device)
            char_idx = (positions * tl // self.max_tokens).clamp(max=tl - 1)
            expanded[b] = chars[char_idx]

        # smooth with conv layers (residual)
        h = expanded.permute(0, 2, 1)  # (B, d_text, max_tokens)
        h = h + self.conv(h)
        return h.permute(0, 2, 1)  # (B, max_tokens, d_text)


class StrokeDiTv4(nn.Module):
    """DiT with channel-dimension concatenation for text + style conditioning.
    All three inputs (noisy, style_ref, text) share sequence length max_tokens.
    Concatenated along feature dim, then projected to d_model."""
    def __init__(self, d_z=256, d_text=128, d_model=384, num_heads=6, num_layers=6,
                 d_ff=None, max_tokens=500, vocab_size=VOCAB_SIZE, dropout=0.0):
        super().__init__()
        self.d_z = d_z
        self.d_text = d_text
        self.d_model = d_model
        self.max_tokens = max_tokens

        if d_ff is None:
            d_ff = d_model * 4

        # content encoder: text → position-aligned features
        self.content_encoder = ContentEncoder(
            vocab_size=vocab_size, d_text=d_text, max_tokens=max_tokens
        )

        # channel-dim concat projection: (d_z + d_z + d_text) → d_model
        self.input_proj = nn.Linear(d_z + d_z + d_text, d_model)

        # positional embedding (single, shared)
        self.pos_embed = nn.Parameter(torch.randn(1, max_tokens, d_model) * 0.02)

        # time conditioning
        d_cond = d_model * 4
        self.time_embed = nn.Sequential(
            SinusoidalPosEmb(d_model),
            nn.Linear(d_model, d_cond),
            nn.SiLU(),
            nn.Linear(d_cond, d_cond),
        )

        # transformer blocks
        self.blocks = nn.ModuleList([
            DiTBlock(d_model, num_heads, d_ff, d_cond, dropout)
            for _ in range(num_layers)
        ])

        # output projection
        self.final_norm = nn.LayerNorm(d_model, elementwise_affine=False)
        self.final_adaln = nn.Sequential(nn.SiLU(), nn.Linear(d_cond, 2 * d_model))
        nn.init.zeros_(self.final_adaln[1].weight)
        nn.init.zeros_(self.final_adaln[1].bias)
        self.final_proj = nn.Linear(d_model, d_z)
        nn.init.zeros_(self.final_proj.weight)
        nn.init.zeros_(self.final_proj.bias)

    def forward(self, z_noisy, t, z_ref, text_indices):
        """
        z_noisy: (B, T, d_z) noisy latent tokens
        t: (B,) diffusion timestep
        z_ref: (B, T, d_z) style reference latent tokens
        text_indices: (B, max_text_len) padded character indices
        Returns: (B, T, d_z) predicted epsilon
        """
        B, T, _ = z_noisy.shape

        # encode text to position-aligned features
        text_features = self.content_encoder(text_indices)  # (B, T, d_text)

        # channel-dim concat: [noisy | style_ref | text]
        combined = torch.cat([z_noisy, z_ref, text_features], dim=-1)  # (B, T, d_z+d_z+d_text)
        h = self.input_proj(combined)  # (B, T, d_model)

        # add positional embedding
        h = h + self.pos_embed[:, :T, :]

        # time conditioning
        cond = self.time_embed(t)

        # transformer
        for block in self.blocks:
            h = block(h, cond)

        # output
        shift, scale = self.final_adaln(cond).chunk(2, dim=-1)
        h = self.final_norm(h) * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)
        return self.final_proj(h)
