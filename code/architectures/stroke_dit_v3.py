"""
Stroke DiT v3: Text + Style conditioned diffusion on latent token sequences.
Adds text conditioning to v2's style reference conditioning.
Text encoder: nn.Embedding(81, d_model) + positional encoding.
Architecture: transformer attends over [noisy_latent | style_ref | text_content].
Epsilon prediction (validated in v2 epsilon experiments).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dit_v2 import SinusoidalPosEmb, DiTBlock


from iam_vocab import IAM_CHARS, CHAR_TO_IDX, PAD_IDX, UNCOND_IDX, VOCAB_SIZE, MAX_TEXT_LEN, text_to_indices  # IAM max is 63, pad to 64


def text_to_indices(text, max_len=MAX_TEXT_LEN):
    """Convert text string to padded index tensor."""
    indices = [CHAR_TO_IDX.get(c, PAD_IDX) for c in text[:max_len]]
    # pad to max_len
    while len(indices) < max_len:
        indices.append(PAD_IDX)
    return indices


class StrokeDiTv3(nn.Module):
    """DiT for stroke latent generation with style reference + text conditioning.
    Processes concatenated [noisy_tokens, style_ref_tokens, text_tokens]."""
    def __init__(self, d_z=256, d_model=384, num_heads=6, num_layers=6,
                 d_ff=None, max_tokens=500, vocab_size=VOCAB_SIZE,
                 max_text_len=MAX_TEXT_LEN, dropout=0.0):
        super().__init__()
        self.d_z = d_z
        self.d_model = d_model
        self.max_tokens = max_tokens
        self.max_text_len = max_text_len
        self.vocab_size = vocab_size

        if d_ff is None:
            d_ff = d_model * 4

        # project latent tokens to model dim
        self.z_proj = nn.Linear(d_z, d_model)
        self.ref_proj = nn.Linear(d_z, d_model)

        # text embedding
        self.text_embed = nn.Embedding(vocab_size, d_model)

        # positional embeddings (separate for each token type)
        self.pos_embed = nn.Parameter(torch.randn(1, max_tokens, d_model) * 0.02)
        self.ref_pos_embed = nn.Parameter(torch.randn(1, max_tokens, d_model) * 0.02)
        self.text_pos_embed = nn.Parameter(torch.randn(1, max_text_len, d_model) * 0.02)

        # token type embedding (content=0, reference=1, text=2)
        self.type_embed = nn.Embedding(3, d_model)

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

        # final projection (only for content tokens)
        self.final_norm = nn.LayerNorm(d_model, elementwise_affine=False)
        self.final_adaln = nn.Sequential(nn.SiLU(), nn.Linear(d_cond, 2 * d_model))
        nn.init.zeros_(self.final_adaln[1].weight)
        nn.init.zeros_(self.final_adaln[1].bias)
        self.final_proj = nn.Linear(d_model, d_z)
        nn.init.zeros_(self.final_proj.weight)
        nn.init.zeros_(self.final_proj.bias)

    def forward(self, z_noisy, t, z_ref, ref_len, text_indices):
        """
        z_noisy: (B, T, d_z) noisy latent tokens
        t: (B,) diffusion timestep
        z_ref: (B, T, d_z) style reference latent tokens
        ref_len: (B,) reference lengths
        text_indices: (B, max_text_len) padded character indices
        """
        B, T, _ = z_noisy.shape
        device = z_noisy.device

        # project and add positional + type embeddings
        h_content = (self.z_proj(z_noisy)
                     + self.pos_embed[:, :T, :]
                     + self.type_embed(torch.zeros(B, T, device=device, dtype=torch.long)))

        h_ref = (self.ref_proj(z_ref)
                 + self.ref_pos_embed[:, :T, :]
                 + self.type_embed(torch.ones(B, T, device=device, dtype=torch.long)))

        h_text = (self.text_embed(text_indices)
                  + self.text_pos_embed[:, :self.max_text_len, :]
                  + self.type_embed(torch.full((B, self.max_text_len), 2, device=device, dtype=torch.long)))

        # concatenate: [content_tokens, ref_tokens, text_tokens]
        h = torch.cat([h_content, h_ref, h_text], dim=1)  # (B, 2T + max_text_len, d_model)

        # time conditioning
        cond = self.time_embed(t)

        # transformer
        for block in self.blocks:
            h = block(h, cond)

        # extract only content tokens
        h = h[:, :T, :]

        # final adaln + projection
        gamma, beta = self.final_adaln(cond).chunk(2, dim=-1)
        h = self.final_norm(h) * (1 + gamma.unsqueeze(1)) + beta.unsqueeze(1)
        return self.final_proj(h)  # (B, T, d_z) -- predicted epsilon
