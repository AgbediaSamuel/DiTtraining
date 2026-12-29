# DiTtraining

Companion artifact and [full paper (`report.pdf`)](report.pdf) for a dual-architecture handwriting-generation study:
an Image DiT (pixel-space, NIST SD19) and a Stroke DiT (latent-space, IAM-OnDB)
with CTC-aware InkVAE for text conditioning.

## Repository structure

```
DiTtraining/
├── report.pdf           Full 42-page paper ("Handwriting Generation with
│                        Diffusion Transformers").
├── code/
│   ├── architectures/   Model files: Image DiT, InkVAE (v1, v2),
│   │                    Stroke DiT (v1–v4), U-ViT variant.
│   ├── training/        Per-model training loops, joint InkVAE+CTC pipeline,
│   │                    sampling/eval harnesses.
│   └── utils/           IAM-OnDB parser, augmentation pipeline,
│                        NIST SD19 zip-to-npz converter, sweep harnesses,
│                        monitoring helpers.
├── logs/                Per-experiment training logs referenced by Appendix D
│                        of the report.
└── samples/             Generated handwriting samples and architecture-diagram
                         renders.
```

## Reproducing the headline results

All training was performed on a Lambda Cloud GH200 480GB instance.
The numbers cited in the paper are produced by:

| Result | Script | Log file |
|---|---|---|
| Image DiT 128×128 (val 0.0015) | `code/training/train_image_dit.py`, then `resume_image_dit.py` to recover from the EMA-decay bug | `logs/resume_image_dit.log` |
| InkVAE v2 (NLL = −8.25 recon-only / −8.80 CTC-aware) | `code/training/train_full_pipeline.py` for the InkVAE phase | `logs/sweep_ink_vae_v2.log` |
| InkVAE + CTC, 76.2% character accuracy | `code/training/train_ink_vae_ctc.py` run as a 7-phase freeze/unfreeze schedule | `logs/train_inkvae_ctc_freeze.log` |
| Stroke DiT v4 (channel-dim conditioning) | `code/training/train_stroke_v4.py` | `logs/train_stroke_v4.log` |
