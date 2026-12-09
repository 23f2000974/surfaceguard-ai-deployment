---
title: SurfaceGuard AI
emoji: 🔍
colorFrom: blue
colorTo: green
sdk: gradio
app_file: app.py
pinned: false
---

# SurfaceGuard AI

Industrial surface defect segmentation using the trained FPN ResNet50 and U-Net EfficientNet-B4 ensemble from Kaggle.

Upload the two `*_best.pt` checkpoints to `models/`, and `selection.json` and `run_summary.json` to `config/` before launching. GPU hardware is recommended. For files over 10 MB, use Git LFS or the Hugging Face web uploader's large-file support.
