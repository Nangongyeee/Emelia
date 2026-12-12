# Emelia: An Exploration–Mastery–Distillation Loop for Generalizable Humanoid Locomanipulation

[![arXiv](https://img.shields.io/badge/arXiv-2612.16207-b31b1b.svg)](https://arxiv.org/abs/2612.16207)
[![Paper](https://img.shields.io/badge/Paper-PDF-e05d44)](https://arxiv.org/pdf/2612.16207)
[![Project Page](https://img.shields.io/badge/Project%20Page-Emelia-4c1)](https://nangongyeee.github.io/Emelia/)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Models%20%26%20Data-ffd21e)](https://huggingface.co/Nangongyeee/Emelia)

**Tongye Xu, Yumeng Liu, Yijun Fan, Jian Deng, Haojian Lu, Yiyi Liao, Rong Xiong, Yue Wang**  
*Zhejiang University*

<p align="center">
  <img src="docs/figures/fig1_teaser.jpg" width="100%" alt="Emelia Overview">
</p>

## Overview

**Emelia** is a trajectory-level exploration–mastery–distillation loop that jointly constructs a destination-only humanoid locomanipulation policy and its robot-executable reference library—turning sparse seeds into dense, omnidirectional whole-body skills without collecting new human demonstrations.

## Release Plan

- [x] Project Page & Paper PDF
- [x] Deployment code (`deploy/`: standalone MuJoCo `sim2sim.py` + verified Unitree G1 `real/` stack)
- [x] Robot-executable 5-task humanoid locomanipulation reference dataset (**7,556** MuJoCo-verified clips, ≥3/5 closed-loop GR tracking pass on [Hugging Face](https://huggingface.co/Nangongyeee/Emelia))
- [x] Pretrained deployment checkpoint (`GR_e16000.onnx` on [Hugging Face](https://huggingface.co/Nangongyeee/Emelia))

## Quickstart (`sim2sim` & Real G1)

See [`deploy/README.md`](deploy/README.md) for full instructions. To test `GR_e16000.onnx` in headless MuJoCo and render a video:

```bash
pip install -r deploy/requirements.txt
python deploy/download_models.py
python deploy/sim2sim.py --task largebox_carry --goal 1.2 0.3 --out demo.mp4
```

## Citation

```bibtex
@article{xu2026emelia,
  title         = {Emelia: An Exploration--Mastery--Distillation Loop for Generalizable Humanoid Locomanipulation},
  author        = {Xu, Tongye and Liu, Yumeng and Fan, Yijun and Deng, Jian and Lu, Haojian and Liao, Yiyi and Xiong, Rong and Wang, Yue},
  year          = {2026},
  eprint        = {2612.16207},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO}
}
```
