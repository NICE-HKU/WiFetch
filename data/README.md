# AirCopBench workloads

The paper uses AirCopBench multi-drone visual questions and synthesized counting scenes. The public [AirCopBench dataset](https://huggingface.co/datasets/EasonFan/AirCopBench) is pinned to revision `c82dc24d185f841f2854f6efc37fc67b3e62f22b`. Credit Zha et al., [AirCopBench](https://arxiv.org/abs/2511.11025), for the source questions and images. Original data and model resources retain their upstream terms.

The released [split records](splits/) group questions by their underlying views and partition groups 70/15/15. The simulator reads derived utilities from `e0/results/`. Download the original images only for new model predictions or live transport:

```bash
hf download EasonFan/AirCopBench --repo-type dataset --revision c82dc24d185f841f2854f6efc37fc67b3e62f22b --local-dir data/aircopbench_raw/hf
```

With an existing copy, point `WIFETCH_IMAGES` at its dataset root. The inference code uses the paths in each split record relative to this directory. The [view inventory](inventory.csv) and [split construction script](scripts/inventory.py) record the grouping used in the paper.
