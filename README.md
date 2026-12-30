<div align="center">

## RGB-Event Object Detection Across Operating Frequencies via Reliability-Supervised Routing and Asymmetric-Resolution Fusion

Peijun Shi, Jiannan Zhao, Xiujin Zhu, Zhenguo Lao, Chee-Onn Chow, Wei Ru Wong

Universiti Malaya · Guangxi University · University of Lincoln

[![arXiv](https://img.shields.io/badge/arXiv-2610.26090-b31b1b.svg)](https://arxiv.org/abs/2610.26090)

</div>

> Submitted to *IEEE Transactions on Image Processing*.

## Overview

An RGB-event detector can decide between two frames, because events keep arriving while the next frame is still on its way. The faster it decides, the sparser the events of each decision become, and the reliability of the events relative to the frame changes over the scene and over time. ERA-Det fuses the two sensors by this relative reliability. Reliability-supervised routing predicts a fusion weight at every location and learns it from the losses of two single-modality classifiers, which are used only in training. Asymmetric-resolution fusion keeps the events on the grid of the base detector, encodes the frame at its native resolution and pools every feature level onto the event grid, so all weights of the base detector load unchanged. The code in this repository fine-tunes ERA-Det, its ablations and its baselines from the released FlexEvent weights and runs the evaluations of the paper on the DSEC-Det, PKU-DDD17-Car and PKU-DAVIS-SOD datasets.

<p align="center">
  <img src="assets/framework.png" alt="Architecture of ERA-Det" width="100%">
</p>

## Reproduce the results

### 1. Environment

```bash
git clone https://github.com/Peijun1122/ERA-Det.git
cd ERA-Det
conda create -n era-det python=3.12 -y
conda activate era-det
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
CUDA_VISIBLE_DEVICES= pip install --no-build-isolation \
  "git+https://github.com/facebookresearch/detectron2.git@02b5c4e295e990042a714712c21dc79b731e8833"
```

The experiments of the paper ran on NVIDIA RTX 6000D GPUs with PyTorch 2.8 and Python 3.12. The empty `CUDA_VISIBLE_DEVICES` builds detectron2 without its CUDA operators, which this code does not use.

Every model starts from the [released weights of FlexEvent](https://huggingface.co/datasets/dylanorange/FlexEvent/tree/main/checkpoints):

```bash
mkdir -p checkpoints
for model in flexevent_2class_global flexevent_8class_global; do
  wget -P checkpoints https://huggingface.co/datasets/dylanorange/FlexEvent/resolve/main/checkpoints/$model.pth
done
```

Two checks run on a CPU in about a minute, without a dataset. Each ends with `all checks passed`.

```bash
python tests/check_data.py
python tests/check_model.py
```

### 2. Data

DSEC-Det is prepared as described by [DSEC-Detection](https://github.com/uzh-rpg/dsec-det), including its [DSEC-extra](https://github.com/uzh-rpg/dsec-det#dsec-extra) sequences and [remapped images](https://github.com/uzh-rpg/dsec-det#remapped-images). Link the result as `datasets/DSEC`, where every sequence has this layout:

```
datasets/DSEC/{train,test}/<sequence>/
├── images/timestamps.txt
├── images/left/distorted/*.png
├── events/left/events.h5
└── object_detections/left/tracks.npy
```

Then write the events at half resolution, `events/left/events_2x.h5`, for every sequence. The frame caches of the last command are optional: they need 65 GB and spare the decoding of the PNG files during training.

```bash
for sequence in datasets/DSEC/{train,test}/*; do
  python scripts/downsample_events.py "$sequence/events/left/events.h5" "$sequence/events/left/events_2x.h5"
done
python scripts/cache_frames.py --root datasets/DSEC
```

[PKU-DDD17-Car](https://www.pkuml.org/resources/pku-ddd17-car.html) is used as distributed, with the folders `aps_images/`, `dvs_events/` and `labels/`. The check ends with `PKU-DDD17-Car complete`.

```bash
python scripts/prepare_ddd17.py --root datasets/PKU-DDD17-CAR
```

PKU-DAVIS-SOD is converted from the PKU-H5 release, which the README of [FAOD](https://github.com/Hatins/FAOD-master) links. The conversion resumes after an interruption and ends with `PKU-DAVIS-SOD converted`.

```bash
python scripts/prepare_sod.py --src /path/to/PKU-H5 --out datasets/PKU-DAVIS-SOD
```

### 3. Training

One command trains one model with one seed on one GPU:

```bash
python train.py recipe=era_det seed=0 hardware.gpus=0
```

| Recipe | Model | Initial weights |
|---|---|---|
| `era_det` | ERA-Det | FlexEvent, two classes |
| `flexevent_arf` | FlexEvent with asymmetric-resolution fusion, which is ERA-Det without routing | FlexEvent, two classes |
| `flexevent_ft` | FlexEvent fine-tuned at its original resolution | FlexEvent, two classes |
| `era_det_no_local` | ERA-Det with one fusion weight per sample | FlexEvent, two classes |
| `era_det_no_supervision` | ERA-Det without the supervision of the router | FlexEvent, two classes |
| `era_det_no_statistics` | ERA-Det without the observation statistics | FlexEvent, two classes |
| `era_det_8class`, `flexevent_arf_8class` | the first two models under the eight-class protocol | FlexEvent, eight classes |
| `ddd17_era_det`, `ddd17_flexevent_arf` | the first two models on PKU-DDD17-Car | `era_det`, `flexevent_arf` |
| `ddd17_flexevent` | FlexEvent on PKU-DDD17-Car | FlexEvent, two classes |
| `sod_era_det`, `sod_flexevent_arf` | the first two models on PKU-DAVIS-SOD | `era_det_8class`, `flexevent_arf_8class` |
| `sod_flexevent` | FlexEvent on PKU-DAVIS-SOD | FlexEvent, eight classes |

The paper trains the three ablations of routing with seed 0 and every other model with the seeds 0, 1 and 2:

```bash
for recipe in era_det_no_local era_det_no_supervision era_det_no_statistics; do
  python train.py recipe=$recipe seed=0
done
for seed in 0 1 2; do
  for recipe in era_det flexevent_arf flexevent_ft era_det_8class flexevent_arf_8class; do
    python train.py recipe=$recipe seed=$seed
  done
  for model in era_det flexevent_arf; do
    start=$(ls outputs/${model}_s$seed/checkpoints/step=*.ckpt)
    python train.py dataset=ddd17 recipe=ddd17_$model seed=$seed "training.init_checkpoint='$start'"
    start=$(ls outputs/${model}_8class_s$seed/checkpoints/step=*.ckpt)
    python train.py dataset=sod recipe=sod_$model seed=$seed "training.init_checkpoint='$start'"
  done
  python train.py dataset=ddd17 recipe=ddd17_flexevent seed=$seed
  python train.py dataset=sod recipe=sod_flexevent seed=$seed
done
```

A run writes to `outputs/<recipe>_s<seed>/`. Its `checkpoints/step=<N>.ckpt` is the model to evaluate: the best one on the validation split of DSEC-Det, and the last one on the two PKU datasets, which are trained without validation. An interrupted run continues when `resume=outputs/<recipe>_s<seed>/checkpoints/last.ckpt` is added to its command. A DSEC-Det model trains in two to three hours on one RTX 6000D and needs about 35 GB of GPU memory, a PKU-DAVIS-SOD model about 50 GB. `hardware.num_workers.train` sets the data loading processes, 16 by default.

### 4. Evaluation

On DSEC-Det, a model runs through the Global and the interframe evaluation:

```bash
recipe=era_det; seed=0
checkpoint=$(ls outputs/${recipe}_s$seed/checkpoints/step=*.ckpt)
python test_global.py recipe=$recipe "checkpoint='$checkpoint'" results_file=results/${recipe}_s${seed}_global.json
python test_interframe.py recipe=$recipe "checkpoint='$checkpoint'" results_file=results/${recipe}_s${seed}_interframe.json
python scripts/routing_weights.py --recipe $recipe --checkpoint "$checkpoint" --out results/${recipe}_s${seed}_routing.json
python scripts/benchmark.py --recipe $recipe --checkpoint "$checkpoint" --out results/${recipe}_s${seed}_benchmark.json
```

The same commands evaluate the released FlexEvent weights with `recipe=2class_global checkpoint=checkpoints/flexevent_2class_global.pth`, or with the eight-class recipe and weights. Their AP closely matches the README of [FlexEvent](https://github.com/DylanOrange/flexevent) when the data and the installation are complete.

The two PKU datasets have their own scripts:

```bash
seed=0
python scripts/test_ddd17.py --data datasets/PKU-DDD17-CAR --recipe ddd17_era_det \
  --checkpoint outputs/ddd17_era_det_s$seed/checkpoints/last.ckpt --out results/ddd17_era_det_s$seed.json
python scripts/test_sod.py --data datasets/PKU-DAVIS-SOD --recipe sod_era_det \
  --checkpoint outputs/sod_era_det_s$seed/checkpoints/last.ckpt --out results/sod_era_det_s$seed.json
```

`test_sod.py` runs all protocols of the paper for the first seed; `--protocols paired,w0` selects the two that the paper reports for all seeds.

### 5. Find each result of the paper

The results files hold AP between 0 and 1. The paper reports it in percent, as the mean and the sample standard deviation over the seeds.

| Paper | Output in `results/` |
|---|---|
| Comparison on DSEC-Det, component analysis | `<run>_global.json`: `metrics` |
| Interframe evaluation, accuracy over the operating frequencies | `<run>_interframe.json`: one entry of `rows` per frequency |
| Eight-class protocol | the same files of the runs `*_8class_s*` |
| Ablation of routing | the same files of the runs `era_det_no_*_s0` |
| Mean RGB weight per stride | `era_det_s*_global.json`: `rgb_weight` |
| Mean RGB weight under sparse events | `era_det_s0_routing.json`, `2class_global_routing.json` |
| PKU-DDD17-Car | `ddd17_*_s*.json`: `event_ms`, `20` and `0`, with the groups `all`, `day` and `night` |
| PKU-DAVIS-SOD, paired frames and events | `sod_*_s*.json`: `protocols`, `paired`, over all frames and per condition |
| PKU-DAVIS-SOD, event window and frame rate | `sod_*_s0.json`: `protocols`, `w20` to `w0` and `n2` to `n10` |
| PKU-DAVIS-SOD, RGB weight at the objects | `sod_*_s*.json`: `rgb_weight` of the protocols `paired` and `w0` |
| Computational cost | `<run>_benchmark.json` |

## Trained models

The [v1.0 release](https://github.com/Peijun1122/ERA-Det/releases/tag/v1.0) holds the trained weights of ERA-Det and of FlexEvent with asymmetric-resolution fusion, for the three datasets and the seeds 0, 1 and 2. Every file is named after its recipe and seed, `<recipe>_s<seed>.pth`, and holds the moving average of the weights at the checkpoint that the paper evaluates. `sha256.txt` lists the checksums.

| Dataset | ERA-Det | ERA-Det without routing |
|---|---|---|
| DSEC-Det, two classes | `era_det_s0.pth`, `_s1`, `_s2` | `flexevent_arf_s0.pth`, `_s1`, `_s2` |
| DSEC-Det, eight-class protocol | `era_det_8class_s0.pth`, `_s1`, `_s2` | `flexevent_arf_8class_s0.pth`, `_s1`, `_s2` |
| PKU-DDD17-Car | `ddd17_era_det_s0.pth`, `_s1`, `_s2` | `ddd17_flexevent_arf_s0.pth`, `_s1`, `_s2` |
| PKU-DAVIS-SOD | `sod_era_det_s0.pth`, `_s1`, `_s2` | `sod_flexevent_arf_s0.pth`, `_s1`, `_s2` |

A downloaded file replaces the training of step 3. It is the `checkpoint` of the evaluation commands of step 4, and a DSEC-Det model is also the `training.init_checkpoint` of its PKU models:

```bash
wget -P checkpoints https://github.com/Peijun1122/ERA-Det/releases/download/v1.0/era_det_s0.pth
python test_global.py recipe=era_det checkpoint=checkpoints/era_det_s0.pth results_file=results/era_det_s0_global.json
```

## License

MIT License; see [LICENSE](LICENSE). The code builds on FlexEvent and RVT, both released under the MIT License. Parts of `models/detection/yolox` come from YOLOX and parts of `models/layers/maxvit` from timm, both under the [Apache License 2.0](licenses/Apache-2.0.txt), and `data/genx_utils/collate_from_pytorch.py` comes from [PyTorch](licenses/PyTorch.txt). The trained weights are fine-tuned from the FlexEvent weights, which are subject to their own terms, as are the datasets.

## Citation

If you use this code, please cite:

```bibtex
@misc{shi2026eradet,
  title         = {{RGB}-Event Object Detection Across Operating Frequencies via Reliability-Supervised Routing and Asymmetric-Resolution Fusion},
  author        = {Shi, Peijun and Zhao, Jiannan and Zhu, Xiujin and Lao, Zhenguo and Chow, Chee-Onn and Wong, Wei Ru},
  year          = {2026},
  eprint        = {2610.26090},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2610.26090}
}
```

## Acknowledgements

ERA-Det builds on [FlexEvent](https://flexevent.github.io), [RVT](https://github.com/uzh-rpg/RVT), [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) and [detectron2](https://github.com/facebookresearch/detectron2), and follows the evaluation protocols of [DAGr](https://github.com/uzh-rpg/dagr), [CAFR](https://github.com/HuCaoFighting/FRN) and [FAOD](https://github.com/Hatins/FAOD-master). We thank their authors and the authors of the [DSEC-Detection](https://github.com/uzh-rpg/dsec-det), [PKU-DDD17-Car](https://www.pkuml.org/resources/pku-ddd17-car.html) and [PKU-DAVIS-SOD](https://github.com/dianzl/SODFormer) datasets for releasing their code, models and data.

## Contact

For questions, please open an issue in this repository.
