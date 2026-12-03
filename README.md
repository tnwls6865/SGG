# SGG

## Overview

VG150 closed-set Scene Graph Generation (SGDet). Backbone is GroundingDINO Swin-T. The reported model is `exp_ft_ctf_from_ep1`.

## 과제 설명: 장면 그래프 생성 (Scene Graph Generation)

Scene Graph Generation(SGG)은 이미지 속 물체들과 물체 사이의 관계를 그래프로 표현하는 기술이다. 에이전트가 장면의 구조를 이해하는 데 쓰인다.

본 과제에서는 GroundingDINO 기반 SGG 모델을 바탕으로 관계 예측 성능을 높이는 학습 방법을 개발하였다. 먼저 기본 모델을 학습한다. 그다음 의미가 비슷한 관계(predicate)를 함께 고려하는 sibling loss를 더해 finetune한다.

학습과 평가는 Visual Genome(VG150) 벤치마크에서 수행하였다.

## Installation
The prepared environment on this host is `sgg_2026` (Python 3.8).

```
conda activate sgg_2026
```

To create the environment again:

```
cd /home/user_cau/ETRI2026/SGG2026

sudo apt-get install -y gcc-11 g++-11

conda create -n sgg_2026 python=3.8 -y
conda activate sgg_2026

conda install -y -c conda-forge \
  numpy=1.24 h5py scipy tabulate ninja \
  libstdcxx-ng libgcc-ng cuda-version=11.8

conda install -y -c nvidia \
  cuda-nvcc=11.8 \
  cuda-cudart=11.8 \
  cuda-cudart-dev=11.8 \
  cuda-cccl=11.8 \
  cuda-nvrtc=11.8 \
  cuda-nvrtc-dev=11.8 \
  cuda-libraries-dev=11.8 \
  cuda-driver-dev=11.8 \
  libcusparse=11.7.5.86 \
  libcusparse-dev=11.7.5.86

pip install torch==2.0.1 torchvision==0.15.2 torchaudio==2.0.2 \
  --index-url https://download.pytorch.org/whl/cu118

mkdir -p data
ln -sfn /home/user_cau/taeheon_ws/Datasets/visual_genome data/visual_genome

bash scripts/setup.sh
```

Package versions in use are listed in `OpenSW_LIST.txt`.

## File tree
```
SGG
  .
  ├── checkpoints
  ├── configs
  ├── data
      └── visual_genome
          ├── stanford_filtered
          │   ├── image_data.json
          │   ├── VG-SGG-dicts.json
          │   └── VG-SGG.h5
          ├── VG_100K
          ├── vg_stats.pt
          └── zeroshot_triplet.pytorch
  ├── outputs
  ├── scripts
  ├── split_filenames
  ├── src
  ├── third_party
      └── OvSGTR
  ├── CONTRIBUTING.md
  ├── EVAL_RESULTS.md
  ├── instruction.md
  ├── instruction.pdf
  ├── LICENSE
  ├── NOTICE.md
  ├── OpenSW_LIST.txt
  ├── README.md
  ├── requirements.txt
  └── 공개 라이선스 원문 관련 고지문.txt
```

## Training

Reported training on Visual Genome VG150 closed-set has two stages. Stage 1 trains a CTF-free closed-set model from the GroundingDINO Swin-T weight. Stage 2 loads the epoch 1 checkpoint from that run and finetunes for 3 epochs with CTF sibling loss (`sibling_loss_coef=0.02`, `sibling_mass=0.10`, `topk=2`, `min_score=0.35`, no group loss). Stage 2 produced R@50 37.28.

### 1) Closed-set baseline

```
CUDA_VISIBLE_DEVICES=0 python -u scripts/train_closed_set.py \
  train.device=cuda \
  train.max_steps=null \
  train.log_every=100 \
  train.epochs=5 \
  train.save_every_epochs=1 \
  train.lr=1e-5 \
  train.lr_backbone=1e-5 \
  train.lr_rln_mult=10.0 \
  train.rln_ctf_enabled=false \
  train.pretrain_checkpoint=/home/user_cau/ETRI2026/SGG2026/third_party/OvSGTR/GroundingDINO/weights/groundingdino_swint_ogc.pth \
  train.output_dir=outputs/exp_baseline_5ep
```

The finetune uses `outputs/exp_baseline_5ep/checkpoint_0001.pth` from this run.

### 2) CTF sibling-loss finetune

```
CUDA_VISIBLE_DEVICES=0 python -u scripts/train_closed_set.py \
  train.device=cuda \
  train.max_steps=null \
  train.log_every=100 \
  train.epochs=3 \
  train.save_every_epochs=1 \
  train.lr=5e-5 \
  train.lr_backbone=0.0 \
  train.lr_rln_mult=1.0 \
  train.rln_ctf_enabled=true \
  train.rln_ctf_group_loss_coef=0.0 \
  train.rln_ctf_sibling_loss_coef=0.02 \
  train.rln_ctf_sibling_mass=0.10 \
  train.rln_ctf_sibling_topk=2 \
  train.rln_ctf_sibling_min_score=0.35 \
  train.pretrain_checkpoint=/home/user_cau/ETRI2026/SGG2026/outputs/exp_baseline_5ep/checkpoint_0001.pth \
  train.output_dir=outputs/exp_ft_ctf_from_ep1
```

## Trained Model
| Model | R@50 | Checkpoint |
| ------ | ------ | -----|
| exp_ft_ctf_from_ep1 | 37.28 | `/home/user_cau/ETRI2026/checkpoints/sgg/exp_ft_ctf_from_ep1/exp_ft_ctf_from_ep1_epoch0002.pth` |

## Testing

Test on the Visual Genome test split, 14,700 images. This command reproduces SGDet R@50 37.28 (R@20 28.21, R@100 43.03).

```
CUDA_VISIBLE_DEVICES=0 python -u scripts/evaluate_official_checkpoint.py \
  eval.checkpoint=/home/user_cau/ETRI2026/checkpoints/sgg/exp_ft_ctf_from_ep1/exp_ft_ctf_from_ep1_epoch0002.pth \
  eval.output_dir=outputs/highlight_eval/exp_ft_ctf_from_ep1_epoch0002 \
  eval.device=cuda \
  eval.max_images=null
```

## 용역과제 수행

Kyungjae Lee, Jungchan Cho
