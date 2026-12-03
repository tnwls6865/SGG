# Eval Results

VG150 closed-set SGDet, Visual Genome test 14,700 images.  
Metric: Recall@K (%). Checkpoint root: `/home/user_cau/ETRI2026/checkpoints/sgg`.

## Highlights

| eval checkpoint | 성능 (R@20 / R@50 / R@100) | checkpoint 경로 | 어떻게 학습된건지 |
| --- | --- | --- | --- |
| official_vg_swint_full | 26.97 / 35.83 / 41.36 | `/home/user_cau/ETRI2026/checkpoints/sgg/official/official_vg-swint-full.pth` | 공식 OvSGTR Swin-T closed-set checkpoint. |
| reprod_vg_swint_full_epoch0005 | 27.89 / 36.69 / 42.57 | `/home/user_cau/ETRI2026/checkpoints/sgg/reprod_vg_swint_full/reprod_vg_swint_full_epoch0005.pth` | 논문 세팅 재구현. GroundingDINO pretrained, CTF 없음, 6 epoch. |
| exp_ctf_from_scratch_3ep_epoch0002 | 27.33 / 36.16 / 41.94 | `/home/user_cau/ETRI2026/checkpoints/sgg/exp_ctf_from_scratch_3ep/exp_ctf_from_scratch_3ep_epoch0002.pth` | GroundingDINO pretrained에서 CTF sibling loss로 from-scratch 3 epoch. |
| exp_ft_ctf_from_ep0_epoch0002 | 28.24 / 37.04 / 42.84 | `/home/user_cau/ETRI2026/checkpoints/sgg/exp_ft_ctf_from_ep0/exp_ft_ctf_from_ep0_epoch0002.pth` | CTF 없는 closed-set epoch 0에서 CTF 3 epoch finetune. |
| exp_ft_ctf_from_ep1_epoch0002 | **28.21 / 37.28 / 43.03** | `/home/user_cau/ETRI2026/checkpoints/sgg/exp_ft_ctf_from_ep1/exp_ft_ctf_from_ep1_epoch0002.pth` | CTF 없는 closed-set epoch 1에서 CTF 3 epoch finetune. 이번 eval 최고. |

## Highlights 개별 eval

VG test 14,700장. 결과는 `outputs/highlight_eval/<name>/phase1_reprod_eval.json`.  
GroundingDINO는 `third_party/OvSGTR`를 사용합니다. 로그에 `groundingdino_file: .../third_party/OvSGTR/GroundingDINO/...`가 나와야 합니다.

공통:

```
cd /home/user_cau/ETRI2026/SGG2026
conda activate sgg_2026
```

### 1) official_vg_swint_full

```
CUDA_VISIBLE_DEVICES=0 python -u scripts/evaluate_official_checkpoint.py \
  eval.checkpoint=/home/user_cau/ETRI2026/checkpoints/sgg/official/official_vg-swint-full.pth \
  eval.output_dir=outputs/highlight_eval/official_vg_swint_full \
  eval.device=cuda \
  eval.max_images=null
```

### 2) reprod_vg_swint_full_epoch0005

```
CUDA_VISIBLE_DEVICES=0 python -u scripts/evaluate_official_checkpoint.py \
  eval.checkpoint=/home/user_cau/ETRI2026/checkpoints/sgg/reprod_vg_swint_full/reprod_vg_swint_full_epoch0005.pth \
  eval.output_dir=outputs/highlight_eval/reprod_vg_swint_full_epoch0005 \
  eval.device=cuda \
  eval.max_images=null
```

### 3) exp_ctf_from_scratch_3ep_epoch0002

```
CUDA_VISIBLE_DEVICES=0 python -u scripts/evaluate_official_checkpoint.py \
  eval.checkpoint=/home/user_cau/ETRI2026/checkpoints/sgg/exp_ctf_from_scratch_3ep/exp_ctf_from_scratch_3ep_epoch0002.pth \
  eval.output_dir=outputs/highlight_eval/exp_ctf_from_scratch_3ep_epoch0002 \
  eval.device=cuda \
  eval.max_images=null
```

### 4) exp_ft_ctf_from_ep0_epoch0002

```
CUDA_VISIBLE_DEVICES=0 python -u scripts/evaluate_official_checkpoint.py \
  eval.checkpoint=/home/user_cau/ETRI2026/checkpoints/sgg/exp_ft_ctf_from_ep0/exp_ft_ctf_from_ep0_epoch0002.pth \
  eval.output_dir=outputs/highlight_eval/exp_ft_ctf_from_ep0_epoch0002 \
  eval.device=cuda \
  eval.max_images=null
```

### 5) exp_ft_ctf_from_ep1_epoch0002

```
CUDA_VISIBLE_DEVICES=0 python -u scripts/evaluate_official_checkpoint.py \
  eval.checkpoint=/home/user_cau/ETRI2026/checkpoints/sgg/exp_ft_ctf_from_ep1/exp_ft_ctf_from_ep1_epoch0002.pth \
  eval.output_dir=outputs/highlight_eval/exp_ft_ctf_from_ep1_epoch0002 \
  eval.device=cuda \
  eval.max_images=null
```

5개를 한 번에 돌리려면:

```
CUDA_VISIBLE_DEVICES=0 bash scripts/run_highlight_evals.sh
```

이미 `outputs/highlight_eval/<name>/phase1_reprod_eval.json`이 있으면 해당 checkpoint는 건너뜁니다. 처음부터 다시 재려면:

```
FORCE=1 CUDA_VISIBLE_DEVICES=0 bash scripts/run_highlight_evals.sh
```

## 전체 결과

| 계열 | 초기 가중치 | CTF sibling loss | 저장된 epoch |
| --- | --- | --- | --- |
| Official | 공식 OvSGTR Swin-T closed-set | 원 논문 학습 | 최종 1개 |
| reprod_vg_swint_full | GroundingDINO Swin-T pretrained | 없음 | 0–5 (6 epoch) |
| exp_ctf_from_scratch_3ep | GroundingDINO Swin-T pretrained | 있음 (from-scratch) | 0–2 (3 epoch) |
| exp_ft_ctf_from_ep0 | CTF 없는 closed-set epoch 0 | 있음 (finetune 3 epoch) | 0–2 |
| exp_ft_ctf_from_ep1 | CTF 없는 closed-set epoch 1 | 있음 (finetune 3 epoch) | 0–2 |
| exp_ft_ctf_from_ep2 | CTF 없는 closed-set epoch 2 | 있음 (finetune 3 epoch) | 파일 없음 |

`epoch000N`은 **N번째 epoch을 마친 직후** 체크포인트입니다. (`epoch0000` = 1 epoch 학습 후)

| eval checkpoint | 성능 (R@20 / R@50 / R@100) | checkpoint 경로 | 어떻게 학습된건지 |
| --- | --- | --- | --- |
| official_vg_swint_full | 26.97 / 35.83 / 41.36 | `/home/user_cau/ETRI2026/checkpoints/sgg/official/official_vg-swint-full.pth` | 공식 OvSGTR Swin-T closed-set checkpoint. 이 repo에서 학습하지 않음. |
| reprod_vg_swint_full_epoch0000 | 25.85 / 34.33 / 40.23 | `/home/user_cau/ETRI2026/checkpoints/sgg/reprod_vg_swint_full/reprod_vg_swint_full_epoch0000.pth` | GroundingDINO Swin-T pretrained에서 closed-set 학습, CTF 없음. 6 epoch 중 1 epoch 종료. |
| reprod_vg_swint_full_epoch0001 | 26.12 / 34.78 / 40.61 | `/home/user_cau/ETRI2026/checkpoints/sgg/reprod_vg_swint_full/reprod_vg_swint_full_epoch0001.pth` | 위와 동일. 2 epoch 종료. |
| reprod_vg_swint_full_epoch0002 | 27.34 / 36.12 / 41.95 | `/home/user_cau/ETRI2026/checkpoints/sgg/reprod_vg_swint_full/reprod_vg_swint_full_epoch0002.pth` | 위와 동일. 3 epoch 종료. |
| reprod_vg_swint_full_epoch0003 | 27.13 / 36.15 / 41.94 | `/home/user_cau/ETRI2026/checkpoints/sgg/reprod_vg_swint_full/reprod_vg_swint_full_epoch0003.pth` | 위와 동일. 4 epoch 종료. |
| reprod_vg_swint_full_epoch0004 | 27.72 / 36.46 / 42.38 | `/home/user_cau/ETRI2026/checkpoints/sgg/reprod_vg_swint_full/reprod_vg_swint_full_epoch0004.pth` | 위와 동일. 5 epoch 종료. |
| reprod_vg_swint_full_epoch0005 | 27.89 / 36.69 / 42.57 | `/home/user_cau/ETRI2026/checkpoints/sgg/reprod_vg_swint_full/reprod_vg_swint_full_epoch0005.pth` | 위와 동일. 6 epoch 종료 (reprod 최종). |
| exp_ctf_from_scratch_3ep_epoch0000 | 25.63 / 34.15 / 40.05 | `/home/user_cau/ETRI2026/checkpoints/sgg/exp_ctf_from_scratch_3ep/exp_ctf_from_scratch_3ep_epoch0000.pth` | GroundingDINO Swin-T pretrained에서 CTF sibling loss를 켠 채 from-scratch 학습. 1 epoch 종료. |
| exp_ctf_from_scratch_3ep_epoch0001 | 26.42 / 35.18 / 41.18 | `/home/user_cau/ETRI2026/checkpoints/sgg/exp_ctf_from_scratch_3ep/exp_ctf_from_scratch_3ep_epoch0001.pth` | 위와 동일. 2 epoch 종료. |
| exp_ctf_from_scratch_3ep_epoch0002 | 27.33 / 36.16 / 41.94 | `/home/user_cau/ETRI2026/checkpoints/sgg/exp_ctf_from_scratch_3ep/exp_ctf_from_scratch_3ep_epoch0002.pth` | 위와 동일. 3 epoch 종료 (CTF from-scratch 최종). |
| exp_ft_ctf_from_ep0_epoch0000 | 27.02 / 35.72 / 41.50 | `/home/user_cau/ETRI2026/checkpoints/sgg/exp_ft_ctf_from_ep0/exp_ft_ctf_from_ep0_epoch0000.pth` | `exp_baseline_5ep_epoch0000`을 로드한 뒤 CTF sibling loss로 3 epoch finetune. 1 epoch 종료. |
| exp_ft_ctf_from_ep0_epoch0001 | 27.47 / 36.42 / 42.12 | `/home/user_cau/ETRI2026/checkpoints/sgg/exp_ft_ctf_from_ep0/exp_ft_ctf_from_ep0_epoch0001.pth` | 위와 동일. 2 epoch 종료. |
| exp_ft_ctf_from_ep0_epoch0002 | 28.24 / 37.04 / 42.84 | `/home/user_cau/ETRI2026/checkpoints/sgg/exp_ft_ctf_from_ep0/exp_ft_ctf_from_ep0_epoch0002.pth` | 위와 동일. 3 epoch 종료 (ep0→CTF 최종). |
| exp_ft_ctf_from_ep1_epoch0000 | 27.59 / 36.15 / 41.96 | `/home/user_cau/ETRI2026/checkpoints/sgg/exp_ft_ctf_from_ep1/exp_ft_ctf_from_ep1_epoch0000.pth` | `exp_baseline_5ep_epoch0001`을 로드한 뒤 CTF sibling loss로 3 epoch finetune. 1 epoch 종료. |
| exp_ft_ctf_from_ep1_epoch0001 | 27.74 / 36.60 / 42.44 | `/home/user_cau/ETRI2026/checkpoints/sgg/exp_ft_ctf_from_ep1/exp_ft_ctf_from_ep1_epoch0001.pth` | 위와 동일. 2 epoch 종료. |
| exp_ft_ctf_from_ep1_epoch0002 | **28.21 / 37.28 / 43.03** | `/home/user_cau/ETRI2026/checkpoints/sgg/exp_ft_ctf_from_ep1/exp_ft_ctf_from_ep1_epoch0002.pth` | 위와 동일. 3 epoch 종료 (ep1→CTF 최종). 이번 eval에서 R@50 / R@100 최고. |

CTF 설정 (from-scratch / finetune 공통): `sibling_loss_coef=0.02`, `sibling_mass=0.10`, `topk=2`, `min_score=0.35`, group loss 없음.
