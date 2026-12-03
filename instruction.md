# 공인인증 평가 Instruction

이 문서는 VG150 closed-set Scene Graph Generation (SGDet) 재구현의 데이터와 코드를 설명한다.  
실행 환경은 conda `sgg_2026`이고, 저장소 루트는 아래와 같다.

```text
/home/user_cau/ETRI2026/SGG2026
```

평가 지표는 Visual Genome test set 기준 SGDet Recall@K (K = 20, 50, 100)이다.  
Backbone은 GroundingDINO Swin-T이다.

## 성능

공통 평가 세팅은 아래와 같다. 같은 세팅으로 highlight eval을 두 번 돌렸고, 수치는 동일했다.

```text
task:        VG150 closed-set SGDet
split:       Visual Genome test, 14,700 images
metric:      Recall@20 / Recall@50 / Recall@100 (%)
backbone:    GroundingDINO Swin-T
environment: conda sgg_2026
```

제안 알고리즘은 CTF sibling loss이다. group loss는 넣지 않는다. 공통 값은 `sibling_loss_coef=0.02`, `sibling_mass=0.10`, `topk=2`, `min_score=0.35`이다.


| 모델                  | 학습 세팅                                                                | R@20  | R@50      | R@100 |
| ------------------- | -------------------------------------------------------------------- | ----- | --------- | ----- |
| exp_ft_ctf_from_ep1 | CTF 없는 closed-set epoch 0, 1 이후, CTF sibling loss로 3 epoch finetune. | 28.21 | **37.28** | 43.03 |


보고 모델은 `exp_ft_ctf_from_ep1`이다. Official 대비 R@50은 +1.49, R@100은 +1.64이다.

---



## 1. 학습 데이터와 테스트 데이터의 구성 및 위치



### 1.1 데이터 위치

데이터는 저장소 안의 `data/visual_genome`에서 읽는다. 이 경로는 실제 데이터 디렉터리로 연결된 symbolic link이다.

```text
/home/user_cau/ETRI2026/SGG2026/data/visual_genome
  -> /home/user_cau/taeheon_ws/Datasets/visual_genome/
```

사용하는 파일은 다음과 같다.

```text
data/visual_genome/
  VG_100K/                          # 원본 이미지 (*.jpg)
  stanford_filtered/
    image_data.json                 # image id와 파일 정보
    VG-SGG-dicts.json               # object 150개, predicate 50개 사전
    VG-SGG.h5                       # box, label, relation, split
  vg_stats.pt                       # relation frequency bias
  zeroshot_triplet.pytorch          # zero-shot triplet 목록
```

경로 정의는 `configs/paths/default.yaml`, 파일 이름 정의는 `configs/dataset/vg150.yaml`에 있다.

```1:14:configs/paths/default.yaml
root: ${hydra:runtime.cwd}
data_dir: ${paths.root}/data
visual_genome_dir: ${paths.data_dir}/visual_genome
...
rln_freq_bias: ${paths.visual_genome_dir}/vg_stats.pt
zeroshot_triplet: ${paths.visual_genome_dir}/zeroshot_triplet.pytorch
```

```8:14:configs/dataset/vg150.yaml
files:
  image_dir: ${paths.visual_genome_dir}/VG_100K
  roidb_file: ${paths.visual_genome_dir}/stanford_filtered/VG-SGG.h5
  dict_file: ${paths.visual_genome_dir}/stanford_filtered/VG-SGG-dicts.json
  image_file: ${paths.visual_genome_dir}/stanford_filtered/image_data.json
  frequency_bias: ${paths.rln_freq_bias}
  zeroshot_triplet: ${paths.zeroshot_triplet}
```



### 1.2 구성

VG150 closed-set이다. object category는 150개, predicate는 50개이다.  
annotation의 split 키는 `VG-SGG.h5`의 `split_GLIPunseen`이다.


| split      | h5 값          | box와 relation이 있는 이미지 | 실제 사용                             |
| ---------- | ------------- | --------------------- | --------------------------------- |
| train pool | `0`           | 62,723                | 앞 5,000장은 val, 나머지 57,723장이 train |
| val        | `0`의 앞 5,000장 | 5,000                 | 이번 학습·보고 평가에서는 사용하지 않음            |
| test       | `2`           | 14,700                | 평가에 전부 사용                         |
| 미사용        | `-2`          | 14,437                | loader가 읽지 않음                     |


손상된 이미지 `1592.jpg`, `1722.jpg`, `4616.jpg`, `4617.jpg`는 제외한다.  
제외 후에도 train 57,723장과 test 14,700장은 모두 `VG_100K`에 존재한다.

학습은 train 57,723장만 사용한다.  
보고 평가는 test 14,700장 전체이다. relation이 없는 이미지는 Recall 계산에서 건너뛴다. 이번 test split은 relation 필터를 이미 통과했으므로 평가 이미지 수는 14,700이다.

Checkpoint는 데이터와 별도 경로에 있다.

```text
/home/user_cau/ETRI2026/checkpoints/sgg/
  official/
  reprod_vg_swint_full/
  exp_ctf_from_scratch_3ep/
  exp_ft_ctf_from_ep0/
  exp_ft_ctf_from_ep1/
  legacy/exp_baseline_5ep/
```

---



## 2. 관련 코드 파일과 주요 행 위치


| 역할                         | 파일                                                                                                  | 행                        |
| -------------------------- | --------------------------------------------------------------------------------------------------- | ------------------------ |
| 데이터 경로                     | `configs/paths/default.yaml`                                                                        | 1–13                     |
| 데이터 파일과 eval split         | `configs/dataset/vg150.yaml`                                                                        | 1–14                     |
| 학습 hyperparameter          | `configs/train/closed_set.yaml`                                                                     | 1–38                     |
| split 선택과 annotation 로드    | `src/ovsgtr_reprod/data/vg.py`                                                                      | 71–126, 129–175, 285–297 |
| 학습 진입점                     | `scripts/train_closed_set.py`                                                                       | 61–158                   |
| 한 epoch 학습 loop            | `src/ovsgtr_reprod/training/loop.py`                                                                | 34–105                   |
| 한 step의 forward / backward | `src/ovsgtr_reprod/modeling/training_adapter.py`                                                    | 150–169                  |
| CTF sibling loss           | `third_party/OvSGTR/GroundingDINO/groundingdino/models/GroundingDINO/losses.py`                     | 147–182, 839–851         |
| CTF loss 가중치               | `third_party/OvSGTR/GroundingDINO/groundingdino/models/GroundingDINO/groundingdino.py`              | 1401–1402                |
| third_party 고정 import      | `src/ovsgtr_reprod/modeling/groundingdino_adapter.py`                                               | 28–60                    |
| 평가 진입점                     | `scripts/evaluate_official_checkpoint.py`                                                           | 9–18, 31–47, 163–246     |
| closed-set relation 추론     | `src/ovsgtr_reprod/modeling/postprocess.py`                                                         | 96–132, 247–266          |
| SGDet Recall@K             | `src/ovsgtr_reprod/evaluation/sgg_recall.py`                                                        | 89–155                   |
| 결정적 positional encoding    | `third_party/OvSGTR/GroundingDINO/groundingdino/models/GroundingDINO/backbone/position_encoding.py` | 30–34, 105–111           |


---



## 3. 각 코드 구간의 역할과 내용



### 3.1 Train / test split 선택

`load_graphs`가 `VG-SGG.h5`에서 split을 고른다. test는 `split_GLIPunseen == 2`, train과 val은 `== 0`이다. box 또는 relation이 없는 이미지는 버린다. `0`인 이미지 중 앞 5,000장은 val이고, 나머지가 train이다.

```71:94:src/ovsgtr_reprod/data/vg.py
def load_graphs(
    roidb_file: str,
    split: str,
    roidb_key: str = "split",
    ...
):
    split_value = 2 if split == "test" else 0
    ...
        keep = data_split == split_value
        keep &= roi_h5["img_to_first_box"][:] >= 0
        if filter_empty_rels:
            keep &= roi_h5["img_to_first_rel"][:] >= 0
        ...
            if split == "val":
                image_indices = image_indices[:num_val_im]
            elif split == "train":
                image_indices = image_indices[num_val_im:]
```

같은 함수의 112–124행은 이미지마다 box, object label, `(subject, object, predicate)` edge를 만든다.

학습 dataset은 `scripts/train_closed_set.py` 67행에서 `split="train"`으로 만든다.  
평가 dataset은 `scripts/evaluate_official_checkpoint.py` 170행에서 `cfg.dataset.image_set_eval`을 쓰고, 그 값은 `configs/dataset/vg150.yaml`의 `test`이다.

### 3.2 학습 loop

`scripts/train_closed_set.py`의 `main`이 seed를 고정하고, train DataLoader를 만든 뒤 pretrained checkpoint 또는 resume checkpoint를 읽는다. epoch마다 학습하고 `checkpoint_{epoch:04d}.pth`를 저장한다.

```61:75:scripts/train_closed_set.py
def main(cfg: DictConfig) -> None:
    random.seed(cfg.train.seed)
    np.random.seed(cfg.train.seed)
    torch.manual_seed(cfg.train.seed)
    ...
    dataset = build_vg_dataset(cfg, split=cfg.train.image_set)
    dataloader = DataLoader(
        dataset,
        batch_size=cfg.train.batch_size,
        shuffle=True,
        ...
    )
```

```104:145:scripts/train_closed_set.py
    for epoch in range(start_epoch, cfg.train.epochs):
        logs = run_limited_train_epoch(...)
        ...
        if (epoch + 1) % cfg.train.save_every_epochs == 0:
            save_training_checkpoint(
                output_dir / f"checkpoint_{epoch:04d}.pth",
                ...
            )
```

한 epoch 안의 step은 `run_limited_train_epoch`이다. 모델을 train mode로 두고, 이미지와 target을 GPU로 옮긴 다음 `train_step`을 호출한다. 로그에는 detection loss와 `loss_rln_ctf_sibling`이 함께 찍힌다.

```34:67:src/ovsgtr_reprod/training/loop.py
def run_limited_train_epoch(...):
    model.train()
    criterion.train()
    for images, targets in dataloader:
        samples = nested_tensor_from_tensor_list(images).to(device)
        targets = [move_target_to_device(target, device) for target in targets]
        loss_dict, total_loss, grad_norm = train_step(...)
```

`train_step`은 forward, loss, backward, gradient clipping, optimizer step을 한 번에 수행한다.

```150:169:src/ovsgtr_reprod/modeling/training_adapter.py
def train_step(...):
    outputs = model(samples, targets, global_iter=global_iter)
    loss_dict = criterion(outputs, targets, global_iter=global_iter)
    total_loss = weighted_loss_sum(loss_dict, criterion.weight_dict)
    optimizer.zero_grad()
    total_loss.backward()
    ...
    optimizer.step()
    return loss_dict, total_loss, grad_norm
```

기본 학습 설정은 `configs/train/closed_set.yaml`이다. batch size 4, seed 42, epoch 6, learning rate `1e-5`, `lr_drop=5`이다. 보고 실험은 이 값을 커맨드라인에서 덮어쓴다. CTF를 켜는 실험만 `rln_ctf_enabled=true`이고, group loss 가중치는 `0.0`이다.

```31:38:configs/train/closed_set.yaml
rln_ctf_enabled: false
rln_ctf_group_loss_coef: 0.0
rln_ctf_sibling_loss_coef: 0.02
rln_ctf_sibling_mass: 0.10
rln_ctf_sibling_topk: 2
rln_ctf_sibling_min_score: 0.35
```



### 3.3 제안 알고리즘: CTF sibling loss

CTF criterion에는 group loss와 sibling loss가 있다. 이번 제안 실험은 sibling loss만 학습에 넣는다. group loss는 계산해도 가중치가 0이다.

sibling loss는 GT predicate와 유사한 predicate 중 score가 `min_score` 이상인 것 최대 `topk`개에, 확률 질량 `sibling_mass`를 나눠 주는 soft target이다.

```147:171:third_party/OvSGTR/GroundingDINO/groundingdino/models/GroundingDINO/losses.py
def _compute_ctf_sibling_loss(
        rel_logits, labels, siblings, sibling_topk, min_score, sibling_mass):
    ...
        candidates = candidates[:int(sibling_topk)]
        ...
        weights = scores / scores.sum().clamp_min(1e-8)
        losses.append(-(log_prob[row_idx, ids] * weights).sum() * float(sibling_mass))
```

relation loss를 계산한 직후에 두 CTF loss를 `loss_dict`에 넣는다.

```839:848:third_party/OvSGTR/GroundingDINO/groundingdino/models/GroundingDINO/losses.py
        if (self.rln_ctf_enabled and self.rln_classifier is not None
                and (not relation_wo_labels) and (not relation_is_str)):
            ...
            sibling_loss, sibling_pairs, sibling_count = _compute_ctf_sibling_loss(...)
            losses['loss_rln_ctf_group'] = group_loss
            losses['loss_rln_ctf_sibling'] = sibling_loss
```

실제 최적화에 곱해지는 계수는 model builder의 `weight_dict`이다.

```1401:1402:third_party/OvSGTR/GroundingDINO/groundingdino/models/GroundingDINO/groundingdino.py
        weight_dict['loss_rln_ctf_group'] = getattr(args, "rln_ctf_group_loss_coef", 0.0)
        weight_dict['loss_rln_ctf_sibling'] = getattr(args, "rln_ctf_sibling_loss_coef", 0.0)
```

제안 실험의 공통 값은 `sibling_loss_coef=0.02`, `sibling_mass=0.10`, `topk=2`, `min_score=0.35`, `group_loss_coef=0.0`이다.

- `exp_ctf_from_scratch_3ep`: GroundingDINO pretrained에서 sibling loss를 켠 채 3 epoch
- `exp_ft_ctf_from_ep0`: CTF 없는 closed-set epoch 0에서 sibling loss로 3 epoch finetune
- `exp_ft_ctf_from_ep1`: CTF 없는 closed-set epoch 1에서 sibling loss로 3 epoch finetune



### 3.4 평가와 Recall

평가 스크립트는 시작 시 외부 `PYTHONPATH`를 지우고, GroundingDINO를 이 저장소의 `third_party/OvSGTR`에서만 로드한다. seed 42, TF32 off, cuDNN deterministic을 켠다.

```9:18:scripts/evaluate_official_checkpoint.py
os.environ.pop("PYTHONPATH", None)
os.environ.pop("OVSGTR_REFERENCE_REPO", None)
sys.path[:] = [
    p for p in sys.path
    if "/taeheon_ws/OvSGTR" not in p.replace("\\", "/")
    and "/taeheon_ws/ovsgtr_reprod" not in p.replace("\\", "/")
]
```

```28:59:src/ovsgtr_reprod/modeling/groundingdino_adapter.py
def prepare_groundingdino_imports(reference_repo: str) -> Path:
    """Load GroundingDINO and repo-level `util` from the vendored third_party tree."""
    ...
    if gdino_src not in loaded.parents:
        raise RuntimeError(...)
```

CUDA `cumsum`에는 deterministic kernel이 없어서, positional encoding의 `cumsum`만 CPU에서 계산한다. 그 뒤 `torch.use_deterministic_algorithms(True)`를 켠다.

```30:34:third_party/OvSGTR/GroundingDINO/groundingdino/models/GroundingDINO/backbone/position_encoding.py
def _deterministic_cumsum(x: torch.Tensor, dim: int) -> torch.Tensor:
    if x.device.type == "cuda":
        return x.cpu().cumsum(dim, dtype=torch.float32).to(device=x.device)
    return x.cumsum(dim, dtype=torch.float32)
```

평가 loop는 test 이미지를 shuffle 없이 읽고, `model.eval()`과 `torch.no_grad()`로 추론한다. 예측 graph와 GT를 비교해 이미지별 Recall을 평균한다. 결과는 `phase1_reprod_eval.json`에 저장한다.

```197:214:scripts/evaluate_official_checkpoint.py
    for step, (indices, images, targets) in enumerate(dataloader, start=1):
        ...
        with torch.no_grad():
            outputs = model(samples, targets)
            results = postprocessor(outputs, target_sizes)
        ...
            recalls = evaluate_sgdet_recall(groundtruth, result["graph"])
            accumulator.update(recalls)
```

Postprocess는 검출된 object의 모든 순서쌍에 대해 closed-set predicate score를 만든다.

```96:132:src/ovsgtr_reprod/modeling/postprocess.py
def graph_infer_closed_set(...):
    """Infer closed-set predicate scores for every ordered object pair."""
    ...
        unordered_pairs = torch.combinations(local_ids)
        node_pairs = torch.cat([unordered_pairs, unordered_pairs[:, [1, 0]]], dim=0)
```

Recall은 graph-constrained SGDet이다. subject/object box의 IoU가 0.5 이상이고 triplet class가 같으면 정답으로 센다. K = 20, 50, 100이다.

```89:132:src/ovsgtr_reprod/evaluation/sgg_recall.py
def evaluate_sgdet_recall(..., ks=(20, 50, 100), iou_threshold=0.5):
    """Compute graph-constrained SGDET Recall@K for one image."""
    ...
        recalls[k] = float(len(matched_gt)) / float(gt_rels.shape[0])
    return recalls
```

이미지별 Recall의 평균이 최종 R@20, R@50, R@100이다.

```146:150:src/ovsgtr_reprod/evaluation/sgg_recall.py
    def summarize(self) -> Dict[int, float]:
        return {
            k: float(np.mean(values)) if values else 0.0
            for k, values in self.values.items()
        }
```

