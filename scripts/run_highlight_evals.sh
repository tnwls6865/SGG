#!/usr/bin/env bash
# Eval only the checkpoints listed in EVAL_RESULTS.md Highlights.
# Usage (from repo root):
#   bash scripts/run_highlight_evals.sh
#   CUDA_VISIBLE_DEVICES=0 bash scripts/run_highlight_evals.sh
#   MAX_IMAGES=5 bash scripts/run_highlight_evals.sh   # smoke
#   FORCE=1 CUDA_VISIBLE_DEVICES=0 bash scripts/run_highlight_evals.sh  # re-run
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

CONDA_ENV="${CONDA_ENV:-sgg_2026}"
DEVICE="${DEVICE:-cuda}"
MAX_IMAGES="${MAX_IMAGES:-null}"
OUT_ROOT="${OUT_ROOT:-outputs/highlight_eval}"
CKPT_DIR="${CKPT_DIR:-/home/user_cau/ETRI2026/checkpoints/sgg}"
FORCE="${FORCE:-0}"
SUMMARY_JSONL="${OUT_ROOT}/highlight_eval_summary.jsonl"
SUMMARY_TXT="${OUT_ROOT}/highlight_eval_summary.txt"

_conda_sh=""
if [[ -n "${CONDA_EXE:-}" ]]; then
  _conda_sh="$(cd "$(dirname "${CONDA_EXE}")/.." && pwd)/etc/profile.d/conda.sh"
fi
for _candidate in \
  "${_conda_sh}" \
  "${HOME}/miniforge3/etc/profile.d/conda.sh" \
  "/home/user_cau/miniforge3/etc/profile.d/conda.sh"
do
  if [[ -n "${_candidate}" && -f "${_candidate}" ]]; then
    # shellcheck source=/dev/null
    source "${_candidate}"
    break
  fi
  _candidate=""
done
if [[ -z "${_candidate:-}" && -z "${CONDA_PREFIX:-}" ]]; then
  echo "ERROR: conda.sh not found" >&2
  exit 1
fi
unset _conda_sh _candidate

conda activate "${CONDA_ENV}"

# ovsgtr_new activate.d prepends taeheon_ws/OvSGTR. Certification eval
# must use this repo's third_party/OvSGTR instead.
unset PYTHONPATH
unset OVSGTR_REFERENCE_REPO

mkdir -p "${OUT_ROOT}"
: > "${SUMMARY_JSONL}"
: > "${SUMMARY_TXT}"

echo "============================================================"
echo "repo: ${ROOT}"
echo "env: ${CONDA_ENV}"
echo "device: ${DEVICE}"
echo "max_images: ${MAX_IMAGES}"
echo "out_root: ${OUT_ROOT}"
echo "ckpt_dir: ${CKPT_DIR}"
echo "force: ${FORCE}"
echo "============================================================"

append_summary() {
  local name="$1"
  local ckpt="$2"
  local out_dir="$3"
  local result_json="$4"

  python - "${name}" "${ckpt}" "${out_dir}" "${result_json}" "${SUMMARY_JSONL}" "${SUMMARY_TXT}" <<'PY'
import json, sys
name, ckpt, out_dir, result_json, summary_jsonl, summary_txt = sys.argv[1:]
with open(result_json) as f:
    result = json.load(f)
recall = result["recall"]
row = {
    "name": name,
    "checkpoint": ckpt,
    "output_dir": out_dir,
    "evaluated_images": result.get("evaluated_images"),
    "recall": recall,
}
with open(summary_jsonl, "a") as f:
    f.write(json.dumps(row) + "\n")
line = (
    f"[DONE] {name}  "
    f"R@20={recall['R@20']*100:.2f}  "
    f"R@50={recall['R@50']*100:.2f}  "
    f"R@100={recall['R@100']*100:.2f}  "
    f"images={result.get('evaluated_images')}"
)
print(line)
with open(summary_txt, "a") as f:
    f.write(line + "\n")
PY
}

run_one() {
  local name="$1"
  local ckpt="$2"
  local out_dir="$3"
  local result_json="${out_dir}/phase1_reprod_eval.json"

  if [[ ! -f "${ckpt}" ]]; then
    echo "[SKIP] ${name} (missing: ${ckpt})" | tee -a "${SUMMARY_TXT}"
    return 0
  fi

  if [[ -f "${result_json}" && "${FORCE}" != "1" ]]; then
    echo "[SKIP] ${name} (already evaluated: ${result_json})"
    append_summary "${name}" "${ckpt}" "${out_dir}" "${result_json}"
    return 0
  fi
  if [[ -f "${result_json}" && "${FORCE}" == "1" ]]; then
    echo "[FORCE] ${name} (re-run, removing ${result_json})"
    rm -f "${result_json}"
  fi

  echo
  echo "------------------------------------------------------------"
  echo "[RUN ] ${name}"
  echo "  ckpt: ${ckpt}"
  echo "  out : ${out_dir}"
  echo "------------------------------------------------------------"

  python -u scripts/evaluate_official_checkpoint.py \
    "eval.checkpoint=${ckpt}" \
    "eval.output_dir=${out_dir}" \
    "eval.device=${DEVICE}" \
    "eval.max_images=${MAX_IMAGES}"

  if [[ ! -f "${result_json}" ]]; then
    echo "[FAIL] ${name}: missing ${result_json}" | tee -a "${SUMMARY_TXT}"
    return 1
  fi

  append_summary "${name}" "${ckpt}" "${out_dir}" "${result_json}"
}

# EVAL_RESULTS.md Highlights.
run_one "official_vg_swint_full" \
  "${CKPT_DIR}/official/official_vg-swint-full.pth" \
  "${OUT_ROOT}/official_vg_swint_full"

run_one "reprod_vg_swint_full_epoch0005" \
  "${CKPT_DIR}/reprod_vg_swint_full/reprod_vg_swint_full_epoch0005.pth" \
  "${OUT_ROOT}/reprod_vg_swint_full_epoch0005"

run_one "exp_ctf_from_scratch_3ep_epoch0002" \
  "${CKPT_DIR}/exp_ctf_from_scratch_3ep/exp_ctf_from_scratch_3ep_epoch0002.pth" \
  "${OUT_ROOT}/exp_ctf_from_scratch_3ep_epoch0002"

run_one "exp_ft_ctf_from_ep0_epoch0002" \
  "${CKPT_DIR}/exp_ft_ctf_from_ep0/exp_ft_ctf_from_ep0_epoch0002.pth" \
  "${OUT_ROOT}/exp_ft_ctf_from_ep0_epoch0002"

run_one "exp_ft_ctf_from_ep1_epoch0002" \
  "${CKPT_DIR}/exp_ft_ctf_from_ep1/exp_ft_ctf_from_ep1_epoch0002.pth" \
  "${OUT_ROOT}/exp_ft_ctf_from_ep1_epoch0002"

echo
echo "============================================================"
echo "Highlight evals finished (missing ckpts were skipped)."
echo "Summary txt : ${SUMMARY_TXT}"
echo "Summary jsonl: ${SUMMARY_JSONL}"
echo "============================================================"
echo
echo "----- summary -----"
cat "${SUMMARY_TXT}"
