#!/bin/bash
#SBATCH --job-name=hf_upload_nq
#SBATCH --partition=preempt
#SBATCH --qos=preempt_qos
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:L40S:1
#SBATCH --mem=32G
#SBATCH --time=4:00:00
#SBATCH --output=/home/jgibson2/projects/adaptive_rag/log/slurm_logs/%j_hf_upload_nq.out
#SBATCH --error=/home/jgibson2/projects/adaptive_rag/log/slurm_logs/%j_hf_upload_nq.err
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=dalton.edu02@gmail.com

# Uploads two NQ RL checkpoints (FSDP shards) to HuggingFace before deletion.
# After each upload succeeds, writes a .hf_uploaded marker and deletes the dir.
# Also deletes the stock SFT models (already on HF as Qwen/Qwen2.5-{7,14}B-Instruct).
#
# Target repo : jdaltonII02/condor-hotpot-gae
# HF paths:
#   condor_qwen2.5_7b_nq_9333303/global_step_25/actor/
#   condor_qwen2.5_7b_nq_smoke_9275752/global_step_3/actor/

source ~/.bashrc
source /home/jgibson2/projects/adaptive_rag/.venv/bin/activate

# Redirect only the XET staging cache to /tmp — do NOT redirect HF_HOME so the auth token
# at ~/.cache/huggingface/token remains accessible.
export HF_XET_CACHE=/tmp/hf_xet_${SLURM_JOB_ID}
mkdir -p ${HF_XET_CACHE}

REPO="jdaltonII02/condor-hotpot-gae"
PROJECT_ROOT=/home/jgibson2/projects/adaptive_rag

echo "[HF-UPLOAD] Job ID  : ${SLURM_JOB_ID}"
echo "[HF-UPLOAD] Node    : $(hostname)"
echo "[HF-UPLOAD] Start   : $(date)"
echo "[HF-UPLOAD] Repo    : ${REPO}"

OVERALL_EXIT=0

.venv/bin/python - <<'PYEOF'
import sys
from pathlib import Path
from huggingface_hub import HfApi

REPO = "jdaltonII02/condor-hotpot-gae"
PROJECT_ROOT = Path("/home/jgibson2/projects/adaptive_rag")

api = HfApi()
try:
    api.create_repo(repo_id=REPO, repo_type="model", exist_ok=True)
except Exception as e:
    print(f"[HF-UPLOAD] Warning: could not create repo: {e}", flush=True)

def upload_and_mark(local_dir: Path, path_in_repo: str) -> bool:
    if not local_dir.exists():
        print(f"[HF-UPLOAD] SKIP (not found): {local_dir}", flush=True)
        return False
    marker = local_dir.parent / ".hf_uploaded"
    if marker.exists():
        print(f"[HF-UPLOAD] Already uploaded (marker found): {local_dir}", flush=True)
        return True
    total_gb = sum(f.stat().st_size for f in local_dir.rglob("*") if f.is_file()) / 1e9
    print(f"[HF-UPLOAD] Uploading {local_dir} → {REPO}/{path_in_repo}  ({total_gb:.1f} GB)", flush=True)
    try:
        api.upload_folder(
            folder_path=str(local_dir),
            repo_id=REPO,
            path_in_repo=path_in_repo,
            repo_type="model",
            ignore_patterns=["*.tmp"],
        )
        marker.touch()
        print(f"[HF-UPLOAD] Done. Marker: {marker}", flush=True)
        return True
    except Exception as e:
        print(f"[HF-UPLOAD] ERROR uploading {local_dir}: {e}", flush=True)
        return False

checkpoints = [
    (
        PROJECT_ROOT / "checkpoints/verl_condor_nq/condor_qwen2.5_7b_nq_9333303_20260718_011339/global_step_25/actor",
        "condor_qwen2.5_7b_nq_9333303/global_step_25/actor",
    ),
    (
        PROJECT_ROOT / "checkpoints/verl_condor_nq_smoke/condor_qwen2.5_7b_nq_smoke_9275752_20260713_195653/global_step_3/actor",
        "condor_qwen2.5_7b_nq_smoke_9275752/global_step_3/actor",
    ),
]

all_ok = True
for local_dir, hf_path in checkpoints:
    ok = upload_and_mark(local_dir, hf_path)
    if not ok:
        all_ok = False

if not all_ok:
    print("[HF-UPLOAD] One or more uploads failed — not deleting anything.", flush=True)
    sys.exit(1)

print("[HF-UPLOAD] All uploads succeeded. Proceeding with deletions.", flush=True)

import shutil

# Delete NQ RL checkpoint trees (uploaded above)
for local_dir, _ in checkpoints:
    root = local_dir.parent.parent.parent  # e.g. checkpoints/verl_condor_nq/<run>/
    if root.exists():
        print(f"[HF-UPLOAD] Deleting {root}", flush=True)
        shutil.rmtree(root)

# Delete stock SFT models (Qwen/Qwen2.5-{7,14}B-Instruct — already on HF, no upload needed)
sft_dirs = [
    Path("/data/user_data/jgibson2/condor/checkpoints/sft/qwen2.5_7b_instruct"),
    Path("/data/user_data/jgibson2/condor/checkpoints/sft/qwen2.5_14b_instruct"),
]
for d in sft_dirs:
    if d.exists():
        print(f"[HF-UPLOAD] Deleting stock SFT model: {d}", flush=True)
        shutil.rmtree(d)

print("[HF-UPLOAD] All deletions complete.", flush=True)
PYEOF

UPLOAD_EXIT=$?
echo "[HF-UPLOAD] End: $(date)  Exit: ${UPLOAD_EXIT}"
exit ${UPLOAD_EXIT}
