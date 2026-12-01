#!/bin/bash
#SBATCH --job-name=export_maniskill_state
#SBATCH --partition=long-cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=2:59:00
#SBATCH --output=export_maniskill_state-%j.out
# Exports one ManiSkill task's regenerated demos as a LeRobot dataset with observation.object_state: the task's
# OBJECTS' poses (for state policies, e.g. mini-grp's MLP), from the demos' recorded env states, so nothing is
# re-simulated. Exported one MP4 per episode, then relaid out into 100 MB MP4s, as regenerate_libero_state.sh does.
# It doesn't push: after checking the log, push the export as gberseth/maniskill_<task>_state_lerobot. Run from the
# repo root on mila (default task PushT-v1):
#   sbatch experiments/robot/maniskill/export_maniskill_state.sh [env_id] [name]
set -e
ENV_ID=${1:-PushT-v1}
NAME=${2:-pusht}
PY=.venv/bin/python
EPISODES=$SLURM_TMPDIR/maniskill_${NAME}_state_per_episode
TMP=$SLURM_TMPDIR/maniskill_${NAME}_state
OUT=/network/projects/real-g-grp/maniskill/lerobot/${NAME}_state
$PY experiments/robot/maniskill/regenerate_maniskill_dataset.py push --object_state --no_push \
    --env_ids $ENV_ID --target_dir /network/projects/real-g-grp/maniskill --lerobot_root $EPISODES \
    --hf_repo_id gberseth/maniskill_${NAME}_state_lerobot --video_files_size_in_mb 0.000001
$PY experiments/robot/libero/relayout_lerobot_videos.py $EPISODES $TMP --video_files_size_in_mb 100
ls -la $TMP/meta $TMP/data/*/ $TMP/videos/*/chunk-000
rm -rf $OUT && cp -r $TMP $OUT
$PY experiments/robot/libero/relayout_lerobot_videos.py $EPISODES $OUT --check_only
echo "$ENV_ID done: $OUT"
