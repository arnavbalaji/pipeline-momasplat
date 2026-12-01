#!/bin/bash
set -e

# Add pipeline_scripts to PYTHONPATH so processing_utils is importable
SCRIPT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
export PYTHONPATH="${SCRIPT_DIR}:${PYTHONPATH}"

if [ "$#" -lt 2 ] || [ "$#" -gt 3 ]; then
    echo "Usage: $0 <input_dir> <output_root_dir> [workers]"
    exit 1
fi

INPUT_DIR=$1
OUTPUT_ROOT=$2
WORKERS=${3:-$(nproc)}

# Normalize paths
INPUT_DIR=$(realpath "$INPUT_DIR")
OUTPUT_ROOT=$(mkdir -p "$OUTPUT_ROOT" && realpath "$OUTPUT_ROOT")

# EFS staging: when input or output lives under /mnt/efs, run the pipeline against
# a local NVMe scratch dir for speed and rsync the output back on exit. The
# input is always read-only; the output bind-mount is one-way local→EFS.
ORIG_INPUT_DIR="$INPUT_DIR"
ORIG_OUTPUT_ROOT="$OUTPUT_ROOT"
SYNC_OUTPUT_BACK=0

if [[ "$INPUT_DIR" == /mnt/efs/* || "$OUTPUT_ROOT" == /mnt/efs/* ]]; then
    STAGE_BASE="${PIPELINE_LOCAL_SCRATCH:-/home/ec2-user/pipeline_scratch}"
    STAGE_DIR="$STAGE_BASE/$(basename "$ORIG_INPUT_DIR")"
    mkdir -p "$STAGE_DIR"
    echo "[stage] EFS path detected; using local scratch $STAGE_DIR"

    if [[ "$INPUT_DIR" == /mnt/efs/* ]]; then
        echo "[stage] Syncing input $INPUT_DIR -> $STAGE_DIR/input/"
        mkdir -p "$STAGE_DIR/input"
        rsync -a --info=progress2 "$INPUT_DIR/" "$STAGE_DIR/input/"
        INPUT_DIR="$STAGE_DIR/input"
    fi

    if [[ "$OUTPUT_ROOT" == /mnt/efs/* ]]; then
        OUTPUT_ROOT="$STAGE_DIR/output"
        mkdir -p "$OUTPUT_ROOT"
        SYNC_OUTPUT_BACK=1
        echo "[stage] Output staged at $OUTPUT_ROOT; will rsync back to $ORIG_OUTPUT_ROOT on exit"
        # Pre-seed the local output with whatever already exists on EFS so
        # per-step skip logic works on re-runs.
        if [ -n "$(ls -A "$ORIG_OUTPUT_ROOT" 2>/dev/null)" ]; then
            echo "[stage] Pre-seeding $OUTPUT_ROOT/ from $ORIG_OUTPUT_ROOT/"
            rsync -a "$ORIG_OUTPUT_ROOT/" "$OUTPUT_ROOT/"
        fi
    fi

    # Default behavior: DEFER the rsync. The output stays on local NVMe so
    # downstream stages (segmentation, gsplat) can keep reading from there
    # without paying EFS latency twice. To opt back into auto-rsync at script
    # exit, set PIPELINE_DEFER_RSYNC=0. To trigger a manual sync at any point:
    #   bash data/sync_to_efs.sh <output_root>
    trap '
        if [ "$SYNC_OUTPUT_BACK" = "1" ] && [ "${PIPELINE_DEFER_RSYNC:-1}" = "0" ]; then
            echo "[stage] Syncing $OUTPUT_ROOT/ -> $ORIG_OUTPUT_ROOT/"
            mkdir -p "$ORIG_OUTPUT_ROOT"
            rsync -a "$OUTPUT_ROOT/" "$ORIG_OUTPUT_ROOT/"
        elif [ "$SYNC_OUTPUT_BACK" = "1" ]; then
            echo "[stage] auto-rsync deferred (default). Local stage at $OUTPUT_ROOT/"
            echo "        run `bash data/sync_to_efs.sh $OUTPUT_ROOT` to push to $ORIG_OUTPUT_ROOT/"
        fi
    ' EXIT
fi

# Surface original (pre-staging) paths so wandb_init.py can record them
export ORIG_INPUT_DIR ORIG_OUTPUT_ROOT

# Copy dataset-level sidecar JSONs (metadata.json, data_params.json, skip_demos.json)
# from the source dataset dir into the *_processed output dir, so downstream
# stages can read them without reaching back to the input. Source is always
# ORIG_INPUT_DIR (the canonical location, even when input is staged locally).
for SIDECAR in metadata.json data_params.json skip_demos.json; do
    if [ -f "$ORIG_INPUT_DIR/$SIDECAR" ]; then
        cp -f "$ORIG_INPUT_DIR/$SIDECAR" "$OUTPUT_ROOT/$SIDECAR"
        # Also mirror to the EFS destination so it lands there even when output is staged locally
        if [ "$ORIG_OUTPUT_ROOT" != "$OUTPUT_ROOT" ]; then
            mkdir -p "$ORIG_OUTPUT_ROOT"
            cp -f "$ORIG_INPUT_DIR/$SIDECAR" "$ORIG_OUTPUT_ROOT/$SIDECAR"
        fi
        echo "[sidecar] copied $SIDECAR -> $OUTPUT_ROOT/"
    fi
done

# Output subdirs/files
VIDEOS_DIR="$OUTPUT_ROOT/videos"
LOCAL_SE_FRAMES_JSON="$OUTPUT_ROOT/start_end_frames.json"
GLOBAL_SE_FRAMES_JSON="$OUTPUT_ROOT/global_start_end_frames.json"
MERGED_VIDEO="$OUTPUT_ROOT/merged.mp4"

mkdir -p "$VIDEOS_DIR"

# Auto-load wandb API key from EFS secrets dir if not already set in env or
# ~/.netrc. Avoids hard-coding the key in the repo / shell history. Override
# the path via WANDB_API_KEY_FILE.
if [ -z "$WANDB_API_KEY" ] && [ ! -f "$HOME/.netrc" ]; then
    WANDB_API_KEY_FILE="${WANDB_API_KEY_FILE:-/mnt/efs/.secrets/wandb_api_key}"
    if [ -r "$WANDB_API_KEY_FILE" ]; then
        export WANDB_API_KEY=$(tr -d '[:space:]' < "$WANDB_API_KEY_FILE")
        echo "[wandb] Loaded API key from $WANDB_API_KEY_FILE"
    fi
fi

echo "Initializing wandb run..."
python3 -m processing_utils.wandb_init "$INPUT_DIR" "$OUTPUT_ROOT" preprocess
set -a
# shellcheck disable=SC1091
source "$OUTPUT_ROOT/.wandb_env"
set +a

PIPELINE_T0=$(date +%s)

echo "Running get_IL_frames_parallel.py (workers=$WORKERS)..."
python3 "$SCRIPT_DIR/data/get_IL_frames_parallel.py" \
   --h5_path "$INPUT_DIR" \
   --output_json "$LOCAL_SE_FRAMES_JSON" \
   --out_images_path "$OUTPUT_ROOT/il_frames_start_end" \
   --workers "$WORKERS"

# SOURCE_BGR=1 for REAL-WORLD captures, whose obs/tiago_head_image is stored BGR.
# Sim h5 is RGB, so the default (unset) keeps the original behaviour.
SOURCE_BGR_FLAG=""
if [ "${SOURCE_BGR:-0}" = "1" ]; then SOURCE_BGR_FLAG="--source_bgr"; fi

echo "Running preprocess_demos_parallel.py (workers=$WORKERS, source_bgr=${SOURCE_BGR:-0})..."
python3 "$SCRIPT_DIR/data/preprocess_demos_parallel.py" \
   --input_dir "$INPUT_DIR" \
   --output_root "$OUTPUT_ROOT" \
   --start_end_json "$LOCAL_SE_FRAMES_JSON" \
   --workers "$WORKERS" $SOURCE_BGR_FLAG

echo "Running get_colmap_start_frames.py..."
python3 "$SCRIPT_DIR/data/get_colmap_start_frames.py" \
    --hdf5_path "$INPUT_DIR" \
    --start_end_frame_json "$LOCAL_SE_FRAMES_JSON" \
    --output_json_path "$GLOBAL_SE_FRAMES_JSON" \
    --videos_path "$VIDEOS_DIR"

echo "Running merge_videos.py..."
python3 "$SCRIPT_DIR/data/merge_videos.py" \
    --folders "$VIDEOS_DIR" \
    --output "$MERGED_VIDEO"

python3 "$SCRIPT_DIR/create_dataset.py" --data_path "$OUTPUT_ROOT/original_il_data" --save_path "$OUTPUT_ROOT/processed_il_data" --vis_dir "$OUTPUT_ROOT/processed_il_vis" --convert_to_rgb

# Single timing metric for the entire preprocessing stage (covers all 5 sub-steps).
# Per-step timings used to clutter the wandb panel and made the high-level
# "how long did preprocessing take" answer hard to spot.
PREPROCESSING_ELAPSED=$(( $(date +%s) - PIPELINE_T0 ))
python3 -c "
from processing_utils import wandb_logging
wandb_logging.resume_run('$OUTPUT_ROOT')
wandb_logging.log_step_timing('preprocessing_total', $PREPROCESSING_ELAPSED)
wandb_logging.finish()
"
