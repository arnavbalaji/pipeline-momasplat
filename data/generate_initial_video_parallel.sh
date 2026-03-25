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
OUTPUT_ROOT=$(realpath "$OUTPUT_ROOT")

# Output subdirs/files
VIDEOS_DIR="$OUTPUT_ROOT/videos"
LOCAL_SE_FRAMES_JSON="$OUTPUT_ROOT/start_end_frames.json"
GLOBAL_SE_FRAMES_JSON="$OUTPUT_ROOT/global_start_end_frames.json"
MERGED_VIDEO="$OUTPUT_ROOT/merged.mp4"

# mkdir -p "$VIDEOS_DIR"

# echo "Running generate_videos_parallel.py (workers=$WORKERS)..."
# python3 pipeline_scripts/generate_videos_parallel.py \
#    --input_dir "$INPUT_DIR" \
#    --output_dir "$VIDEOS_DIR" \
#    --workers "$WORKERS"

echo "Running get_IL_frames_parallel.py (workers=$WORKERS)..."
python3 pipeline_scripts/data/get_IL_frames_parallel.py \
   --h5_path "$INPUT_DIR" \
   --output_json "$LOCAL_SE_FRAMES_JSON" \
   --out_images_path "$OUTPUT_ROOT/il_frames_start_end" \
   --workers "$WORKERS"

echo "Running get_colmap_start_frames.py..."
python3 pipeline_scripts/data/get_colmap_start_frames.py \
    --hdf5_path "$INPUT_DIR" \
    --start_end_frame_json "$LOCAL_SE_FRAMES_JSON" \
    --output_json "$GLOBAL_SE_FRAMES_JSON" \
    --videos_path "$VIDEOS_DIR"

echo "Running merge_videos.py..."
# python3 pipeline_scripts/merge_videos.py \
#     --folders "$VIDEOS_DIR" \
#     --output "$MERGED_VIDEO"

# echo "Running generate_images_from_video_segment_parallel.py (workers=$WORKERS)..."
# python3 pipeline_scripts/generate_images_from_video_segment_parallel.py \
#     --video_folder "$VIDEOS_DIR" \
#     --output_folder "$OUTPUT_ROOT/il_frames_padded" \
#     --start_end_frame_json "$LOCAL_SE_FRAMES_JSON" \
#     --workers "$WORKERS"

python3 pipeline_scripts/utility_scripts/generate_h5_files.py --original_h5_path $INPUT_DIR \
 --output_h5_root_dir $OUTPUT_ROOT/original_il_data \
--start_end_json $LOCAL_SE_FRAMES_JSON

python3 pipeline_scripts/tiago_gym/tiago_gym/scripts/create_dataset.py --data_path $OUTPUT_ROOT/original_il_data --save_path $OUTPUT_ROOT/processed_il_data
