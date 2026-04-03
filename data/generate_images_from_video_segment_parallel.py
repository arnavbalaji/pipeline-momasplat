import cv2
import os
from pathlib import Path
import json
from natsort import natsorted
import argparse
from tqdm import tqdm


def extract_frames_from_video(video_path, start_frame, end_frame, output_dir):
    """
    Extract frames from a video between start_frame and end_frame indices.

    Args:
        video_path (str): Path to the input video file
        start_frame (int): Starting frame index (inclusive)
        end_frame (int): Ending frame index (inclusive)
        output_dir (str): Directory to save the extracted frames
    """
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video file {video_path}")
        return

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Total frames in video: {total_frames}")
    if end_frame >= total_frames:
        end_frame = total_frames - 1

    if start_frame < 0 or end_frame >= total_frames:
        print(f"Error: Frame indices out of range. Video has {total_frames} frames.")
        print(f"Requested range: {start_frame} to {end_frame}")
        cap.release()
        return

    if start_frame > end_frame:
        print(f"Error: Start frame ({start_frame}) is greater than end frame ({end_frame})")
        cap.release()
        return

    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    frame_count = 0
    current_frame_idx = start_frame
    print(f"Extracting frames from {start_frame} to {end_frame}...")

    with tqdm(total=end_frame - start_frame + 1, desc=os.path.basename(output_dir), leave=False) as pbar:
        while current_frame_idx <= end_frame:
            ret, frame = cap.read()
            if not ret:
                print(f"Warning: Could not read frame {current_frame_idx}")
                break
            frame_path = os.path.join(output_dir, f"{current_frame_idx:06d}.png")
            success = cv2.imwrite(frame_path, frame)
            if success:
                frame_count += 1
            else:
                print(f"Error: Could not save frame {current_frame_idx}")
            current_frame_idx += 1
            pbar.update(1)

    cap.release()
    print(f"Successfully extracted {frame_count} frames to {output_dir}")


def process_single_video(args_tuple):
    video_file_path, start_frame, end_frame, output_dir_curr = args_tuple
    actual_end = end_frame + 2
    expected_frames = actual_end - start_frame + 1
    if os.path.isdir(output_dir_curr) and len(os.listdir(output_dir_curr)) > 0:
        num_existing = len(os.listdir(output_dir_curr))
        if num_existing >= expected_frames:
            print(f"Skipping (already has {num_existing}/{expected_frames} frames): {output_dir_curr}")
            return
        print(f"Frame count mismatch ({num_existing}/{expected_frames}), re-extracting: {output_dir_curr}")
    print(f"Processing video file: {video_file_path}")
    os.makedirs(output_dir_curr, exist_ok=True)
    extract_frames_from_video(video_file_path, start_frame, actual_end, output_dir_curr)


if __name__ == '__main__':
    from processing_utils.parallel_runner import pool_map

    parser = argparse.ArgumentParser(description='Extract video frames in parallel')
    parser.add_argument('--video_folder', type=str, required=True,
                        help='Folder containing input video files')
    parser.add_argument('--output_folder', type=str, required=True,
                        help='Root output folder for extracted frames')
    parser.add_argument('--start_end_frame_json', type=str, required=True,
                        help='JSON file mapping video stem -> [start, end, nav_end]')
    parser.add_argument('--workers', type=int, default=None,
                        help='Number of parallel workers (default: cpu_count // 2)')
    args = parser.parse_args()

    os.makedirs(args.output_folder, exist_ok=True)

    # Load JSON once before the loop
    with open(args.start_end_frame_json, 'r', encoding='utf-8') as f:
        raw_ranges = json.load(f)

    job_args = []
    for video_file in natsorted(os.listdir(args.video_folder)):
        if not (video_file.endswith('.mp4') or video_file.endswith('.avi')):
            continue
        stem = Path(video_file).stem
        if stem not in raw_ranges:
            print(f"Warning: No frame range for {video_file}. Skipping.")
            continue
        start_frame, end_frame, nav_end_frame = raw_ranges[stem]
       # start_frame = max(nav_end_frame - 10, 0)
        start_frame = 0
        output_dir_curr = os.path.join(args.output_folder, stem, 'rgb')
        video_file_path = os.path.join(args.video_folder, video_file)
        job_args.append((video_file_path, start_frame, end_frame, output_dir_curr))

    print(f"Processing {len(job_args)} videos")
    pool_map(process_single_video, job_args, n_workers=args.workers, desc="Extracting frames")
    print("Frame extraction complete.")
