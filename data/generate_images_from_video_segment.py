
import cv2
import os
from pathlib import Path
import json
from natsort import natsorted
import argparse
def extract_frames_from_video(video_path, start_frame, end_frame, output_dir):
    """
    Extract frames from a video between start_frame and end_frame indices.
    
    Args:
        video_path (str): Path to the input video file
        start_frame (int): Starting frame index (inclusive)
        end_frame (int): Ending frame index (inclusive)
        output_dir (str): Directory to save the extracted frames
    """
    # Create output directory if it doesn't exist
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # Open the video file
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print(f"Error: Could not open video file {video_path}")
        return
    
    # Get total number of frames in the video
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Total frames in video: {total_frames}")
    if end_frame >= total_frames:
        end_frame = total_frames - 1
    # Validate frame indices
    if start_frame < 0 or end_frame >= total_frames:
        print(f"Error: Frame indices out of range. Video has {total_frames} frames.")
        print(f"Requested range: {start_frame} to {end_frame}")
        cap.release()
        return
    
    if start_frame > end_frame:
        print(f"Error: Start frame ({start_frame}) is greater than end frame ({end_frame})")
        cap.release()
        return
    
    # Set the starting frame position
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
    
    frame_count = 0
    current_frame_idx = start_frame
    
    print(f"Extracting frames from {start_frame} to {end_frame}...")
    
    while current_frame_idx <= end_frame:
        ret, frame = cap.read()
        
        if not ret:
            print(f"Warning: Could not read frame {current_frame_idx}")
            break
        
        # Save the frame
        frame_filename = f"{current_frame_idx:06d}.png"
        frame_path = os.path.join(output_dir, frame_filename)
        
        success = cv2.imwrite(frame_path, frame)
        if success:
            frame_count += 1
            if frame_count % 50 == 0:  # Progress update every 50 frames
                print(f"Extracted {frame_count} frames...")
        else:
            print(f"Error: Could not save frame {current_frame_idx}")
        
        current_frame_idx += 1
    
    cap.release()
    print(f"Successfully extracted {frame_count} frames to {output_dir}")

if __name__ == "__main__":
    # Configuration

    parser = argparse.ArgumentParser(description="Extract frames from video segments based on start and end frame indices.")
    parser.add_argument("--video_folder", type=str, required=True, help="Path to the folder containing video files.")        
    parser.add_argument("--output_folder", type=str, required=True, help="Path to the output folder for extracted frames.")
    parser.add_argument("--start_end_frame_json", type=str, required=True, help="Path to the JSON file with start and end frames.")
    args = parser.parse_args()

    video_path = args.video_folder
    output_dir = args.output_folder

    start_end_json_path = Path(args.start_end_frame_json)

    os.makedirs(output_dir, exist_ok=True)
    

    #import pdb; pdb.set_trace()        
    for i, video_files in enumerate(natsorted(os.listdir(video_path))):
        if (video_files.endswith('.mp4') or video_files.endswith('.avi')):
            video_file_path = os.path.join(video_path, video_files)
            print(f"Processing video file: {video_file_path}")
            output_dir_curr = os.path.join(output_dir, Path(video_files).stem, "rgb")
            print(f"Video path: {video_path}")
            print(f"Output directory: {output_dir_curr}")
            os.makedirs(output_dir_curr, exist_ok=True)
            
            # Extract frames

            with start_end_json_path.open("r", encoding="utf-8") as handle:
                raw_ranges = json.load(handle)
                if video_files[:-4] not in raw_ranges:
                    print(f"Warning: No frame range found for {video_files}. Skipping.")
                    continue
                start_frame, end_frame, _ = raw_ranges[video_files[:-4]]
                #if i == 0:
                start_frame = max(0, start_frame - 300)# adding padding of 100 frames before 
                # else:
                #     start_frame = start_frame

            print(f"Frame range: {start_frame} to {end_frame}")
          
            extract_frames_from_video(video_file_path, start_frame, end_frame + 2, output_dir_curr)
