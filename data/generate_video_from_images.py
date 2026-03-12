

import cv2
import os
import glob
import re
from pathlib import Path
import numpy as np

def natural_sort_key(text):
    """
    Key function for natural sorting (handles numbers correctly)
    e.g., rendered_1.png, rendered_2.png, ..., rendered_10.png
    """
    def convert(text):
        return int(text) if text.isdigit() else text.lower()
    return [convert(c) for c in re.split('([0-9]+)', text)]

def create_video_from_images(input_dir, output_video_path, fps=30):
    """
    Create a video from images in a directory.
    
    Args:
        input_dir (str): Directory containing the images
        output_video_path (str): Path for the output video file
        fps (int): Frames per second for the output video
    """
    # Find all PNG images in the directory
    image_pattern = os.path.join(input_dir, "*.png")
    image_files = glob.glob(image_pattern)
    
    if not image_files:
        print(f"No PNG images found in {input_dir}")
        return False
    
    # Sort images naturally (by frame number)
    image_files.sort(key=natural_sort_key)
    
    print(f"Found {len(image_files)} images in {input_dir}")
    
    # Read the first image to get dimensions
    first_image = cv2.imread(image_files[0])
    if first_image is None:
        print(f"Error: Could not read first image {image_files[0]}")
        return False
    
    height, width, layers = first_image.shape
    
    # Define the codec and create VideoWriter object
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))
    
    if not out.isOpened():
        print(f"Error: Could not open video writer for {output_video_path}")
        return False
    
    # Process each image
    for i, image_file in enumerate(image_files):
        img = cv2.imread(image_file)
        if img is None:
            print(f"Warning: Could not read image {image_file}")
            continue
        
        # Resize image if dimensions don't match
        if img.shape[:2] != (height, width):
            img = cv2.resize(img, (width, height))
        
        out.write(img)
        
        # Progress update
        if (i + 1) % 50 == 0:
            print(f"Processed {i + 1}/{len(image_files)} images...")
    
    # Release everything
    out.release()
    print(f"Video saved: {output_video_path}")
    return True

def process_demo_folders(root_dir, output_base_dir, fps=30):
    """
    Process all demo folders and their subfolders to create videos.
    
    Args:
        root_dir (str): Root directory containing demo folders
        output_base_dir (str): Base directory for output videos
        fps (int): Frames per second for videos
    """
    root_path = Path(root_dir)
    output_path = Path(output_base_dir)
    
    if not root_path.exists():
        print(f"Error: Root directory {root_dir} does not exist")
        return
    
    # Create output base directory
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Find all demo directories
    demo_dirs = [d for d in root_path.iterdir() if d.is_dir() and d.name.startswith('demo_')]
    demo_dirs.sort()
    
    if not demo_dirs:
        print(f"No demo directories found in {root_dir}")
        return
    
    print(f"Found {len(demo_dirs)} demo directories: {[d.name for d in demo_dirs]}")
    
    total_videos = 0
    successful_videos = 0
    
    # Process each demo directory
    for demo_dir in demo_dirs:
        print(f"\n--- Processing {demo_dir.name} ---")
        
        # Create output directory for this demo
        demo_output_dir = output_path / demo_dir.name
        demo_output_dir.mkdir(parents=True, exist_ok=True)
        
        # Find all subfolders in the demo directory
        subfolders = [d for d in demo_dir.iterdir() if d.is_dir()]
        subfolders.sort()
        
        print(f"Found {len(subfolders)} subfolders in {demo_dir.name}")
        
        for subfolder in subfolders:
            print(f"Processing subfolder: {subfolder.name}")
            
            # Create output video filename
            video_filename = f"{demo_dir.name}_{subfolder.name}.mp4"
            output_video_path = demo_output_dir / video_filename
            
            total_videos += 1
            
            # Create video from images in this subfolder
            success = create_video_from_images(
                str(subfolder), 
                str(output_video_path), 
                fps
            )
            
            if success:
                successful_videos += 1
                print(f"✓ Successfully created: {output_video_path}")
            else:
                print(f"✗ Failed to create: {output_video_path}")
    
    print(f"\n=== Summary ===")
    print(f"Total videos attempted: {total_videos}")
    print(f"Successful videos: {successful_videos}")
    print(f"Failed videos: {total_videos - successful_videos}")
    print(f"Output directory: {output_base_dir}")

if __name__ == "__main__":
    # Configuration
    root_dir = "test_rotations"
    output_base_dir = "videos_generated_rotations"
    fps = 10  # Frames per second
    
    print("=== Video Generation from Blended Images ===")
    print(f"Input directory: {root_dir}")
    print(f"Output directory: {output_base_dir}")
    print(f"FPS: {fps}")
    
    # Process all demo folders
    process_demo_folders(root_dir, output_base_dir, fps)