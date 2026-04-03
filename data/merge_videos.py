# merge videos given N folders with videos as args (prints merge order)
import os
import subprocess
import argparse
import tempfile
from natsort import natsorted

VALID_EXTS = ('.mp4', '.avi', '.mov', '.mkv', '.m4v', '.webm')

def merge_videos(folders, output_file):
    all_videos = []

    # Collect videos from each folder, keeping the order of folders passed
    for folder_path in folders:
        if not os.path.isdir(folder_path):
            print(f"Warning: The folder '{folder_path}' does not exist. Skipping.")
            continue

        # Sorted top-level files only
        video_files = [f for f in os.listdir(folder_path)
                       if f.lower().endswith(VALID_EXTS)]
        #video_files.sort()
        video_files = natsorted(video_files)
        video_files = video_files
        # Use absolute paths to avoid concat path issues
        all_videos.extend(os.path.abspath(os.path.join(folder_path, f)) for f in video_files)

    if not all_videos:
        print("No video files found in the specified folders.")
        return

    # --- Print the order ---
    print(f"Merging {len(all_videos)} videos in this order:")
    for i, v in enumerate(all_videos, 1):
        print(f"{i:>3}. {v}")

    # Prepare a concat list for ffmpeg (absolute paths, properly quoted)
    def ff_escape(p):
        return p.replace('\\', '\\\\').replace("'", r"\'")

    with tempfile.NamedTemporaryFile(mode='w', delete=False, suffix='.txt', encoding='utf-8') as tf:
        for v in all_videos:
            tf.write(f"file '{ff_escape(v)}'\n")
        input_file_list = tf.name

    print(f"(ffmpeg concat list: {input_file_list})")

    # Merge with ffmpeg (stream copy)
    command = ['ffmpeg', '-y', '-f', 'concat', '-safe', '0', '-i', input_file_list, '-c', 'copy', output_file]

    try:
        subprocess.run(command, check=True)
        print(f"Videos merged successfully into '{output_file}'")
    except subprocess.CalledProcessError as e:
        print(f"An error occurred while merging videos (streams may be incompatible with -c copy): {e}")
        print("Try re-encoding instead:")
        print(f"ffmpeg -f concat -safe 0 -i {input_file_list} -c:v libx264 -pix_fmt yuv420p -crf 18 -preset veryfast "
              f"-c:a aac -b:a 192k -movflags +faststart {output_file}")

if __name__ == "__main__":
    arg_parser = argparse.ArgumentParser(description="Merge videos from the specified folders (top-level only).")
    arg_parser.add_argument('--folders', nargs='+', required=True, help="Paths to folders containing video files. Order matters.")
    arg_parser.add_argument('--output', type=str, default='merged_video.mp4', help="Output file name for the merged video.")
    args = arg_parser.parse_args()

    merge_videos(args.folders, args.output)
