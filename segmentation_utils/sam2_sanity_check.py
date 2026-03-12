import os
import argparse
import random
import cv2
import json
from PIL import Image

parser = argparse.ArgumentParser()
parser.add_argument("--root_dir", type=str, help="Root directory containing SAM2 outputs.")
parser.add_argument("--num_objects", type=int, help="Number of objects expected in the scene.")
parser.add_argument("--global_start_end_json", type=str, help="JSON file with global start and end frames for demos.")
parser.add_argument("--out_dir", type=str, help="Output directory for validation results.")
parser.add_argument("--colmap_path", type=str, help="Path to COLMAP frames directory.")

def validate_directories(root_dir, num_objects, global_start_end_json, out_dir, colmap_path):
    os.makedirs(out_dir, exist_ok=True)    
    global_start_end_json = json.load(open(global_start_end_json))
    require_dir = ["scene_colmap/scene_masks", "il_frames_padded/merged_demos_combined"]
    for i in range(num_objects):
        require_dir.append(f"il_frames_padded/merged_demos_{i}")
    for d in require_dir:
        #if "colmap" in d:
        full_path = os.path.join(os.path.dirname(root_dir), d)
        # else:
        #     full_path = os.path.join(root_dir, d)
        if not os.path.exists(full_path):
            raise FileNotFoundError(f"Required directory not found: {full_path}")
    
    num_demos = len(global_start_end_json.keys())
    demos = list(global_start_end_json.keys())         # for f in files:
    #import pdb; pdb.set_trace()
    root_dir = os.path.dirname(root_dir)
    prev_end = 0
    for demo in demos:

        out_dir_demo = os.path.join(out_dir, f"demo_{demo}")
        os.makedirs(out_dir_demo, exist_ok=True)
        start_end = global_start_end_json[str(demo)]
        start_frame = prev_end
        end_frame = start_end[3]  # last element = first frame of next demo (exclusive)
        prev_end = end_frame
        all_files = sorted([f for f in os.listdir(os.path.join(root_dir, "il_frames_padded", "merged_demos_combined", "masks_combined"))
                            if start_frame <= int(os.path.splitext(f)[0]) < end_frame])
        files = all_files[::5]
        gif_frames = []
        for f in files:

            scene_mask_path = os.path.join(root_dir, "scene_colmap/scene_masks", f)
            scene_mask_rgb = cv2.imread(scene_mask_path)
            combined_mask = scene_mask_rgb.copy()
            original_rgb = os.path.join(root_dir, "scene_colmap", "frames", f)
            #original_rgb_image = cv2.imread(original_rgb)
            combined_mask = os.path.join(root_dir, "il_frames_padded", f"merged_demos_combined", "masks_combined", f)
            combined_mask_rgb = os.path.join(root_dir, "il_frames_padded", f"merged_demos_combined", "masked_rgb_combined", f)

            #wrote a collage

            collage = cv2.hconcat([scene_mask_rgb, cv2.imread(combined_mask), cv2.imread(combined_mask_rgb)])
            h, w = collage.shape[:2]
            collage_small = cv2.resize(collage, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
            gif_frames.append(Image.fromarray(cv2.cvtColor(collage_small, cv2.COLOR_BGR2RGB)))

        if gif_frames:
            gif_path = os.path.join(out_dir_demo, "demo.gif")
            gif_frames[0].save(gif_path, save_all=True, append_images=gif_frames[1:], duration=50, loop=0)

        for obj_id in range(num_objects):

            out_dir_obj = os.path.join(out_dir_demo, f"merged_demos_{obj_id}")
            num_mask_images = len(os.listdir(os.path.join(root_dir, "il_frames_padded", f"merged_demos_{obj_id}/masks_{obj_id}")))
            num_rgb_images = len(os.listdir(os.path.join(root_dir, "il_frames_padded", f"merged_demos_{obj_id}/masked_rgb_{obj_id}")))
            assert num_mask_images == num_rgb_images, f"Mismatch in number of mask and rgb images for object {obj_id} in demo {demo}. {num_mask_images} masks vs {num_rgb_images} rgb images."
            
            #assert len(os.listdir(os.path.join(root_dir, f"merged_demos_{obj_id}/masks_{obj_id}"))) == len(os.listdir(os.path.join(root_dir, f"merged_demos_combined/masks_combined"))), \
            
          #  assert len(os.listdir(os.path.join(root_dir, f"merged_demos_{obj_id}/masks_{obj_id}"))) == len(os.listdir(os.path.join(root_dir, f"merged_demos_{obj_id}/masked_rgb_{obj_id}"))),"f\"Mismatch in number of rgb files for object {obj_id} in demo {demo}.\""
     
if __name__ == "__main__":

    args = parser.parse_args()

    validate_directories(args.root_dir, args.num_objects, args.global_start_end_json, args.out_dir, args.colmap_path)

