import os
import argparse
import json
import numpy as np
from PIL import Image
from pathlib import Path

def get_mask_bbox(mask_path):
    """Finds the bounding box of the non-zero area in a mask."""
    mask = Image.open(mask_path).convert('L')
    mask_array = np.array(mask)
    
    rows = np.any(mask_array, axis=1)
    cols = np.any(mask_array, axis=0)
    
    if not np.any(rows) or not np.any(cols):
        return None 

    ymin, ymax = np.where(rows)[0][[0, -1]]
    xmin, xmax = np.where(cols)[0][[0, -1]]
    
    return xmin, ymin, xmax, ymax

def find_max_bbox_dims(basename_map):
    """Scans all masks to find the global maximum width and height."""
    print("Scanning masks to determine maximum crop dimensions...")
    max_w = 0
    max_h = 0
    
    for stem, paths in basename_map.items():
        bbox = get_mask_bbox(paths['mask'])
        if bbox:
            xmin, ymin, xmax, ymax = bbox
            max_w = max(max_w, xmax - xmin)
            max_h = max(max_h, ymax - ymin)
            
    print(f"Calculated dynamic size: {max_w}x{max_h}px")
    return max_w, max_h

def process_datasets(rgb_dir, mask_dir, out_dir):
    exts = ('.png', '.jpg', '.jpeg', '.tif', '.tiff')
    
    # Map files by stem
    rgb_files = {Path(f).stem: os.path.join(rgb_dir, f) for f in os.listdir(rgb_dir) if f.lower().endswith(exts)}
    mask_files = {Path(f).stem: os.path.join(mask_dir, f) for f in os.listdir(mask_dir) if f.lower().endswith(exts)}
    
    common_stems = sorted(list(set(rgb_files.keys()) & set(mask_files.keys())))

    if not common_stems:
        print("No matching file stems found.")
        return

    basename_map = {stem: {'rgb': rgb_files[stem], 'mask': mask_files[stem]} for stem in common_stems}

    # Pass 1: Determine Global Dimensions
    mw, mh = find_max_bbox_dims(basename_map)
    TARGET_W, TARGET_H = int(mw), int(mh)
    
    os.makedirs(out_dir, exist_ok=True)
    metadata = {}

    # Pass 2: Process and Save RGB only
    for stem in common_stems:
        rgb_path = basename_map[stem]['rgb']
        mask_path = basename_map[stem]['mask']
        
        bbox = get_mask_bbox(mask_path)
        if bbox is None:
            continue
            
        xmin, ymin, xmax, ymax = bbox
        # Calculate center based on the mask's specific object
        center_x, center_y = (xmin + xmax) // 2, (ymin + ymax) // 2
        
        # Calculate the top-left corner for the crop
        left = int(center_x - (TARGET_W // 2))
        top = int(center_y - (TARGET_H // 2))
        right, bottom = left + TARGET_W, top + TARGET_H
        
        with Image.open(rgb_path) as img:
            ext = Path(rgb_path).suffix
            # Create the padded canvas
            canvas = Image.new(img.mode, (TARGET_W, TARGET_H), (255, 255, 255))
            
            img_w, img_h = img.size
            
            # Intersection of crop box and actual image boundaries
            src_l, src_t = max(0, left), max(0, top)
            src_r, src_b = min(img_w, right), min(img_h, bottom)
            
            # Where to paste on the canvas (handles negative offsets/padding)
            paste_x, paste_y = max(0, -left), max(0, -top)
            
            if src_r > src_l and src_b > src_t:
                region = img.crop((src_l, src_t, src_r, src_b))
                canvas.paste(region, (paste_x, paste_y))
            
            # Save directly to output folder
            canvas.save(os.path.join(out_dir, f"{stem}{ext}"))
        
        metadata[stem] = {
            "offset_x": int(left),
            "offset_y": int(top),
            "width": int(TARGET_W),
            "height": int(TARGET_H),
            "center": [int(center_x), int(center_y)]
        }
        print(f"Processed {stem}")

    with open(os.path.join(out_dir, "offsets.json"), 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=4)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rgb", required=True)
    parser.add_argument("--mask", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    process_datasets(args.rgb, args.mask, args.output)