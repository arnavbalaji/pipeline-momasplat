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

def find_max_bbox_size(mask_dir, basename_map):
    """Pass 1: Scans all masks to find the largest dimension needed."""
    print("Scanning masks to determine maximum crop size...")
    max_dim = 0
    
    for base_name, paths in basename_map.items():
        mask_path = paths['mask']
        bbox = get_mask_bbox(mask_path)
        if bbox:
            xmin, ymin, xmax, ymax = bbox
            w = xmax - xmin
            h = ymax - ymin
            max_dim = max(max_dim, w, h)
            
    print(f"Calculated dynamic square size: {max_dim}px")
    return max_dim

def process_datasets(rgb_dir, mask_dir, out_dir, margin_factor):
    # Supported extensions
    exts = ('.png', '.jpg', '.jpeg', '.tif', '.tiff')
    
    # Create maps of { basename_without_ext : full_path }
    rgb_files = {Path(f).stem: os.path.join(rgb_dir, f) for f in os.listdir(rgb_dir) if f.lower().endswith(exts)}
    mask_files = {Path(f).stem: os.path.join(mask_dir, f) for f in os.listdir(mask_dir) if f.lower().endswith(exts)}
    
    # Find intersection of stems
    common_stems = sorted(list(set(rgb_files.keys()) & set(mask_files.keys())))

    if not common_stems:
        print("No matching file stems found between RGB and Mask folders.")
        return

    # Create a unified map for processing
    basename_map = {stem: {'rgb': rgb_files[stem], 'mask': mask_files[stem]} for stem in common_stems}

    # Pass 1: Determine the global SIZE
    SIZE = int(find_max_bbox_size(mask_dir, basename_map)  * margin_factor)

    if SIZE > 900:
        SIZE = 1080
    os.makedirs(os.path.join(out_dir), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "images"), exist_ok=True)
    
    json_path = os.path.join(out_dir, "offsets.json")
    metadata = {}

    # Pass 2: Process images
    for stem in common_stems:
        rgb_path = basename_map[stem]['rgb']
        mask_path = basename_map[stem]['mask']
        
        # Keep original extension for saving the cropped RGB image
        rgb_ext = Path(rgb_path).suffix
        
        bbox = get_mask_bbox(mask_path)
        if bbox is None:
            print(f"Skipping {stem}: Mask is empty.")
            continue
            
        xmin, ymin, xmax, ymax = bbox
        center_x, center_y = (xmin + xmax) // 2, (ymin + ymax) // 2
        
        offset_x = int(center_x - (SIZE // 2))
        offset_y = int(center_y - (SIZE // 2))
        
        left, top = offset_x, offset_y
        right, bottom = offset_x + SIZE, offset_y + SIZE
        
        with Image.open(rgb_path) as img:
            mode = img.mode
            canvas = Image.new(mode, (SIZE, SIZE), (255, 255, 255))

            img_w, img_h = img.size
            src_left, src_top = max(0, left), max(0, top)
            src_right, src_bottom = min(img_w, right), min(img_h, bottom)

            paste_x, paste_y = max(0, -left), max(0, -top)

            if src_right > src_left and src_bottom > src_top:
                region = img.crop((src_left, src_top, src_right, src_bottom))
                canvas.paste(region, (paste_x, paste_y))

            # Save with the original stem and extension to out_dir/images
            canvas.save(os.path.join(out_dir, "images", f"{stem}{rgb_ext}"))
        
        metadata[stem] = {
            "offset_x": int(offset_x),
            "offset_y": int(offset_y),
            "width": int(SIZE),
            "height": int(SIZE),
            "center": [int(center_x), int(center_y)]
        }
        print(f"Processed {stem}")

    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(metadata, f, indent=4)
    
    print(f"\nMetadata saved to {json_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Cross-extension dynamic center crop.")
    parser.add_argument("--rgb", required=True, help="Input RGB images folder")
    parser.add_argument("--mask", required=True, help="Input Masks folder")
    parser.add_argument("--output", required=True, help="Output folder")
    parser.add_argument("--margin_factor", type=float, default=1.3, help="Factor to increase the crop size based on the largest bounding box dimension")
    
    args = parser.parse_args()
    process_datasets(args.rgb, args.mask, args.output, args.margin_factor)