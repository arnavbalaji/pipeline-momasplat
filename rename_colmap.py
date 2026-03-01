#!/usr/bin/env python3
import os
import re
import pycolmap


def extract_number(name):
    """
    Extract the numeric part from names like 'frame_0000000149.jpg'.
    Returns an int: 149.
    """
    m = re.search(r"(\d+)", name)
    if not m:
        raise ValueError(f"No digits found in image name: {name}")
    return int(m.group(1))


def rewrite_model_numeric(input_model_dir, output_model_dir,
                          digits=6, new_ext=".png"):
    os.makedirs(output_model_dir, exist_ok=True)

    print(f"Loading model from: {input_model_dir}")
    recon = pycolmap.Reconstruction(input_model_dir)

    for image_id, img in recon.images.items():
        number = extract_number(img.name)          # e.g., 149
        new_name = f"{number:0{digits}d}{new_ext}"  # → 000149.png
        print(f"{img.name} → {new_name}")
        img.name = new_name                        # modify in-place

    recon.write_text(output_model_dir)
    print(f"Saved updated model to: {output_model_dir}")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--input_model", required=True)
    p.add_argument("--output_model", required=True)
    p.add_argument("--digits", type=int, default=6,
                   help="Zero-padding width")
    p.add_argument("--ext", type=str, default=".png",
                   help="New file extension")
    args = p.parse_args()

    rewrite_model_numeric(
        args.input_model,
        args.output_model,
        digits=args.digits,
        new_ext=args.ext,
    )
