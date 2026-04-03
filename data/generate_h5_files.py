#!/usr/bin/env python3
import argparse, os, json
import cv2, h5py
from natsort import natsorted
from tqdm import tqdm


def copy_or_slice_dataset(obj, dst_parent, name, start, end, ref_len):
    if isinstance(obj, h5py.Dataset) and obj.ndim >= 1 and obj.shape[0] == ref_len:
        dset = dst_parent.create_dataset(name, shape=(end - start,) + obj.shape[1:], dtype=obj.dtype)
        dset[...] = obj[start:end]
        for k, v in obj.attrs.items(): dset.attrs[k] = v
    else:
        obj.file.copy(obj, dst_parent, name=name)

def build_obs_sliced(src_obs, dst_parent, start, end, ref_len, use_generated=None, convert_bgr2rgb=False):
    obs_dst = dst_parent.create_group("obs")
    for k, v in src_obs.attrs.items(): obs_dst.attrs[k] = v

    for name in ("left", "right"):
        if name in src_obs:
            copy_or_slice_dataset(src_obs[name], obs_dst, name, start, end, ref_len)

    # tiago_head_image
    if use_generated is None:
        # slice original frames
        src_img = src_obs["tiago_head_image"]
        dset = obs_dst.create_dataset("tiago_head_image",
                                      shape=(end - start,) + src_img.shape[1:], dtype=src_img.dtype)
        dset[...] = src_img[start:end]
        for k, v in src_img.attrs.items(): dset.attrs[k] = v
    else:
        imgs = use_generated
        first = cv2.imread(imgs[0], cv2.IMREAD_COLOR)
        if first is None: raise RuntimeError(f"Failed to read {imgs[0]}")
        if convert_bgr2rgb: first = cv2.cvtColor(first, cv2.COLOR_BGR2RGB)
        H, W, C = first.shape
        if C != 3: raise ValueError(f"Expected 3 channels, got {first.shape}")
        dset = obs_dst.create_dataset("tiago_head_image", shape=(len(imgs), H, W, 3), dtype="uint8")
        # preserve attrs from source if present
        if "tiago_head_image" in src_obs:
            for k, v in src_obs["tiago_head_image"].attrs.items(): dset.attrs[k] = v
        dset[0] = first
        for i, pth in enumerate(imgs[1:], start=1):
            im = cv2.imread(pth, cv2.IMREAD_COLOR)
            if im is None: raise RuntimeError(f"Failed to read {pth}")
            if convert_bgr2rgb: im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
            if im.shape != (H, W, 3): raise ValueError(f"Shape mismatch {pth}: {im.shape} != {(H, W, 3)}")
            dset[i] = im

def main():
    p = argparse.ArgumentParser(description="Generate sliced HDF5 files from image directories.")
   
    p.add_argument("--output_h5_root_dir", required=True, help="Output dir for HDF5 files")
    p.add_argument("--original_h5_path", required=True, help="Dir containing original .h5 files")
    p.add_argument("--convert_bgr2rgb", action="store_true", help="Convert BGR->RGB before writing")
    p.add_argument("--start_end_json", required=True, help="JSON file with start/end frame indices")
    args = p.parse_args()

    os.makedirs(args.output_h5_root_dir, exist_ok=True)
    #import pdb; pdb.set_trace()
    h5_files = [f for f in natsorted(os.listdir(args.original_h5_path)) if f.lower().endswith(".h5")]
    start_end = json.load(open(args.start_end_json, "r"))
    for h5_file in tqdm(h5_files, desc="Generating H5 files"):
        demo = h5_file[:-3]
        start, end, _ = start_end.get(demo)

        if start >= end:
            print(f"[skip] {demo}: start >= end ({start} >= {end})")
            continue
        start = max(0, start - 5)
        end = end + 5
 
        src_path = os.path.join(args.original_h5_path, h5_file)
        
        #demo_dir = os.path.join(args.generated_images_dir, demo)

        with h5py.File(src_path, "r") as src:
            if "obs" not in src or "tiago_head_image" not in src["obs"]:
                print(f"[skip] {demo}: missing obs/tiago_head_image in source")
                continue
            ref_len = src["obs"]["tiago_head_image"].shape[0]
            end = min(end, ref_len)
            # if not (0 <= start < end <= ref_len):
            #     print(f"[skip] {demo}: bad indices {start}:{end} (ref_len={ref_len})")
            #     continue

            # ---- (A) save sliced original demo ----
            sliced_out = os.path.join(args.output_h5_root_dir, f"{demo}.h5")
            if os.path.exists(sliced_out):
                print(f"[skip] {sliced_out} already exists")
                continue
            with h5py.File(sliced_out, "w") as dst_slice:
                for k, obj in src.items():
                    if k == "obs": continue
                    end = min(end, ref_len)
                    copy_or_slice_dataset(obj, dst_slice, k, start, end, ref_len)
                build_obs_sliced(src["obs"], dst_slice, start, end, ref_len, use_generated=None)
            print(f"[ok] {sliced_out}  slice={start}:{end} (original)")

if __name__ == "__main__":
    main()
