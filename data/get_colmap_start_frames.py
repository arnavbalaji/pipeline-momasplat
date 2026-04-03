import glob
import h5py
import argparse
import json
import os
import pdb
import natsort
from tqdm import tqdm
if __name__ == "__main__":

    parser = argparse.ArgumentParser(description="Extract start frames from HDF5 files.")
    parser.add_argument("--hdf5_path", type=str, required=True, help="Path to the HDF5 file.")
    parser.add_argument("--start_end_frame_json", type=str, required=True, help="Path to the JSON file with start and end frames.")
    parser.add_argument("--output_json_path", type=str, required=True, help="Path to the output JSON file.")
    parser.add_argument("--videos_path", type=str, required=False, help="Path to the video files.")
    args = parser.parse_args()

    with open(args.start_end_frame_json, "r") as f:
        start_end_frames = json.load(f)

    out_dict = {}
    video_files = glob.glob(args.videos_path + "/*.mp4")
    video_files = natsort.natsorted(video_files)

    h5_files = glob.glob(args.hdf5_path + "/*.h5")
    h5_files = natsort.natsorted(h5_files)
    h5_files = [f for f in h5_files if os.path.basename(f).replace(".h5", ".mp4") in [os.path.basename(v) for v in video_files]]
    
    index = 0
   # pdb.set_trace()

    for h5_file in tqdm(h5_files, desc="Processing H5 files"):

        h5_base = os.path.basename(h5_file).replace(".h5", "")
        assert h5_base in start_end_frames, f"{h5_base} not in {args.start_end_frame_json}"

        with h5py.File(h5_file, "r") as f:
            il_start_global_idx = index + start_end_frames[h5_base][0]
            il_end_global_idx = index + start_end_frames[h5_base][1]
            il_nav_global_idx = index + start_end_frames[h5_base][2]
            index += f['obs']["tiago_head_image"].shape[0]
            demo_end =  index
            out_dict[h5_base] = [int(il_start_global_idx), int(il_end_global_idx), int(il_nav_global_idx), int(demo_end)]
            

    json.dump(out_dict, open(args.output_json_path, "w"))