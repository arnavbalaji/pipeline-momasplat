import os
import numpy as np
import h5py
import cv2
import json
import pickle
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial


SINGLE_HAND=True
def stats_for_actions_and_low_dim_obs(args, demos):
    action_list = []
    obs_list = {
        'right': [],
        'left': [],
        'base': [],
        'base_velocity': [],
    }
    for demo in demos:
        print(demo)
        with h5py.File(os.path.join(args.data_path, demo), 'r') as f:
            # action = np.concatenate((f['actions'][()][:, :9], f['actions'][()][:, 15:16]), axis=-1)
            action = f['actions'][()]
            action_list.append(action)

            # Skip obs keys the demo does not have. MoMaSplat-generated rollouts carry
            # {left, left_original, right, tiago_head_image}; the originally-collected sim demos
            # additionally carry base/base_velocity/scan/etc. Those extra fields are NOT usable
            # training signal here: `base` is CONSTANT within a demo and differs BETWEEN demos, so
            # it is a viewpoint label that would leak the viewpoint into a novel-view evaluation,
            # and `base_velocity` is identically zero (zero variance -> divide-by-zero when
            # normalising). Dropping them is what makes original and generated demos concatenable.
            for k in list(obs_list.keys()):
                if k not in f['obs']:
                    obs_list.pop(k, None)
                    continue
                obs_list[k].append(f['obs'][k][:])
    
    stats = {
        'mean': {},
        'std': {},
        'max': {},
        'min': {}
    }

    action_list = np.concatenate(action_list, axis=0)
    stats['mean']['actions'] = np.mean(action_list, axis=0)
    stats['std']['actions'] = np.std(action_list, axis=0)
    stats['max']['actions'] = np.max(action_list, axis=0)
    stats['min']['actions'] = np.min(action_list, axis=0)

    for k in obs_list:
        obs_list[k] = np.concatenate(obs_list[k], axis=0)
        stats['mean'][k] = np.mean(obs_list[k], axis=0)
        stats['std'][k] = np.std(obs_list[k], axis=0)
        stats['max'][k] = np.max(obs_list[k], axis=0)
        stats['min'][k] = np.min(obs_list[k], axis=0)

    print(stats)
    return stats

def _extract_head_joints(h5_file, n_frames):
    """Return head_joints as np.float32 array of shape (n_frames, 2).

    Two storage formats:
      - per-frame:  h5_file['obs/head_joints']  shape (T, 2)
                    (originals at /mnt/efs/man_merged_3viewpoints/)
      - per-demo:   h5_file.attrs['head_joints']  shape (2,) broadcast to (T, 2)
                    (generated at .../unified_out_varied_head_fixed_left_pose/)
    """
    if 'obs' in h5_file and 'head_joints' in h5_file['obs']:
        arr = np.asarray(h5_file['obs/head_joints'][:], dtype=np.float32)
        assert arr.shape == (n_frames, 2), \
            f"obs/head_joints shape {arr.shape} != ({n_frames}, 2)"
        return arr

    # MoMaSplat's HDF5Writer stores this as 'h5_head_joints' (see processing_utils/h5_writer.py),
    # NOT 'head_joints'. Accepting only the latter silently dropped EVERY generated rollout from the
    # dataset -- preprocess_demo treats a missing head_joints as "this is a nav demo" and returns None.
    _hj_key = 'head_joints' if 'head_joints' in h5_file.attrs else (
              'h5_head_joints' if 'h5_head_joints' in h5_file.attrs else None)
    if _hj_key is not None:
        v = np.asarray(h5_file.attrs[_hj_key], dtype=np.float32).reshape(-1)
        assert v.shape == (2,), f"attrs['{_hj_key}'] shape {v.shape} != (2,)"
        return np.broadcast_to(v[None, :], (n_frames, 2)).astype(np.float32).copy()

    raise KeyError(
        f"head_joints not found in {h5_file.filename}: "
        f"no obs/head_joints and no attrs['head_joints']"
    )


def preprocess(data, convert_to_rgb=False):
    d = {}
    for k in data.keys():
        if k == 'obs':
            d[k] = {}
            for obs_key in data[k].keys():
                if ('image' in obs_key or 'depth' in obs_key):
                  #  import pdb; pdb.set_trace()
                    obs_data = data[k][obs_key][:]
                    resized_obs_data = []
                    is_color_image = ('image' in obs_key) and ('depth' not in obs_key) and obs_data.ndim == 4 and obs_data.shape[-1] == 3
                    for img in obs_data:
                        # if False and 'agentview' in obs_key:
                        #     im = img[-500:, 480:980]
                        # else:
                        #     im = img
                        if 'depth' in obs_key:
                            img = np.clip(img, 0, 4000)/4000
                            assert np.max(img) <= 1, print(np.max(img))
                        h, w = img.shape[:2]
                      #  import pdb; pdb.set_trace()
                        if h != w:
                            s = min(h, w)
                            y0 = (h - s) // 2
                            x0 = (w - s) // 2
                            img = img[y0:y0+s, x0:x0+s]
                        img = cv2.resize(img, (224, 224))
                        if convert_to_rgb and is_color_image:
                            img = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_BGR2RGB)
                        resized_obs_data.append(img.astype(np.float16))
                        
                    d[k][obs_key] = np.array(resized_obs_data)
                else:
                    d[k][obs_key] = data[k][obs_key][:]

        else:
            d[k] = data[k][:]
    n_frames = len(d['actions'])
    d['obs']['head_joints'] = _extract_head_joints(data, n_frames)
    d['obs']['privileged_info'] = np.zeros((n_frames, 2))
    d['obs']['privileged_info'][:, 1] = 1
    print(d['obs']['privileged_info'])
    return d

def preprocess_demo(data_path, demo, convert_to_rgb=False):
    """Worker function: load and preprocess a single demo file.

    Returns (demo, None) for demos missing manipulation observations
    (e.g. nav-only demos that have only tiago_head_image). The consumer
    filters Nones out before writing the grouped dataset.
    """
    with h5py.File(os.path.join(data_path, demo), 'r') as f:
        if ('head_joints' not in f['obs'] and 'head_joints' not in f.attrs
                and 'h5_head_joints' not in f.attrs):
            print(f"[skip] {demo}: no head_joints (likely a nav demo); excluded from IL dataset")
            return demo, None
        d = preprocess(f, convert_to_rgb=convert_to_rgb)
    return demo, d

def get_demo_id(filename):
    return int(filename.split('.')[0].split('_')[1])

if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_path", type=str, help="path to data directory")
    parser.add_argument("--render", action="store_true", help="pass flag to render environment while data generation")
    parser.add_argument("--save_path", type=str, help="path to save directory")
    parser.add_argument("--group_size", type=int, default=100, help="no. of trajectories in each file")
    parser.add_argument("--viz", action="store_true", help="save a 5-frame collage per demo (default dest: {save_path}/visualizations/)")
    parser.add_argument("--vis_dir", type=str, default=None, help="explicit directory for collages; implies --viz")
    parser.add_argument("--viz_n", type=int, default=5, help="number of random frames per demo collage")
    parser.add_argument("--convert_to_rgb", action="store_true", help="convert color images from BGR to RGB during preprocessing")
    args = parser.parse_args()

    if args.vis_dir is not None:
        args.viz = True

    os.makedirs(args.save_path, exist_ok=True)
    if args.viz:
        viz_dir = args.vis_dir if args.vis_dir is not None else os.path.join(args.save_path, 'visualizations')
        os.makedirs(viz_dir, exist_ok=True)

    # Wandb: rejoin pipeline run (output_root is parent of save_path)
    from processing_utils import wandb_logging
    wandb_logging.resume_run(os.path.dirname(os.path.abspath(args.save_path)))
    _wandb_collages = []  # populated inside the demo loop when args.viz is on

    demos = sorted(os.listdir(args.data_path), key=get_demo_id)
    #demos = [d for d in demos if "slice" in d]  # filter only slice task
    # stats = stats_for_actions_and_low_dim_obs(args, demos) # generate data statistics

    # save data statistics to file
    # dataset_stats_path = os.path.join(args.save_path, 'dataset_stats.pkl')
    # with open(dataset_stats_path, 'wb') as f:
    #     pickle.dump(stats, f)
    
    num_workers = min(os.cpu_count(), 16)
    print(f"Using {num_workers} workers for parallel preprocessing")

    # loop through each individual group
    n_outputs = int(np.ceil(len(demos)/args.group_size))
    for i in range(n_outputs):
        demo_low = i*args.group_size
        demo_high = min((i+1)*args.group_size, len(demos)) - 1
        group_demos = demos[demo_low: demo_high + 1]

        data_path = os.path.join(args.save_path, f'data_{get_demo_id(demos[demo_low])}_to_{get_demo_id(demos[demo_high])}.h5')
        print('Writing to', data_path)

        # preprocess all demos in this group in parallel
        results = {}
        with ProcessPoolExecutor(max_workers=num_workers) as executor:
            futures = {
                executor.submit(preprocess_demo, args.data_path, demo, args.convert_to_rgb): demo
                for demo in group_demos
            }
            for future in as_completed(futures):
                demo_name, d = future.result()
                results[demo_name] = d
                print(f"Preprocessed {demo_name}")

        # write results sequentially to h5 (skip demos returned as None,
        # e.g. nav-only demos missing manipulation observations)
        with h5py.File(data_path, 'w') as data:
            grp = data.create_group('data')

            total_num_samples = 0
            total_num_demos = 0
            for demo in group_demos:
                d = results[demo]
                if d is None:
                    continue
                ep_grp = grp.create_group(f"{demo.split('.h5')[0]}")
                print(f"Writing {demo}")
                total_num_demos += 1

                for k in d.keys():
                    if k == 'obs':
                        obs_grp = ep_grp.create_group('obs')

                        for obs_k in d[k].keys():
                            if 'depth' in obs_k:
                                im = d[k][obs_k]
                                if len(im.shape[1:]) == 2:
                                    im = im[..., None]
                                obs_grp.create_dataset(obs_k, data=im)
                            else:
                                obs_grp.create_dataset(obs_k, data=d[k][obs_k])
                    elif k == 'actions' and SINGLE_HAND:
                        actions = d[k][:, 3:]
                        ep_grp.create_dataset(k, data=actions)
                    else:
                        ep_grp.create_dataset(k, data=d[k])

                ep_grp.attrs["num_samples"] = len(d['actions'])
                total_num_samples += len(d['actions'])

                if args.viz:
                    image_keys = [k for k in d['obs'].keys() if 'image' in k and 'depth' not in k]
                    if image_keys:
                        T = len(d['actions'])
                        n = min(args.viz_n, T)
                        idxs = sorted(np.random.choice(T, n, replace=False).tolist())
                        rows = []
                        for ik in image_keys:
                            frames = d['obs'][ik][idxs].astype(np.uint8)
                            if frames.ndim == 4 and frames.shape[-1] == 3:
                                frames = frames[..., ::-1]  # images stored as RGB, flip to BGR for cv2.imwrite
                            rows.append(np.concatenate(list(frames), axis=1))
                        collage = np.concatenate(rows, axis=0)
                        out_path = os.path.join(viz_dir, f"{demo.split('.h5')[0]}_idx_{'_'.join(map(str, idxs))}.png")
                        cv2.imwrite(out_path, collage)
                        _wandb_collages.append((demo.split('.h5')[0], out_path))

                if args.render:
                    for j, (img, depth) in enumerate(zip(d['obs']['tiago_head_image'], d['obs']['tiago_head_depth'])):
                        print(depth.shape)
                        im = np.concatenate((img/255, depth[..., None].repeat(3, axis=2)), axis=1)
                        cv2.imshow('img', im)
                        cv2.waitKey(1)

            del results  # free memory for next group

            grp.attrs["num_demos"] = total_num_demos
            grp.attrs["total"] = total_num_samples
            grp.attrs['env_args'] = json.dumps(dict(env_name='tiago_moma', env_kwargs={}, type=1), indent=4)

    # Wandb: upload each per-demo collage produced during the loop.
    if wandb_logging.get_run() is not None and _wandb_collages:
        for demo, png_path in _wandb_collages:
            if os.path.exists(png_path):
                wandb_logging.log_image(f"step_dataset_preview/{demo}", png_path)