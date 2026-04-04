import numpy as np
from scipy.spatial.transform import Rotation as R
from examples.datasets.colmap import Parser  # your Parser
import numpy as np

def detect_pose_outliers(poses: np.ndarray, k: int = 10, perc: float = 90.0):
    """
    Detect outlier poses from an array of homogeneous transforms.

    Args:
        poses: (N, 4, 4) array of SE(3) transforms.
        k: number of nearest neighbors used for density estimation.
        perc: percentile threshold. Poses whose k-NN distance score
              is above this percentile are marked as outliers.

    Returns:
        outlier_mask: (N,) boolean array, True where pose is outlier.
        scores: (N,) float array, larger = more isolated pose.
        threshold: scalar distance score corresponding to `perc`.
    """
    assert poses.ndim == 3 and poses.shape[1:] == (4, 4)
    N = poses.shape[0]
    k = min(k, N - 1)  # guard for small N

    # --- 1) Extract translation & rotation ---
    t = poses[:, :3, 3]         # (N, 3)
    Rm = poses[:, :3, :3]       # (N, 3, 3)

    # Represent rotation as unit quaternions (4D)
    q = R.from_matrix(Rm).as_quat()  # (N, 4), (x, y, z, w)

    # Pose embedding: 3D translation + 4D quaternion = 7D vector
    X = np.concatenate([t, q], axis=1)  # (N, 7)

    # --- 2) Pairwise distances in this 7D space ---
    # (This is O(N^2); fine for moderate N. For very large N, switch to kNN libs.)
    diff = X[:, None, :] - X[None, :, :]  # (N, N, 7)
    dists = np.linalg.norm(diff, axis=-1) # (N, N)

    # Ignore self-distance (0)
    np.fill_diagonal(dists, np.inf)

    # --- 3) Density via k-nearest-neighbor distances ---
    # For each pose i, get distances to its k nearest neighbors
    idx_knn = np.argpartition(dists, kth=k, axis=1)[:, :k]   # (N, k)
    knn_dists = np.take_along_axis(dists, idx_knn, axis=1)  # (N, k)

    # A simple outlier score: mean distance to the k nearest neighbors
    scores = knn_dists.mean(axis=1)  # (N,)

    # --- 4) Threshold by percentile ---
    threshold = np.percentile(scores, perc)
    outlier_mask = scores > threshold

    return outlier_mask, scores, threshold


if __name__ == "__main__":
    # Build Parser exactly like in your pipeline, so poses match the dataloader.
    parser = Parser(
        data_dir="../vggt/nov_26_0.8_all",
        factor=1,
        normalize=False,
        test_every=8,
    )

    camtoworlds = np.array(parser.camtoworlds, dtype=np.float64)
    outliers, scores, thr = detect_pose_outliers(camtoworlds, k=10, perc=97)

    # indices of outlier poses
    outlier_ids = np.where(outliers)[0]

    np.save("outlier_pose_indices_0.8_all.npy", outlier_ids)