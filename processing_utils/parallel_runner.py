"""Thin wrapper around multiprocessing.Pool for parallel map jobs."""

import os
from multiprocessing import Pool
from tqdm import tqdm


def pool_map(fn, args_list, n_workers=None, desc=None):
    """Apply *fn* to every item in *args_list* using a process pool.

    Parameters
    ----------
    fn : callable
        Worker function (must be picklable – top-level def).
    args_list : list
        Each element is passed as the single argument to *fn*.
    n_workers : int or None
        Number of worker processes.  ``None`` → ``cpu_count // 2``.
    desc : str or None
        Optional tqdm progress bar description.

    Returns
    -------
    list
        Ordered results, one per input item.
    """
    if n_workers is None:
        n_workers = max(1, os.cpu_count() // 2)

    with Pool(processes=n_workers) as pool:
        return list(tqdm(pool.imap(fn, args_list), total=len(args_list), desc=desc))
