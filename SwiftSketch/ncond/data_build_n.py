"""Build the data cache of ncond/train_n.py and exit (no training).

Takes the arguments of ncond/train_n.py; the cache (<cache_path_dir or save_dir>/<data_name>.pt)
is the one train_n.py builds itself, so a train_n.py run with the same arguments loads it.
Lets a caller check the data between building it and the training.

Usage (from SwiftSketch/): CUDA_VISIBLE_DEVICES=<uuid> python -m ncond.data_build_n <the arguments of train_n>
"""

import sys

from ncond import train_n as base
from ncond.data_n import create_data_set, describe
from utils import dist_util


def main():
    args = base.parse()
    dist_util.setup_dist(args.device)
    dataset = create_data_set(args.list, args.data_root, args.keys, args.image_features_type, args.canvas_width,
                              args.canvas_height, dist_util.dev(), args.scaling_factor, args.sort_by,
                              args.cache_path_dir or args.save_dir, args.data_name)
    print(f"samples per n {describe(dataset)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
