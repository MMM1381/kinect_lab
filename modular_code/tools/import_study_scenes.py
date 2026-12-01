"""Register saved study bursts for offline editing in the main web UI."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kinect_pipeline.acquisition import Progress
from kinect_pipeline.lab import DEFAULT_ROOT, Lab
from kinect_pipeline.study_import import import_study


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('study', type=Path, help='Complete study folder inside the data root')
    parser.add_argument('--data-root', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--calibration', default='grid_lower__01')
    args = parser.parse_args()
    result = import_study(Lab(args.data_root), args.study, args.calibration,
                          Progress(log=lambda message: print(message, flush=True)))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
