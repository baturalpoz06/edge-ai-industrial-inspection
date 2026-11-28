"""Run headless PatchCore inspection on one local image."""

import argparse
import json
from pathlib import Path

import numpy as np

from edge_runtime import DEFAULT_BACKEND
from edge_runtime.runtime import BACKENDS, CATEGORIES, open_runtime
from multicategory.state import atomic_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('category', choices=CATEGORIES)
    parser.add_argument('image', type=Path)
    parser.add_argument('--backend', choices=BACKENDS, default=DEFAULT_BACKEND)
    parser.add_argument('--quality-diagnostics', action='store_true')
    parser.add_argument('--arrays', type=Path, help='Write the 256x256 score map and binary mask to NPZ')
    args = parser.parse_args()
    try:
        with open_runtime(args.category, backend=args.backend, diagnostics=args.quality_diagnostics) as runtime:
            result = runtime.inspect_file(args.image)
            if args.arrays:
                atomic_file(args.arrays, lambda f: np.savez(
                    f, score_map=result.score_map, binary_mask=result.binary_mask,
                ))
            print(json.dumps({**result.as_dict(), 'initialization_ms': runtime.initialization_ms},
                             indent=2, allow_nan=False))
    except (OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f'Inspection failed: {error}\n')


if __name__ == '__main__':
    main()
