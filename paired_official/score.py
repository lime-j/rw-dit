"""Serialize CPU ADM metric evaluation across concurrent guidance sweeps."""

import argparse
import fcntl
import json
from pathlib import Path
import runpy
import sys


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--reference', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--tensorboard', type=Path)
    args, _ = parser.parse_known_args()

    metadata = json.loads((args.output / 'metadata.json').read_text())
    index = sys.argv.index('--tensorboard') + 1
    sys.argv[index] = str(args.tensorboard / f"cfg-{metadata['cfg']:g}")

    script_path = Path(__file__).resolve().parents[1] / 'tools/score_official_latent.py'
    with (args.reference.parent / 'adm-score.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        runpy.run_path(str(script_path), run_name='__main__')


if __name__ == '__main__':
    main()
