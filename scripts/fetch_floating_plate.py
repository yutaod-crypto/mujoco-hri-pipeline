"""Download the complete floating one-plate recording and optional mounted cameras."""
import argparse
from pathlib import Path
from fetch_examples import ROOT, fetch

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cameras', action='store_true')
    parser.add_argument('--local-archives', type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    fetch('floating_plate_v1', args.cameras, args.local_archives,
          manifest_path=ROOT / 'examples/floating_plate_v1/download.json')
