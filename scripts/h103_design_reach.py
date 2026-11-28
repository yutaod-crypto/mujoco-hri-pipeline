"""Design the plate reach from shoulder/elbow transport and overlapping alignment.

Experimental proposal only. Collision/physics admission and visual review remain
mandatory; later transfer and retreat joins are not repaired by this command.
"""
import argparse
from pathlib import Path
from h103_design_wrist_lead import build


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    build(args.source, args.output, timing='transport_then_align')
