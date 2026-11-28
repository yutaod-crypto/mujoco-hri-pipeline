"""Compatibility entrypoint for the unified v0/v1 review gallery.
Rendering uses each track's own recorder/viewer; old previews are retained.
"""
import runpy
from pathlib import Path
runpy.run_path(str(Path(__file__).with_name('review_v1.py')),run_name='__main__')
