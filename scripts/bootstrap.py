"""Verify bundled assets and materialize portable scene templates in this clone."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def bootstrap():
    manifest = json.loads((ROOT / 'configs/bundled_assets.json').read_text())
    for name, expected in manifest['files_sha256'].items():
        path = ROOT / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError('Missing or modified upstream asset: ' + name)
    for source in (ROOT / 'configs/templates').rglob('*'):
        if not source.is_file():
            continue
        target = ROOT / 'assets/generated/templates' / source.relative_to(ROOT / 'configs/templates')
        target.parent.mkdir(parents=True, exist_ok=True)
        content = source.read_text().replace('${HRI_ROOT}', str(ROOT))
        target.write_text(content)
    aliases = {
        'assets/generated/workcell_v1.xml': 'workcell_validation/scene.xml',
        'evaluations/h103_scene/scene.xml': 'dining_base/scene.xml',
    }
    for destination, source in aliases.items():
        path = ROOT / destination
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            path.write_bytes((ROOT / 'assets/generated/templates' / source).read_bytes())
    for name in ('demonstrations', 'evaluations', 'plans', 'collections'):
        (ROOT / name).mkdir(exist_ok=True)
    print(f'Verified {len(manifest["files_sha256"])} asset files; scene templates ready.')


if __name__ == '__main__':
    bootstrap()
