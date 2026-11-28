"""Download selected immutable example data, verify SHA-256, and extract safely."""
import argparse
import hashlib
import json
import shutil
import tarfile
import tempfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def fetch(name, cameras=False, local_archives=None, *, manifest_path=None):
    manifest = json.loads((manifest_path or ROOT / 'examples/manifest.json').read_text())
    example = manifest['examples'][name]
    for kind in ('core', 'cameras') if cameras else ('core',):
        part = example['parts'].get(kind)
        if part is None:
            print(f'{name}: no {kind} export exists.')
            continue
        if all((ROOT / p).is_file() and sha(ROOT / p) == h for p, h in part['files_sha256'].items()):
            print(f'{name}/{kind}: already verified.')
            continue
        with tempfile.TemporaryDirectory(prefix='hri-download-') as tmp:
            archive = Path(tmp) / part['filename']
            if local_archives:
                shutil.copyfile(local_archives / part['filename'], archive)
            else:
                with urllib.request.urlopen(part['url'], timeout=120) as response, archive.open('wb') as output:
                    shutil.copyfileobj(response, output)
            if archive.stat().st_size != part['bytes'] or sha(archive) != part['sha256']:
                raise ValueError('Archive checksum mismatch: ' + part['filename'])
            with tarfile.open(archive) as tar:
                members = tar.getmembers()
                names = [m.name for m in members]
                if len(names) != len(set(names)) or set(names) != set(part['files_sha256']):
                    raise ValueError('Archive file list differs from manifest')
                staged = Path(tmp) / 'verified'
                for member in members:
                    path = Path(member.name)
                    target = (ROOT / path).resolve()
                    if not member.isfile() or path.is_absolute() or '..' in path.parts or not target.is_relative_to(ROOT):
                        raise ValueError('Unsafe archive entry: ' + member.name)
                    destination = staged / path
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    with tar.extractfile(member) as source, destination.open('wb') as output:
                        shutil.copyfileobj(source, output)
                    if sha(destination) != part['files_sha256'][member.name]:
                        raise ValueError('File checksum mismatch: ' + member.name)
                    if target.exists() and sha(target) != part['files_sha256'][member.name]:
                        raise ValueError('Refusing to overwrite changed local evidence: ' + member.name)
                for member in members:
                    target = ROOT / member.name
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(staged / member.name, target)
            print(f'{name}/{kind}: downloaded and verified {len(members)} files.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('example', choices=json.loads((ROOT / 'examples/manifest.json').read_text())['examples'])
    parser.add_argument('--cameras', action='store_true')
    parser.add_argument('--local-archives', type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    fetch(args.example, args.cameras, args.local_archives)
