"""Fetch only pinned public MJCF assets and required meshes; keep licenses."""
import concurrent.futures, hashlib, json, urllib.request
from pathlib import Path
import xml.etree.ElementTree as ET
ROOT=Path(__file__).resolve().parents[1]
SOURCES={"g1": ("google-deepmind/mujoco_menagerie", "main"), "sharpa": ("sharpa-robotics/sharpa-urdf-usd-xml", "d2db0b8ba4aeb737e6274d4c4386e210eedfa1da")}
def get(url):
    return urllib.request.urlopen(url, timeout=90).read()
def main():
    manifest_path=ROOT/"assets/vendor/manifest.json"
    prior=json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    manifest={}
    for name,(repo,rev) in SOURCES.items():
        rev=prior.get(name,{}).get("revision", rev)
        if rev=="main": rev=json.loads(get(f"https://api.github.com/repos/{repo}/commits/main"))["sha"]
        base=f"https://raw.githubusercontent.com/{repo}/{rev}/"
        folder=ROOT/"assets/vendor"/name
        paths=["unitree_g1/g1.xml", "unitree_g1/LICENSE", "unitree_g1/README.md"] if name=="g1" else ["README.md", "LICENSE.txt"]+[f"wave_01/{s}_sharpa_wave/{s}_sharpa_wave.xml" for s in ("left","right")]
        def download(path):
            out=folder/path;out.parent.mkdir(parents=True,exist_ok=True)
            if not out.exists():out.write_bytes(get(base+path))
            return path,hashlib.sha256(out.read_bytes()).hexdigest()
        hashes=dict(map(download, paths))
        meshpaths=[]
        for path in paths:
            if not path.endswith(".xml"):continue
            root=ET.parse(folder/path).getroot();compiler=root.find("compiler")
            meshdir=compiler.get("meshdir", "") if compiler is not None else ""
            for mesh in root.findall("asset/mesh"):
                meshpaths.append(str(Path(path).parent/meshdir/mesh.get("file")))
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            hashes.update(pool.map(download, sorted(set(meshpaths))))
        manifest[name]={"repository":f"https://github.com/{repo}","revision":rev,"files_sha256":hashes}
        print(name,rev,len(hashes),"files",flush=True)
    manifest_path.write_text(json.dumps(manifest,indent=2)+"\n")
if __name__=="__main__":main()
