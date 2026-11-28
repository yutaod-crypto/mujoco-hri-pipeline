"""Compose official robot assets without editing the vendored sources."""
from pathlib import Path
import xml.etree.ElementTree as E
import numpy as np

ROOT = Path(__file__).resolve().parents[2]

def sub(parent, tag, **attrs):
    return E.SubElement(parent, tag, {k: str(v) for k, v in attrs.items()})

def numbers(x):
    return " ".join(f"{v:.9g}" for v in x)

def reset_config(seed=0, condition="normal"):
    rng = np.random.default_rng(seed)
    shift = rng.uniform(-.015, .015, 2)
    # Swapping identities creates distinct assignments, in addition to small jitter.
    sources = np.array([[.28, -.45, .865], [.28, -.30, .865]])
    sources[:, :2] += shift
    sources = sources[rng.permutation(2)]
    return dict(seed=seed, condition=condition, sources=sources.tolist(),
                slots=[[.38, -.34, .865], [.38, -.12, .865]],
                blocked_slot=int(rng.integers(2)),
                human_delay=float(rng.uniform(-.5, .5)),
                human_y=float(rng.uniform(-.025, .025)))

def build_scene(config, output):
    g1dir = ROOT / "assets/vendor/g1/unitree_g1"
    root = E.parse(g1dir / "g1.xml").getroot()
    root.set("model", "hri_g1_w01_anchored_assisted_v0")
    root.find("compiler").set("meshdir", "")
    root.find("option").set("timestep", ".001")
    root.find("option").set("cone", "elliptic")
    root.remove(root.find("keyframe"))
    for mesh in root.findall("asset/mesh"):
        mesh.set("file", str(g1dir / "assets" / mesh.get("file")))
    pelvis = root.find("worldbody/body")
    pelvis.remove(pelvis.find("freejoint"))  # Explicit fixed-base track.
    for body in pelvis.iter("body"):
        body.set("gravcomp", "1")  # Explicit gravity compensation for this prototype.
    contact = sub(root, "contact")
    for side in ("left", "right"):
        wrist = root.find(f".//body[@name='{side}_wrist_yaw_link']")
        for geom in list(wrist.findall("geom")):
            if geom.get("mesh") == f"{side}_rubber_hand":
                wrist.remove(geom)
        handdir = ROOT / f"assets/vendor/sharpa/wave_01/{side}_sharpa_wave"
        hand = E.parse(handdir / f"{side}_sharpa_wave.xml").getroot()
        # Prefix defaults and mesh IDs: upstream left/right share several names.
        for el in hand.iter():
            if el.tag == "default" and el.get("class"):
                el.set("class", side + "_" + el.get("class"))
            elif el.get("class"):
                el.set("class", side + "_" + el.get("class"))
            if el.tag == "mesh":
                el.set("name", side + "_asset_" + el.get("name"))
                el.set("file", str(handdir / "meshes" / el.get("file")))
            elif el.get("mesh"):
                el.set("mesh", side + "_asset_" + el.get("mesh"))
        root.find("asset").extend(list(hand.find("asset")))
        root.find("default").extend(list(hand.find("default")))
        palm = hand.find("worldbody/body")
        palm.set("pos", ".045 0 0")
        palm.set("quat", ".707106781 0 .707106781 0")
        # Clear the inherited G1 mesh class. Hand definitions provide their own attrs.
        palm.set("childclass", "hand_root")
        for body in palm.iter("body"):
            body.set("gravcomp", "1")
        sub(palm, "site", name=f"{side}_grasp", pos=".065 0 .160", size=".006", rgba="1 .7 .1 1")
        wrist.append(palm)
        root.find("actuator").extend(list(hand.find("actuator")))
        contact.extend(list(hand.find("contact")))
        sub(contact, "exclude", body1=f"{side}_wrist_yaw_link", body2=f"{side}_hand_C_MC")
    sub(root.find("default"), "default", **{"class": "hand_root"})
    world = root.find("worldbody")
    asset = root.find("asset")
    sub(asset, "texture", name="sky", type="skybox", builtin="gradient", rgb1=".5 .6 .7", rgb2=".12 .16 .22", width="512", height="512")
    sub(asset, "texture", name="tiles", type="2d", builtin="checker", rgb1=".30 .34 .36", rgb2=".38 .42 .44", width="512", height="512")
    sub(asset, "material", name="floor_mat", texture="tiles", texrepeat="5 5", reflectance=".05")
    sub(world, "geom", name="floor", type="plane", size="3 3 .1", material="floor_mat")
    sub(world, "light", pos="0 -1 3", dir="0 0 -1", diffuse=".8 .8 .8", castshadow="true")
    sub(world, "light", pos="1 1 2", dir="-1 -1 -1", diffuse=".4 .4 .4")
    camera_pos=np.array([.85,-2.1,1.8]); direction=np.array([.48,-.12,.9])-camera_pos; direction/=np.linalg.norm(direction)
    right=np.cross(direction,[0,0,1]);right/=np.linalg.norm(right);up=np.cross(right,direction)
    sub(world, "camera", name="overview", pos=numbers(camera_pos), xyaxes=numbers(np.r_[right,up]), fovy="50")
    sub(world, "camera", name="top", pos=".3 -.15 2.5", xyaxes="1 0 0 0 1 0", fovy="55")
    torso = root.find(".//body[@name='torso_link']")
    sub(torso, "camera", name="robot_head", pos=".10 0 .37", xyaxes="0 -1 0 .45 0 .89", fovy="75")
    sub(world, "geom", name="table", type="box", pos=".48 -.20 .80", size=".30 .48 .035", rgba=".60 .43 .27 1")
    for x in (.23, .73):
        for y in (-.60, .20):
            sub(world, "geom", type="box", pos=f"{x} {y} .34", size=".025 .025 .34", rgba=".17 .19 .21 1")
    # Visual context is separate from the task geometry and never a scoring input.
    sub(world, "geom", type="box", pos="1.4 .2 1.1", size=".03 1.5 1.1", rgba=".79 .83 .80 1")
    for y in (-.7, .0, .7):
        sub(world, "geom", type="box", pos=f"1.12 {y} .42", size=".25 .34 .42", rgba=".18 .30 .32 1")
        sub(world, "geom", type="box", pos=f".86 {y} .78", size=".015 .12 .015", rgba=".65 .68 .70 1")
    eq = sub(root, "equality")
    for i, (source, target) in enumerate(zip(config["sources"], config["slots"])):
        color = (".95 .55 .12 1", ".18 .62 .75 1")[i]
        sub(world, "geom", name=f"slot_{i}", type="box", pos=numbers([target[0],target[1],.838]), size=".065 .075 .003", rgba=color, contype="0", conaffinity="0")
        body = sub(world, "body", name=f"package_{i}", pos=numbers(source))
        sub(body, "freejoint", name=f"package_{i}_free")
        sub(body, "geom", name=f"package_{i}_geom", type="box", size=".025 .025 .030", mass=".06", rgba=color, friction=".8 .005 .0001")
        sub(eq, "weld", name=f"assist_{i}", body1="right_hand_C_MC", body2=f"package_{i}", active="false", solref=".008 1")
    # Original, license-free procedural avatar; mocap capsules are kinematic.
    skin = ".65 .39 .24 1"
    for name, pos, size, rgba, kind in [
        ("torso", [.98,-.18,1.10], [.13,.11,.24], ".20 .40 .65 1", "box"),
        ("head", [.98,-.18,1.49], [.105], skin, "sphere"),
        ("left_leg", [.98,-.08,.43], [.065,.065,.42], ".16 .20 .25 1", "box"),
        ("right_leg", [.98,-.28,.43], [.065,.065,.42], ".16 .20 .25 1", "box"),
        ("upper_arm", [.8,-.35,1.10], [.045,.17], skin, "capsule"),
        ("forearm", [.6,-.35,.95], [.035,.18], skin, "capsule"),
        ("hand", [.45,-.35,.85], [.045,.035,.025], skin, "box"),
    ]:
        body = sub(world, "body", name="human_"+name, mocap="true", pos=numbers(pos))
        sub(body, "geom", name="human_"+name+"_geom", type=kind, size=numbers(size), rgba=rgba)
    visual = sub(root, "visual")
    sub(visual, "global", offwidth="960", offheight="720")
    sub(visual, "quality", shadowsize="2048")
    E.indent(root)
    output = Path(output); output.parent.mkdir(parents=True, exist_ok=True)
    E.ElementTree(root).write(output, encoding="unicode")
    return output
