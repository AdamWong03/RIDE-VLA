"""Checks on the live LIBERO scene, shared by fixed-pair rendering and evaluation."""
from __future__ import annotations

import hashlib
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from aefd.data.cameras import quat_to_matrix
from aefd.data.render import LiberoSceneRenderer


class InvalidPairError(ValueError):
    """A sampled plan failed a replay check. The builder can try the next deterministic draw."""


def build_paired_renderer(env) -> LiberoSceneRenderer:
    """Protect task objects, their fixtures and any background sharing their materials."""
    domain = env.env
    names = [obj.name for obj in (*domain.objects, *domain.fixtures)]
    renderer = LiberoSceneRenderer(env, camera_keys=("agentview",),
                                   protected_objects=[*names, "robot0", "gripper0", "mount0"])
    # A material can occur on several geoms. Skipping just the protected geom
    # in the background search still lets edits to a shared material recolour it.
    protected = {int(renderer.model.geom_matid[i]) for i in renderer.protected_geom_ids}
    renderer.background_mat_ids = sorted(set(renderer.background_mat_ids) - protected)
    return renderer


def camera_pose(renderer) -> dict:
    """World-space optical frame after sim.forward(), as read back from MuJoCo."""
    index = renderer.camera_ids["agentview"]
    data = renderer.env.sim.data
    return {"position": np.asarray(data.cam_xpos[index]).tolist(),
            "rotation": np.asarray(data.cam_xmat[index]).reshape(3, 3).tolist()}


def same_camera(a, b, *, atol=1e-8) -> bool:
    return all(np.allclose(a[k], b[k], atol=atol, rtol=0) for k in ("position", "rotation"))


def reset_demo_scene(env, xml: str) -> None:
    """Load the recorded MJCF, resolving its machine-specific filenames locally.

    A fresh BDDL scene can have different collision geometry and goal sites.
    Use it only as a catalogue of local assets. Never open a path supplied by
    the recording or silently substitute a different mesh or texture.
    """
    local = ET.fromstring(env.env.model.get_xml())
    assets = {(e.tag, e.get("name")): e.attrib["file"] for e in local.findall("./asset/*[@file]")}
    root = ET.fromstring(xml)
    for node in root.iter():
        if "file" not in node.attrib:
            continue
        key = node.tag, node.get("name")
        path = assets.get(key)
        if node.tag not in ("mesh", "texture") or not path or Path(path).name != Path(node.attrib["file"]).name:
            raise ValueError(f"cannot resolve recorded {node.tag} {node.get('name')!r} in the task assets")
        node.set("file", path)
    env.reset_from_xml_string(ET.tostring(root, encoding="unicode"))
    # LIBERO's SiteObject predicates read the live pose but cache the box
    # extents from BDDL. Those differ for e.g. the stove-front target.
    model = env.sim.model
    for node in root.findall("./worldbody//site"):
        name = node.get("name")
        region = env.env.object_sites_dict.get(name)
        if region is not None:
            region.size = model.site_size[model.site_name2id(name)].copy()


def static_scene_sha256(xml: str, fixtures: dict) -> str:
    """Offline renders can share a model only when all but the restored poses match."""
    root = ET.fromstring(xml)
    for body in root.findall("./worldbody/body"):
        if body.get("name") in fixtures:
            for key in ("pos", "quat"):
                body.attrib.pop(key, None)
    return hashlib.sha256(ET.tostring(root)).hexdigest()


def verify_camera_xml(renderer, xml: str) -> None:
    root = ET.fromstring(xml)
    camera = root.find('.//camera[@name="agentview"]')
    if camera is None:
        raise ValueError("missing agentview camera in demonstration XML")
    pos = np.fromstring(camera.get("pos", ""), sep=" ")
    quat = np.fromstring(camera.get("quat", ""), sep=" ")
    if pos.shape != (3,) or quat.shape != (4,) or not np.linalg.norm(quat) > 0:
        raise ValueError("invalid agentview pose in demonstration XML")
    expected = {"position": pos, "rotation": quat_to_matrix(quat)}
    if not same_camera(expected, camera_pose(renderer)):
        raise ValueError("live agentview pose differs from demonstration XML")


@dataclass(frozen=True)
class WorkspaceRegion:
    """A BDDL target zone on the table or floor, with no visible object of its own."""

    site_id: int


def target_geometries(renderer) -> dict[str, list[int] | WorkspaceRegion]:
    """Use the owning object for a drawer region and the exact site for a table zone."""
    domain = renderer.env.env
    names = sorted((*domain.objects_dict, *domain.fixtures_dict), key=len, reverse=True)
    targets = {}
    for target in domain.obj_of_interest:
        region = domain.parsed_problem["regions"].get(target)
        if region and region["target"] == domain.workspace_name:
            targets[target] = WorkspaceRegion(renderer.model.site_name2id(target))
            continue
        owner = next((name for name in names if target == name or target.startswith(name + "_")), None)
        if owner is None:
            raise ValueError(f"unresolved target {target}")
        geoms = sorted(renderer.geoms_of([owner]))
        if not geoms:
            raise ValueError(f"no geometry for target {target}")
        targets[owner] = geoms
    return targets


def visible_pixels(renderer, targets: dict, image: np.ndarray) -> dict[str, int]:
    height, width = image.shape[:2]

    def segment():
        return renderer.env.sim.render(width=width, height=height, camera_name="agentview", segmentation=True)

    labels = segment()
    geom = labels[..., 0] == int(renderer.mujoco.mjtObj.mjOBJ_GEOM)
    ids = labels[..., 1][geom]
    counts = {}
    for name, target in targets.items():
        if isinstance(target, WorkspaceRegion):
            # The goal is a transparent site in LIBERO. Expose only this site
            # in a separate segmentation pass, never in the observation image.
            alpha = renderer.model.site_rgba[target.site_id, 3]
            try:
                renderer.model.site_rgba[target.site_id, 3] = 1
                zone = segment()
                site = zone[..., 0] == int(renderer.mujoco.mjtObj.mjOBJ_SITE)
                counts[name] = int((site & (zone[..., 1] == target.site_id)).sum())
            finally:
                renderer.model.site_rgba[target.site_id, 3] = alpha
        else:
            counts[name] = int(np.isin(ids, target).sum())
    return counts


def verify_plan(renderer, state, changes, targets) -> tuple[dict, np.ndarray]:
    """Isolate the contribution of each scene factor on the same recorded first frame."""
    def view():
        return renderer.render(state)["agentview_image"].copy()

    previous = view()
    nominal = camera_pose(renderer)
    clean = visible_pixels(renderer, targets, previous)
    effects = {}
    for count, change in enumerate(changes, 1):
        try:
            renderer.apply_scene(changes[:count])
            current = view()
            delta = float(np.abs(current.astype(np.int16) - previous).mean())
            if delta == 0:
                raise InvalidPairError(f"{change.category} did not change the external image")
            effects[change.category] = delta
            if count == len(changes):
                perturbed = camera_pose(renderer)
                moved = visible_pixels(renderer, targets, current)
        finally:
            renderer.restore()
        previous = current
    if same_camera(nominal, perturbed):
        raise InvalidPairError("agentview extrinsics did not change")
    hidden = [name for name, pixels in clean.items() if pixels and not moved[name]]
    if hidden:
        raise InvalidPairError(f"target disappeared from initial agentview: {hidden}")
    return {"camera_poses": {"clean": nominal, "perturbed": perturbed},
            "target_pixels": {"clean": clean, "perturbed": moved},
            "factor_mae": effects}, current
