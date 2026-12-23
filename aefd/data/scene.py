"""Replay a demonstration's XML and state on a worker-local LIBERO simulator."""

from __future__ import annotations

import hashlib
import os
import xml.etree.ElementTree as ET
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from aefd.data.cameras import quat_to_matrix
from aefd.data.index import Task
from aefd.data.render import background_materials, changed
from aefd.eval.libero_env import check_stack, patch_robosuite_render_context

CAMERAS = ("agentview", "robot0_eye_in_hand")
SIDE = 224


def fixture_poses(root: ET.Element) -> dict:
    """Fixed root transforms live in the model, not the flattened simulation state."""
    poses = {}
    for body in root.findall("./worldbody/body"):
        name = body.get("name", "")
        if not name.endswith("_main") or body.find("joint") is not None or body.find("freejoint") is not None:
            continue
        pos = np.fromstring(body.get("pos", "0 0 0"), sep=" ")
        quat = np.fromstring(body.get("quat", "1 0 0 0"), sep=" ")
        if (
            pos.shape != (3,)
            or quat.shape != (4,)
            or not np.isfinite(pos).all()
            or not np.isfinite(quat).all()
            or np.linalg.norm(quat) < 1e-12
        ):
            raise ValueError(f"invalid fixture pose for {name}")
        poses[name] = (pos, quat / np.linalg.norm(quat))
    return poses


def _static_hash(root, poses) -> bytes:
    for body in root.findall("./worldbody/body"):
        if body.get("name") in poses:
            body.attrib.pop("pos", None)
            body.attrib.pop("quat", None)
    return hashlib.sha256(ET.tostring(root)).digest()


class Scene:
    def __init__(self, env):
        self.env = env
        self._static = None
        xml = ET.fromstring(env.env.model.get_xml())
        self._assets = {(e.tag, e.get("name")): e.attrib["file"] for e in xml.findall("./asset/*[@file]")}

    def restore(self, xml: str) -> None:
        """Recompile only when a change goes beyond the fixed root transforms."""
        root = ET.fromstring(xml)
        poses = fixture_poses(root)
        digest = _static_hash(root, poses)
        if digest != self._static:
            # Use the original XML, with assets resolved against the local task model.
            root = ET.fromstring(xml)
            for node in root.iter():
                if "file" in node.attrib:
                    path = self._assets[node.tag, node.get("name")]
                    if Path(path).name != Path(node.attrib["file"]).name:
                        raise ValueError(f"mismatched asset {node.get('name')}")
                    node.set("file", path)
            self.env.reset_from_xml_string(ET.tostring(root, encoding="unicode"))
            self.sim = self.env.sim
            self.camera = self.sim.model.camera_name2id(CAMERAS[0])
            self.materials = background_materials(self.env)
            self._static = digest

        model = self.sim.model
        for name, (pos, quat) in poses.items():
            i = model.body_name2id(name)
            model.body_pos[i], model.body_quat[i] = pos, quat
        self.sim.forward()
        for name, (pos, quat) in poses.items():
            i = model.body_name2id(name)
            np.testing.assert_allclose(self.sim.data.body_xpos[i], pos, atol=1e-9, rtol=0)
            np.testing.assert_allclose(model.body_quat[i], quat, atol=1e-9, rtol=0)
        camera = root.find('.//camera[@name="agentview"]')
        if camera is None:
            raise ValueError("missing agentview camera")
        pos = np.fromstring(camera.attrib["pos"], sep=" ")
        quat = np.fromstring(camera.attrib["quat"], sep=" ")
        np.testing.assert_allclose(self.sim.data.cam_xpos[self.camera], pos, atol=1e-8, rtol=0)
        np.testing.assert_allclose(self.sim.data.cam_xmat[self.camera].reshape(3, 3), quat_to_matrix(quat), atol=1e-8)

    @property
    def camera_args(self):
        model = self.sim.model
        return model.cam_pos[self.camera], model.cam_quat[self.camera], self.env.env.workspace_offset[2]

    def _image(self, camera: str) -> np.ndarray:
        return self.sim.render(camera_name=camera, width=SIDE, height=SIDE)

    def clean(self, state: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self.sim.set_state_from_flattened(state)
        self.sim.forward()
        # LIBERO updates visual sites (for example the stove flame) outside MuJoCo.
        self.env.check_success()
        self.env._post_process()
        return self._image(CAMERAS[0]), self._image(CAMERAS[1])

    def variant(self, clean, change):
        if change is None:
            return clean
        with changed(self.sim, self.camera, self.materials, change):
            wrist = clean[1] if change.category == "camera" else self._image(CAMERAS[1])
            return self._image(CAMERAS[0]), wrist

    def check_replay(self, state, clean):
        """Compare the restored view and the reference LIBERO observation to the original render."""
        restored = [self._image(c) for c in CAMERAS]
        obs = self.env.regenerate_obs_from_state(state)
        for camera, frame, replay in zip(CAMERAS, clean, restored, strict=True):
            check_pixels(frame, replay, camera)
            check_pixels(frame, obs[camera + "_image"], camera)


def check_pixels(frame, replay, camera):
    # Repeated EGL reads with an unchanged model can differ by a single quantization level
    # at isolated edges. JPEG bytes and the decoded cache checks remain exact.
    delta = np.abs(frame.astype(np.int16) - replay)
    if delta.max() > 1 or np.count_nonzero(delta) > frame.size // 10_000:
        raise ValueError(f"{camera}: scene replay changed {np.count_nonzero(delta)} values, max {delta.max()}")


@contextmanager
def open_scene(task: Task):
    from libero.libero.envs import OffScreenRenderEnv

    check_stack()
    patch_robosuite_render_context()
    bddl = Path(os.environ["LIBERO_HOME"]) / "libero/libero/bddl_files" / f"{task.key}.bddl"
    env = OffScreenRenderEnv(
        bddl_file_name=str(bddl), camera_names=list(CAMERAS), camera_heights=SIDE, camera_widths=SIDE
    )
    try:
        yield Scene(env)
    finally:
        env.close()
