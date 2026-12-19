"""The fixed cache must fail closed on leakage, stale plans and bad scene readbacks."""
from __future__ import annotations

import copy
import hashlib
import json
import xml.etree.ElementTree as ET
from types import SimpleNamespace

import numpy as np
import pytest

from aefd.data import paired_cache as cache
from aefd.data import paired_scene as scene
from aefd.data.paired_protocol import FACTORS, LEGACY, PROTOCOL, check_instruction, check_splits
from aefd.data.pairset import WRIST_MASKED_CAMERAS, PairedDataset
from aefd.eval.paired_libero import load_dev_records, perturb_images
from tests.test_paired_cache import fake_renderer
from tests.test_pairset import FRAMES, SIZE, SPACE, SUITE, TASK, make_episode

BANK = {TASK: ["place the cream cheese into the bowl"]}
MODEL_XML = '<mujoco><asset><mesh name="arm" file="/recorded/arm.stl"/></asset><worldbody>' \
            '<geom name="extra_collision"/><site name="goal" size="0.03"/></worldbody></mujoco>'


def _record(root, split, index):
    episode = make_episode(cameras=WRIST_MASKED_CAMERAS, variants=(("joint", "mild", 20),))
    episode.seed = 17 + index
    plan = cache.sample_joint_plan(np.random.default_rng(episode.seed), fake_renderer(), TASK, episode.seed)
    episode.perturbed_variants[0]["perturbation"] = plan
    if split == "dev":
        episode.states = np.ones((FRAMES, 4))
    path = cache.write_episode(root / split / "libero_goal", episode, index, quality=0)
    poses = {name: {"position": [x, 0, 1], "rotation": np.eye(3).tolist()}
             for name, x in (("clean", 0), ("perturbed", 0.1))}
    row = {"task": TASK, "instruction": TASK, "paraphrase": BANK[TASK][0], "suite": SUITE, "demo": f"demo_{index}",
           "file": str(path.relative_to(root)), "frames": FRAMES, "episode_index": index, "perturbation": plan,
           "proprio_source": "replayed_state", "model_xml_sha256": hashlib.sha256(MODEL_XML.encode()).hexdigest(),
           "factor_mae": dict.fromkeys(FACTORS, 1.0), "camera_poses": poses,
           "target_pixels": {"clean": {"bowl": 6}, "perturbed": {"bowl": 7}}}
    if split == "dev":
        row["init_state"] = episode.states[0].tolist()
        row["model_xml"] = MODEL_XML
    return path, row


@pytest.fixture
def fixed(tmp_path):
    path, train = _record(tmp_path, "train", 0)
    _, dev = _record(tmp_path, "dev", 1)
    report = {"protocol": PROTOCOL, "suite": SUITE, "task": TASK, "train_files": [path.name],
              "train_episodes": 1, "dev_episodes": 1, "train_records": [train], "dev_records": [dev]}
    cache.write_json_atomic(cache._report_path(tmp_path, SUITE, TASK), report)
    cache.merge(tmp_path)
    return tmp_path, train, dev


def _dataset(root, bank=BANK):
    return PairedDataset(root, space=SPACE, image_size=SIZE, fixed_pairing=True, strict_training=True,
                         camera_names=WRIST_MASKED_CAMERAS, paraphrases=bank)


def test_fixed_training_checks_bank_and_split_without_loading_dev(fixed):
    root, train, dev = fixed
    assert load_dev_records(root / "dev.json") == [dev]
    data = _dataset(root / "train")
    assert len(data) == train["frames"]
    assert data.manifest_identity == {
        "data_protocol": PROTOCOL,
        "train_manifest_sha256": hashlib.sha256((root / "train.json").read_bytes()).hexdigest(),
        "dev_manifest_sha256": hashlib.sha256((root / "dev.json").read_bytes()).hexdigest(),
    }
    assert data[0]["prompt_perturbed"] == train["paraphrase"]
    assert data[len(data) - 1]["valid_steps"] == 1
    with pytest.raises(ValueError, match="train/"):
        _dataset(root / "dev")
    with pytest.raises(ValueError, match="paraphrase"):
        _dataset(root / "train", {})
    with pytest.raises(ValueError, match="differs from manifest"):
        _dataset(root / "train", {TASK: ["a different rewrite"]})
    payload = json.loads((root / "train.json").read_text())
    payload["records"][0]["perturbation"]["seed"] += 100
    cache.write_json_atomic(root / "train.json", payload)
    with pytest.raises(ValueError, match="differs from manifest"):
        _dataset(root / "train")
    (root / train["file"]).unlink()
    with pytest.raises(ValueError, match="incomplete"):
        cache.merge(root)


def test_legacy_dev_uses_per_task_training_lists_and_honours_holdout(fixed):
    root, train, dev = fixed
    legacy = {"protocol": LEGACY, "perturbation": "joint", "wrist_mask": True, "records": [dev]}
    (root / "train.json").unlink()
    for key in ("camera_poses", "factor_mae", "target_pixels", "model_xml", "model_xml_sha256"):
        del dev[key]
    cache.write_json_atomic(root / "dev.json", legacy)
    data = _dataset(root / "train")
    assert len(data) == FRAMES
    assert data.manifest_identity["data_protocol"] == LEGACY
    assert "train_manifest_sha256" not in data.manifest_identity
    dev["perturbation"]["seed"] = train["perturbation"]["seed"]
    cache.write_json_atomic(root / "dev.json", legacy)
    with pytest.raises(ValueError, match="leaked"):
        _dataset(root / "train")


@pytest.mark.parametrize(("key", "value", "reason"), [
    ("demo", "demo_0", "overlapping"), ("episode_index", 0, "overlapping"),
    ("file", "train/elsewhere.npz", "misplaced"), ("paraphrase", TASK, "paraphrase"),
    ("proprio_source", "post_action", "proprioception"),
    ("model_xml_sha256", None, "XML fingerprint"), ("model_xml", "<mujoco/>", "scene XML"),
    ("factor_mae", dict.fromkeys(FACTORS, 0), "ineffective"),
    ("target_pixels", {"clean": {"bowl": 1}, "perturbed": {"bowl": 0}}, "visibility"),
    ("camera_poses", {}, "camera poses"),
])
def test_split_rejects_invalid_audit_or_leakage(fixed, key, value, reason):
    _, train, dev = fixed
    with pytest.raises(ValueError, match=reason):
        check_splits([train], [dev | {key: value}])


def test_repeated_seeds_identity_camera_and_colour_changes_are_rejected(fixed):
    _, train, dev = fixed
    with pytest.raises(ValueError, match="repeated perturbation seed"):
        check_splits([train], [dev | {"perturbation": train["perturbation"]}])
    dev["camera_poses"]["perturbed"] = dev["camera_poses"]["clean"]
    with pytest.raises(ValueError, match="identical camera"):
        check_splits([train], [dev])
    with pytest.raises(ValueError, match="colour"):
        check_instruction("pick up the red bowl", "grab the blue bowl")


def test_sensor_coordinates_and_appearance_order_survive_sorted_manifest():
    frame = np.random.default_rng(9).integers(0, 256, (12, 12, 3), dtype=np.uint8)
    plan = {"seed": 42, "appearance": {"ops": {"gamma": 1.2, "contrast": 1.3},
                                      "order": ["gamma", "contrast"]},
            "sensor": {"ops": {"gaussian_noise": 0.05}}}
    expected = cache.apply_frame_ops({"agentview_image": frame}, plan, 7)["agentview_image"]
    loaded = json.loads(json.dumps(plan, sort_keys=True))
    pixels = frame[::-1, ::-1].transpose(2, 0, 1)[None]
    output = perturb_images(pixels, loaded, 7)
    np.testing.assert_array_equal(output[0], expected[::-1, ::-1].transpose(2, 0, 1))
    assert not np.array_equal(output, perturb_images(pixels, loaded, 8))


def test_protect_objects_fixtures_and_their_shared_materials(monkeypatch):
    domain = SimpleNamespace(objects=[SimpleNamespace(name="cup")], fixtures=[SimpleNamespace(name="drawer")])
    domain.objects_dict, domain.fixtures_dict = {"cup": 1}, {"drawer": 1}
    domain.obj_of_interest = ["cup", "drawer_top_region", "table_front"]
    domain.workspace_name = "table"
    domain.parsed_problem = {"regions": {"table_front": {"target": "table"}}}
    env = SimpleNamespace(env=domain)

    def renderer(env, camera_keys, protected_objects):
        assert camera_keys == ("agentview",)
        assert {"robot0", "cup", "drawer"} <= set(protected_objects)
        model = SimpleNamespace(geom_matid=[4, 5, 4, 6], site_name2id=lambda name: 2)
        return SimpleNamespace(env=env, model=model, protected_geom_ids=[0, 1],
                               background_mat_ids=[4, 6], geoms_of=lambda names: [int(names[0] == "drawer")])

    monkeypatch.setattr(scene, "LiberoSceneRenderer", renderer)
    reader = scene.build_paired_renderer(env)
    assert reader.background_mat_ids == [6]
    assert scene.target_geometries(reader) == {"cup": [0], "drawer": [1], "table_front": scene.WorkspaceRegion(2)}


def test_table_region_is_exposed_only_during_its_own_segmentation():
    ren = fake_renderer()
    ren.mujoco = SimpleNamespace(mjtObj=SimpleNamespace(mjOBJ_GEOM=5, mjOBJ_SITE=6))
    ren.model.site_rgba = np.zeros((3, 4))
    frame = np.empty((8, 8, 3), np.uint8)

    def segment(**kwargs):
        assert kwargs["segmentation"]
        return np.array([[[6, 2], [5, 2]]] if ren.model.site_rgba[2, 3] else [[[5, 2], [5, 2]]])

    ren.env.sim.render = segment
    targets = {"plate": [2], "front": scene.WorkspaceRegion(2)}
    assert scene.visible_pixels(ren, targets, frame) == {"plate": 2, "front": 1}
    assert ren.model.site_rgba[2, 3] == 0


def test_reset_demo_scene_uses_recorded_collision_and_goal_with_only_local_assets():
    local = '<mujoco><asset><mesh name="arm" file="/local/arm.stl"/></asset>' \
            '<worldbody><site name="goal" size="0.04"/></worldbody></mujoco>'
    compiled = []
    target = SimpleNamespace(size=np.array([0.04, 0.04, 0.007]))
    world = SimpleNamespace(model=SimpleNamespace(get_xml=lambda: local), object_sites_dict={"goal": target})
    model = SimpleNamespace(site_size=np.array([[0.03, 0.03, 0.007]]), site_name2id=lambda name: 0)
    env = SimpleNamespace(env=world, sim=SimpleNamespace(model=model), reset_from_xml_string=compiled.append)
    assert target.size[0] > 0.035
    scene.reset_demo_scene(env, MODEL_XML)
    root = ET.fromstring(compiled[0])
    assert root.find("./asset/mesh").get("file") == "/local/arm.stl"
    assert root.find("./worldbody/geom").get("name") == "extra_collision"
    assert root.find("./worldbody/site").get("size") == "0.03"
    np.testing.assert_array_equal(target.size, [0.03, 0.03, 0.007])
    assert target.size[0] < 0.035
    for invalid in ('<mujoco><include file="/other.xml"/></mujoco>',
                    MODEL_XML.replace("arm.stl", "wrong.stl"), MODEL_XML.replace('name="arm"', 'name="missing"')):
        with pytest.raises(ValueError, match="cannot resolve"):
            scene.reset_demo_scene(env, invalid)
    assert len(compiled) == 1


def test_xml_readback_and_first_frame_audit_restore_on_hidden_target():
    ren = fake_renderer()
    data = SimpleNamespace(cam_xpos=np.array([[0., 0., 1.]]), cam_xmat=np.eye(3)[None])
    ren.env.sim.data = data
    xml = ('<mujoco><worldbody><camera name="agentview" pos="0 0 1" quat="1 0 0 0"/>'
           '<body name="bowl" pos="1 1 1"/></worldbody></mujoco>')
    before = scene.static_scene_sha256(xml, {"bowl": {}})
    assert scene.static_scene_sha256(xml.replace("1 1 1", "1 2 3"), {"bowl": {}}) == before
    assert scene.static_scene_sha256(xml.replace("0 0 1", "0 1 1"), {"bowl": {}}) != before
    scene.verify_camera_xml(ren, xml)
    with pytest.raises(ValueError, match="differs"):
        scene.verify_camera_xml(ren, xml.replace("0 0 1", "0 1 1"))
    ren.mujoco = SimpleNamespace(mjtObj=SimpleNamespace(mjOBJ_GEOM=5))
    ren.apply_scene = lambda changes: data.cam_xpos.__setitem__((0, 0), len(changes))
    ren.restore = lambda: ren.apply_scene([])
    ren.render = lambda state: {"agentview_image": np.full((8, 8, 3), 60 + data.cam_xpos[0, 0], dtype=np.uint8)}
    labels = np.zeros((8, 8, 2), dtype=int)
    labels[:, :, 0] = 5
    ren.env.sim.render = lambda **_: labels
    plan = cache.sample_joint_plan(np.random.default_rng(9), ren, TASK, 9)
    changes = cache.scene_perturbations(plan)
    result, _ = scene.verify_plan(ren, None, changes, {"bowl": [0]})
    assert result["target_pixels"]["perturbed"] == {"bowl": 64}
    assert result["factor_mae"] == dict.fromkeys(cache.SCENE_FACTORS, 1)
    invisible = copy.copy(labels)
    invisible[:, :, 1] = 2
    ren.env.sim.render = lambda **_: invisible if data.cam_xpos[0, 0] else labels
    with pytest.raises(scene.InvalidPairError, match="disappeared"):
        scene.verify_plan(ren, None, changes, {"bowl": [0]})
    assert data.cam_xpos[0, 0] == 0
    ren.apply_scene = lambda changes: None
    with pytest.raises(scene.InvalidPairError, match="did not change"):
        scene.verify_plan(ren, None, changes, {})
