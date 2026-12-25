"""Check three fixed views of a moving box under light changes in SAPIEN 3.0.0b1.

This minimal render probe needs no RoboTwin assets. It does not measure robot
rollout speed or test any policy. Use a Vulkan-capable GPU.
"""

import json
import time

import numpy as np
import sapien as sp
from sapien import render


def main() -> None:
    render.set_global_config(max_num_materials=50000, max_num_textures=50000)
    render.set_camera_shader_dir("rt")
    render.set_ray_tracing_samples_per_pixel(32)
    render.set_ray_tracing_path_depth(8)
    render.set_ray_tracing_denoiser("oidn")
    scene = sp.Scene()
    scene.set_timestep(1 / 250)
    scene.add_ground(0)
    scene.set_ambient_light([0.5] * 3)
    lights = [
        scene.add_directional_light([0, 0.5, -1], [0.5] * 3, shadow=True),
        scene.add_point_light([1, 0, 1.8], [1] * 3, shadow=True),
        scene.add_point_light([-1, 0, 1.8], [1] * 3, shadow=True),
    ]
    initial_colors = [light.get_color().copy() for light in lights]
    changed_colors = [[0.03, 0.72, 0.95], [0.22, 0.04, 0.2], [0.01, 0.3, 0.02]]
    builder = scene.create_actor_builder()
    builder.add_box_collision(half_size=[0.05, 0.07, 0.13])
    builder.add_box_visual(half_size=[0.05, 0.07, 0.13], material=[0.75, 0.6, 0.2])
    builder.set_initial_pose(sp.Pose(p=[0.55, 0, 0.19]))
    box = builder.build(name="box")
    body = box.find_component_by_type(sp.physx.PhysxRigidDynamicComponent)
    cameras = []
    for i, y in enumerate([0, -0.08, 0.08]):
        camera = scene.add_camera(f"camera-{i}", 320, 240, 1.0, 0.01, 10)
        camera.entity.set_pose(sp.Pose(p=[0, y, 0.16]))
        cameras.append(camera)

    def state():
        return np.r_[box.pose.p, box.pose.q, body.linear_velocity, body.angular_velocity]

    def capture():
        scene.update_render()
        for camera in cameras:
            camera.take_picture()
        colors = np.stack([camera.get_picture("Color")[..., :3] for camera in cameras])
        return np.rint(np.clip(colors, 0, 1) * 255).astype(np.int16)

    def measure():
        scene.step()
        before = state()
        start = time.perf_counter()
        clean = capture()
        try:
            for light, color in zip(lights, changed_colors, strict=True):
                light.set_color(color)
            perturbed = capture()
            during = state()
        finally:
            for light, color in zip(lights, initial_colors, strict=True):
                light.set_color(color)
        restored = capture()
        elapsed = time.perf_counter() - start
        np.testing.assert_array_equal(before, during)
        np.testing.assert_array_equal(before, state())
        signal = np.abs(clean - perturbed).mean(axis=(1, 2, 3))
        control = np.abs(clean - restored).mean(axis=(1, 2, 3))
        if not np.all(signal > control):
            raise RuntimeError(f"Light signal {signal} does not exceed clean repeat noise {control}")
        return elapsed * 1000, signal, control

    measure()  # warm up
    durations, signals, controls = zip(*(measure() for _ in range(10)), strict=True)
    report = {
        "device": str(scene.render_system.device),
        "steps_after_warmup": len(durations),
        "median_ms_per_nine_images": float(np.median(durations)),
        "min_perturbation_mae_per_camera": np.min(signals, axis=0).tolist(),
        "max_restore_mae_per_camera": np.max(controls, axis=0).tolist(),
        "box_pose_and_velocity_equal": True,
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
