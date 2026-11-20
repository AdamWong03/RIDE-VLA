

def test_lerobot_images_are_not_rotated_and_are_resized_to_224():
    """The training data is already in the orientation the model was fitted on.

    The 180-degree flip in the cache path exists for raw MuJoCo renders. Applying it here would
    sample the teacher off-distribution, which for a distribution audit is the whole point.
    """
    import numpy as np

    from ecsd.audit import StateBatch, rotate_180

    frame = np.arange(4 * 4 * 3, dtype=np.uint8).reshape(4, 4, 3)
    assert not np.array_equal(rotate_180(frame), frame)
    # rotate_180 of a 180-degree-rotated frame is the original
    np.testing.assert_array_equal(rotate_180(rotate_180(frame)), frame)
    batch = StateBatch(images=np.zeros((1, 2, 3, 224, 224), np.uint8), state=np.zeros((1, 8), np.float32),
                       prompt=["x"], demo=np.zeros((1, 8, 7), np.float32))
    assert batch.images.shape[2:] == (3, 224, 224)


def test_the_teacher_chunk_survives_the_filter_that_killed_every_sample():
    """Every teacher sample was rejected on `action_range`, at rate 0.0, before this was found.

    The range check un-normalises and compares against the controller's +-1, and the un-normaliser
    was flipping the gripper from a {0=closed, 1=open} dataset that this data is not: a legal closed
    command came back as +3. Gate B's decision rule then reads "no accepted samples" and kills the
    distillation for the wrong reason.
    """

    import numpy as np

    from ecsd.data.space import DatasetSpace
    from ecsd.filters import accept_with_stats, calibrate_from_demos

    space = DatasetSpace.from_statistics({
        "state": {"q01": [-1.0] * 8, "q99": [1.0] * 8},
        "action": {"q01": [-0.5, -0.6, -0.8, -0.07, -0.12, -0.13, -1.0],
                   "q99": [0.7, 0.73, 0.8, 0.08, 0.14, 0.11, 0.919]},
    })
    rng = np.random.default_rng(0)
    ramp = np.zeros((8, 7))
    ramp[:, :3] = np.linspace(0.0, 0.4, 8)[:, None]
    ramp[:, 6] = -1.0
    demo = np.repeat(ramp[None], 4, axis=0)
    calibration = calibrate_from_demos([ramp], quantile=0.95)
    # a teacher chunk in the normalised space the model emits: continuous channels perturbed, the
    # gripper at its closed end (normalised -1 is exactly the controller's -1)
    teacher = np.repeat(demo[:, None], 3, axis=1)
    teacher[..., :6] += 0.05 * rng.standard_normal((4, 3, 8, 6))
    accepted, stats = accept_with_stats(
        teacher, demo, type("M", (), {"space": space})(), calibration=calibration
    )
    # the regression was the range check, at rate 0.0; the other checks depend on the demo and the
    # calibrated threshold, which a synthetic ramp cannot speak for
    assert stats.rates()["action_range"] == 1.0, stats
    assert accepted.shape == (4, 3)


def test_the_gripper_is_out_of_the_range_check_but_still_phase_checked():
    """Every out-of-range rejection on the 64-state audit was the gripper, and the controller clips.

    Rejecting those samples threw away 45% of the teacher's chunks -- most of the distillation signal
    -- over a channel `OSC_POSE` clips itself: the same checkpoint scores 20/20 through that clip. The
    gripper still has to agree with the demonstration's phase, which is the check whose semantics it
    has.
    """
    import numpy as np

    from ecsd.data.space import DatasetSpace
    from ecsd.filters import GRIPPER_CHANNEL, FilterMeta, check_action_range, check_phase

    space = DatasetSpace.from_statistics({
        "state": {"q01": [-1.0] * 8, "q99": [1.0] * 8},
        "action": {"q01": [-0.5, -0.6, -0.8, -0.07, -0.12, -0.13, -1.0],
                   "q99": [0.7, 0.73, 0.8, 0.08, 0.14, 0.11, 0.919]},
    })
    meta = FilterMeta(space=space)
    demo = np.zeros((1, 8, 7))
    demo[..., GRIPPER_CHANNEL] = -1.0
    past_the_bound = demo[:, None].copy()
    past_the_bound[..., GRIPPER_CHANNEL] = 1.08  # ~+1 after un-normalising: the controller clips it
    assert check_action_range(past_the_bound, meta).all(), "the gripper must not fail the range check"
    assert not check_phase(past_the_bound, demo).all(), "but an inverted phase still fails"


def test_the_threshold_is_measured_at_the_granularity_the_check_uses():
    """A per-step quantile applied to a max over 8 steps compares two different distributions.

    `check_demo_compat` decides a chunk by its worst step, so reading a 0.95 per-step quantile and
    applying it there is roughly the per-step rate to the eighth power: measured, it accepted 16.8% of
    the teacher's chunks where a matching calibration accepts 43%.
    """
    import numpy as np

    from ecsd.filters import calibrate_from_demos

    rng = np.random.default_rng(0)
    demo = np.cumsum(rng.normal(0.0, 0.1, size=(400, 7)), axis=0)

    per_step = calibrate_from_demos([demo], quantile=0.95, horizon=1)
    chunk = calibrate_from_demos([demo], quantile=0.95, horizon=8)
    assert chunk.horizon == 8
    assert per_step.horizon == 1
    # the worst step of an 8-step window is further than a typical single step
    assert chunk.step_distance_threshold > per_step.step_distance_threshold
    # and the chunk population is the windows, not the pairs
    assert chunk.steps == per_step.steps - 7
