from types import SimpleNamespace

import numpy as np
import pytest

from aefd.data.space import normalize, unnormalize


def test_reference_quantiles_and_unclipped_gripper_round_trip():
    lo, hi = -np.arange(1, 8, dtype=float), np.ones(7)
    lo[-1], hi[-1] = -1.0, 0.9996
    stats = SimpleNamespace(q01=lo, q99=hi)
    command = np.stack([lo, hi, hi + 4])
    labels = normalize(command, stats)
    np.testing.assert_array_equal(labels, ((command - lo) / (hi - lo + 1e-6) * 2 - 1).astype(np.float32))
    assert labels[-1, 6] > 2.2
    np.testing.assert_allclose(unnormalize(labels, stats), command, atol=1e-6)
    np.testing.assert_array_equal(unnormalize(np.full((1, 7), -1.0), stats), lo[None])


@pytest.mark.parametrize("bad", [np.nan, -1, 0])
def test_bad_quantiles_fail_before_sampling(bad):
    stats = SimpleNamespace(q01=np.zeros(7), q99=np.array([1.0] * 6 + [bad]))
    with pytest.raises(ValueError, match="quantiles"):
        normalize(np.zeros((3, 7)), stats)
