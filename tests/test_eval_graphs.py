from unittest.mock import Mock

import pytest
import torch

from aefd import flow
from aefd.eval import graphs
from aefd.eval.libero_plus import parse_args


def test_exact_shape_replay_is_reused(monkeypatch):
    fake = Mock(return_value=torch.ones((2, 10, 32)))
    factory = Mock(return_value=fake)
    eager = Mock(return_value=torch.ones((1, 10, 32)))
    monkeypatch.setattr(torch.cuda, "graph_pool_handle", lambda: object())
    monkeypatch.setattr(graphs, "Sampler", factory)
    monkeypatch.setattr(graphs, "sample_actions", eager)
    run = graphs.EvalGraphs(None, [2])
    for b in (1, 2, 2):
        assert run(None, torch.empty((b, 10, 32))).shape == (b, 10, 32)
    assert factory.call_count == 1
    assert fake.call_count == 2
    assert eager.call_count == 1


def test_ten_euler_updates_keep_the_original_recurrence(monkeypatch):
    times = []
    monkeypatch.setattr(flow, "embed_prefix", lambda *a, **k: (None, torch.ones(2, 10, dtype=torch.bool)))
    monkeypatch.setattr(flow, "prefix_cache", lambda *a: None)

    def denoise(model, valid, cache, x, t):
        times.append(t)
        return x * 0.5 + t[:, None, None]

    monkeypatch.setattr(flow, "denoise_step", denoise)
    x = torch.randn(2, 10, 32)
    actual = flow.sample_actions(None, None, x)
    t, dt = torch.tensor(1.0), torch.tensor(-0.1)
    for i in range(10):
        torch.testing.assert_close(times[i], t.expand(2), rtol=0, atol=0)
        x = x + dt * (x * 0.5 + t)
        t = t + dt
    torch.testing.assert_close(actual, x, rtol=0, atol=0)


@pytest.mark.parametrize("bad", [["--graph-batches", "0"], ["--graph-batches", "2", "--no-graphs"]])
def test_graph_arguments_fail_fast(bad):
    with pytest.raises(SystemExit):
        parse_args(["--ckpt", "policy", "--out", "out", *bad])
