"""CPU-only tests for graph routing, replay and queue identity."""
import json
from types import SimpleNamespace

import pytest
import torch

from aefd.eval import cluster, graphs
from aefd.eval.libero_plus import parse_args, record_protocol, resolve_input_contract
from tests.test_eval_protocol import arguments


def test_graph_batches_survive_both_launch_levels(tmp_path):
    args = arguments(tmp_path)
    # Leave unspecified values unresolved until each phase knows its output directory.
    phase = parse_args(cluster.passthrough(args, gpus=2, shards=3))
    resolve_input_contract(phase)
    assert phase.graph_batches == list(range(1, 17))
    assert phase.fast_sim
    args.fast_sim = True
    args.graph_batches = [8, 4, 4]
    phase = parse_args(cluster.passthrough(args, gpus=2, shards=3))
    server = parse_args(cluster.passthrough(phase))
    assert phase.graph_batches == server.graph_batches == [4, 8]
    assert phase.fast_sim
    assert server.fast_sim
    for bad in (["--graph-batches", "0"], ["--graph-batches", "4", "--flow-steps", "5"],
                ["--graph-batches", "1", "--no-graphs"]):
        with pytest.raises(SystemExit):
            parse_args(["--ckpt", "test", "--out", "out", *bad])


def test_disable_switches_survive_phase_and_leaf_parsing(tmp_path):
    args = arguments(tmp_path)
    opts = [*cluster.passthrough(args), "--no-graphs", "--no-fast-sim"]
    server = parse_args(cluster.passthrough(parse_args(opts)))
    resolve_input_contract(server)
    assert server.graph_batches == []
    assert not server.fast_sim
    short = parse_args([*cluster.passthrough(args), "--flow-steps", "5"])
    resolve_input_contract(short)
    assert short.graph_batches == []
    assert short.fast_sim


def test_graph_protocol_accepts_old_eager_queues_only_in_eager_mode(tmp_path):
    args = arguments(tmp_path)
    original = cluster.passthrough(args)
    resolve_input_contract(args)
    record_protocol(args)
    path = tmp_path / "eval/protocol.json"
    old = json.loads(path.read_text())
    old.pop("graph_batches")
    old.pop("fast_sim")
    path.write_text(json.dumps(old))
    args = parse_args(original)
    resolve_input_contract(args)
    assert args.graph_batches == []
    assert not args.fast_sim
    record_protocol(args)
    args.fast_sim = True
    with pytest.raises(ValueError, match="protocol changed"):
        record_protocol(args)
    args.fast_sim = False
    args.graph_batches = [4]
    with pytest.raises(ValueError, match="protocol changed"):
        record_protocol(args)


def test_resume_reuses_recorded_batch_sizes_and_honors_explicit_changes(tmp_path):
    original = cluster.passthrough(arguments(tmp_path))
    args = parse_args([*original, "--graph-batches", "8", "4", "--no-fast-sim"])
    resolve_input_contract(args)
    record_protocol(args)
    resumed = parse_args(original)
    resolve_input_contract(resumed)
    assert resumed.graph_batches == [4, 8]
    assert not resumed.fast_sim
    record_protocol(resumed)
    changed = parse_args([*original, "--no-graphs"])
    resolve_input_contract(changed)
    with pytest.raises(ValueError, match="protocol changed"):
        record_protocol(changed)
    args.out = str(tmp_path / "graph_eval")
    record_protocol(args)
    args.graph_batches = []
    with pytest.raises(ValueError, match="protocol changed"):
        record_protocol(args)


def test_exact_shape_capture_reuses_graph_without_duplicate_forwards(monkeypatch):
    events = []
    model = SimpleNamespace(training=False, pi05=True)
    shared = object()
    monkeypatch.setattr(torch.cuda, "graph_pool_handle", lambda: shared)

    def predict(obs, noise):
        return noise + obs.tokenized_prompt[:, :1, None]

    def eager(_model, obs, noise, **kwargs):
        events.append(("eager", len(noise)))
        return predict(obs, noise), None, torch.arange(10)

    class FakeGraph:
        def __init__(self, _model, obs, noise, times, *, image_keys, pool):
            assert pool is shared
            assert len(times) == 10
            expected = torch.tensor(1.0)
            for t in times:
                assert torch.equal(t, expected)
                expected = expected + torch.tensor(-0.1)
            events.append(("capture", len(noise)))
            self.output = torch.empty_like(noise)

        def __call__(self, obs, noise):
            events.append(("replay", len(noise)))
            self.output.copy_(predict(obs, noise))
            return self.output

    monkeypatch.setattr(graphs, "Sampler", FakeGraph)
    monkeypatch.setattr(graphs, "sample_with_path", eager)
    run = graphs.EvalGraphs(model, [4, 8])

    def request(rows, number):
        obs = SimpleNamespace(tokenized_prompt=torch.full((rows, 32), number))
        noise = torch.full((rows, 10, 32), float(number))
        return run(model, obs, noise, num_steps=10, image_keys=("front", "wrist"), collect_path=False)[0]

    request(3, 1)
    assert events == [("eager", 3)]
    first = request(4, 2)
    second = request(4, 3)
    third = request(4, 4)
    fourth = request(4, 5)
    assert torch.all(first == 4)
    assert torch.all(second == 6)
    assert torch.all(third == 8)
    assert torch.all(fourth == 10)
    assert ("eager", 4) not in events
    assert events.count(("capture", 4)) == 1
    assert events.count(("replay", 4)) == 4
    request(8, 1)
    assert events[-2:] == [("capture", 8), ("replay", 8)]
