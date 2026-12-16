"""Check optional timing with synthetic events and no model, training or simulator."""
import json
from types import SimpleNamespace

import numpy as np

from aefd import train
from aefd.eval import cluster


def test_sample_groups_stream_events_and_separates_host_wait(monkeypatch):
    ticks = iter((0.0, 0.5, 1.5, 1.75, 2.0))

    class Event:
        def __init__(self, *, enable_timing):
            assert enable_timing

        def record(self):
            self.tick = next(ticks)

        def elapsed_time(self, other):
            return other.tick - self.tick

    monkeypatch.setattr(train.torch.cuda, "Event", Event)
    sample = train._StepTimer()
    sample("input")
    sample("student")
    sample("input")
    sample("student")
    sample.next_host_ms = 4.0
    assert sample.result() == {"stream_ms": {"input": 0.75, "student": 1.25}, "next_host_ms": 4.0}


def test_policy_server_timing_reports_rows_and_preserves_replies(monkeypatch, capsys):
    replies = []
    monkeypatch.setenv("AEFD_TIMING", "1")
    monkeypatch.setattr(cluster, "send", lambda client, reply: replies.append((client, reply.tolist())))
    times = iter((1.01, 1.06, 1.08))
    monkeypatch.setattr(cluster, "time", SimpleNamespace(perf_counter=lambda: next(times)))
    server = cluster.Server(lambda q: np.arange(len(q)), shards=2)
    try:
        server.window_start = 1.0
        server.pending = [("a", [(), ()]), ("b", [()])]
        server.forward()
        server.report_timings()
        assert not server.samples
    finally:
        server.selector.close()
    assert replies == [("a", [0.0, 1.0]), ("b", [2.0])]
    output = json.loads(capsys.readouterr().out.removeprefix("server_timing "))
    assert output["through_forward"] == 1
    row = output["by_batch"]["3"]
    assert row["calls"] == 1
    np.testing.assert_allclose([row["window_s"], row["policy_s"], row["reply_s"]], [0.01, 0.05, 0.02])
