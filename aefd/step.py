"""One fixed-shape forward/backward graph. Sampling and communication stay outside capture."""

import torch

from aefd.objective import losses


def _inputs(batch, point):
    values = [*batch.student, batch.clean, *point]
    if batch.teacher is not None and batch.teacher is not batch.student:
        values.append(batch.teacher.pixels)
    return values


class Update:
    def __init__(self, student, teacher, shards, weight: float):
        self.student, self.teacher = student, teacher
        self.shards = shards
        self.weight = weight
        self.graph = None

    def backward(self, batch, point):
        self.shards.zero_grad()
        fm, sd = losses(self.student, self.teacher, batch, point)
        (fm + self.weight * sd).backward()
        return fm.detach(), sd.detach()

    def __call__(self, step, batch, point):
        if step <= 2:
            return self.backward(batch, point)
        inputs = _inputs(batch, point)
        if self.graph is None:
            self.static = inputs
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph):
                self.output = self.backward(batch, point)
        else:
            torch._foreach_copy_(self.static, inputs)
        self.graph.replay()
        return self.output
