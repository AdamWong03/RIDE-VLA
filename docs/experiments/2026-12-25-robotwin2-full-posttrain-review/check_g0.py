"""Compare the released Pi_05 Orbax array index to the local OpenPI parameter tree.

Does not load weights, validate normalization or check numerical equivalence.
"""

import argparse
import json
import math
from pathlib import Path

import flax.nnx as nnx
import jax
import tensorstore as ts
from flax.traverse_util import flatten_dict
from openpi.models.pi0_config import Pi0Config


def check(checkpoint: Path) -> dict:
    root = (checkpoint / "params").resolve(strict=True)
    store = ts.KvStore.open({"driver": "ocdbt", "base": root.as_uri() + "/"}).result()
    actual = {}
    for key in store.list().result():
        if key.endswith(b"/.zarray"):
            desc = json.loads(store.read(key).result().value)
            actual[key.decode().removesuffix("/.zarray")] = desc["shape"]
    config = Pi0Config(
        pi05=True, action_horizon=50, action_dim=32, discrete_state_input=True, pytorch_compile_mode=None
    )
    model = nnx.eval_shape(lambda: config.create(jax.random.key(0)))
    shapes = flatten_dict(nnx.state(model).to_pure_dict(), sep=".")
    expected = {f"params.{name}.value": list(spec.shape) for name, spec in shapes.items()}
    differences = {
        name: {"expected": expected.get(name), "actual": actual.get(name)}
        for name in sorted(actual.keys() | expected.keys())
        if actual.get(name) != expected.get(name)
    }
    if differences:
        raise ValueError(f"Incompatible parameter tree: {differences}")
    return {
        "matching_arrays": len(actual),
        "parameter_count": sum(math.prod(shape) for shape in actual.values()),
        "action_in": actual["params.action_in_proj.kernel.value"],
        "action_out": actual["params.action_out_proj.kernel.value"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="extracted directory 29999 containing params/")
    print(json.dumps(check(parser.parse_args().checkpoint), indent=2))
