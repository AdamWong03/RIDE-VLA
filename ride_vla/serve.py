"""Policy-server entrypoint that registers RIDE-VLA frameworks first."""

import runpy

from ride_vla.frameworks import IntentVLA  # noqa: F401  (registers "IntentVLA")

runpy.run_module("deployment.model_server.server_policy", run_name="__main__")
