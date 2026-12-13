"""Time the real dev-game initialization in an isolated process.

Usage: .env/bin/python scripts/profile_dev_checkpoint_load.py --run-id RUN_ID
       --checkpoint update_0004007 --output /tmp/checkpoint-load.json

Does not call or restart the live gameplay server. Downloads use a temporary
directory so the live server's checkpoint cache is not modified. Timings are
wall time, including natural JAX synchronization in the UI path; no artificial
device barriers are added. Nested timings overlap: use exclusive_seconds for
an additive breakdown. Background Fast Mode preparation is reported separately.
"""

from __future__ import annotations

import argparse
import asyncio
from contextlib import contextmanager
import functools
import json
from pathlib import Path
import sys
import tempfile
import threading
import time
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


class Timings:
    def __init__(self):
        self.local = threading.local()
        self.events = []

    @contextmanager
    def stage(self, name):
        stack = getattr(self.local, "stack", None)
        if stack is None:
            stack = self.local.stack = []
        frame = {"stage": name, "children": 0.0, "depth": len(stack)}
        stack.append(frame)
        start = time.perf_counter()
        try:
            yield
        finally:
            elapsed = time.perf_counter() - start
            stack.pop()
            if stack:
                stack[-1]["children"] += elapsed
            event = {
                "stage": name,
                "seconds": elapsed,
                "exclusive_seconds": elapsed - frame["children"],
                "depth": frame["depth"],
                "thread": threading.current_thread().name,
            }
            self.events.append(event)
            print(f"[load-profile] {name}: {elapsed:.3f}s "
                  f"(exclusive {event['exclusive_seconds']:.3f}s)", flush=True)

    def wrap(self, obj, name, label=None):
        original = getattr(obj, name)

        @functools.wraps(original)
        def measured(*args, **kwargs):
            with self.stage(label or name):
                return original(*args, **kwargs)

        setattr(obj, name, measured)


async def profile(args):
    timings = Timings()
    results = []
    with timings.stage("backend_imports"):
        # Load the same environment configuration and modules as the server.
        from app.backend.main import app
        from app.backend.routes import lifecycle_routes as lifecycle
        from app.backend.routes import policy_routes
        from app.backend import policies
        from app.backend.jax_dev_runtime import JaxDevRuntime
        from app.backend.schemas import InitGameRequest, SetPhiParamsRequest
        from basketworld_jax.checkpoints import checkpoint
        import mlflow
        from fastapi.encoders import jsonable_encoder
        from starlette.responses import JSONResponse

    for name in (
        "setup_mlflow", "get_unified_policy_path", "load_inference_policy",
        "_jax_local_env_config_from_metadata", "get_mlflow_phi_shaping_params",
        "_resolve_start_template_library_for_init", "validate_policy_observation_schema",
        "_capture_turn_start_snapshot", "get_ui_game_state", "_compute_param_counts_from_policy",
    ):
        timings.wrap(lifecycle, name)
    timings.wrap(policies, "list_policies_from_run")
    timings.wrap(mlflow.tracking.MlflowClient, "get_run", "mlflow_get_run")
    timings.wrap(checkpoint, "_load_orbax_state", "restore_checkpoint_arrays")
    for name in (
        "__init__", "reset", "observation_dict", "_sync_environment",
        "prepare_fast_mode", "_team_policy_output", "state_values",
    ):
        timings.wrap(JaxDevRuntime, name, f"runtime.{name}")

    original_download = mlflow.tracking.MlflowClient.download_artifacts
    with tempfile.TemporaryDirectory(prefix="bw-load-profile-") as cache:
        def download(client, run_id, path, dst_path=None):
            with timings.stage("download_checkpoint_artifacts"):
                return original_download(client, run_id, path, cache)

        with patch.object(mlflow.tracking.MlflowClient, "download_artifacts", download):
            for trial in range(args.repeats):
                start_index = len(timings.events)
                with timings.stage(f"load_{trial + 1}"):
                    with timings.stage("read_previous_phi_settings"):
                        saved_phi = policy_routes.get_phi_params()
                    with timings.stage("init_game"):
                        response = await lifecycle.init_game(InitGameRequest(
                            run_id=args.run_id, user_team_name="OFFENSE",
                            unified_policy_name=args.checkpoint,
                        ))
                    with timings.stage("encode_response"):
                        encoded = JSONResponse(jsonable_encoder(response))
                    fast_mode_before_restore = lifecycle.game_state.jax_runtime.fast_kernel_status()
                    prepared_executables = {
                        name: {'loaded_from_disk': runner.loaded_from_disk,
                               'path': str(runner.artifact_path)}
                        for name in ('_reset_runner', '_observation_runner', '_step_batch_runner')
                        if (runner := getattr(lifecycle.game_state.jax_runtime, name, None)) is not None
                    }
                    with timings.stage("restore_previous_phi_settings"):
                        policy_routes.set_phi_params(SetPhiParamsRequest(**saved_phi))
                print(f"[load-profile] Response bytes: {len(encoded.body)}", flush=True)
                # The route starts this in the background. Do not charge its
                # remaining duration to the time needed to return the game.
                with timings.stage("background_fast_mode_remaining_wait"):
                    # Restoring phi settings can invalidate the runtime's
                    # generation flag while its old compiler thread still runs.
                    # Join the actual workers before interpreter shutdown.
                    for worker in threading.enumerate():
                        if worker.name != "basketworld-fast-mode-warmup":
                            continue
                        await asyncio.to_thread(worker.join, 180)
                        if worker.is_alive():
                            raise TimeoutError("Fast Mode preparation exceeded 180 seconds")
                results.append({
                    "trial": trial + 1,
                    "checkpoint": lifecycle.game_state.unified_policy_key,
                    "fast_mode_before_phi_restore": fast_mode_before_restore,
                    "prepared_executables": prepared_executables,
                    "fast_mode": lifecycle.game_state.jax_runtime.fast_kernel_status(),
                    "response_bytes": len(encoded.body),
                    "events": timings.events[start_index:],
                })
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(json.dumps({
                    "run_id": args.run_id,
                    "notes": "Isolated backend load; excludes browser rendering and HTTP transport. "
                             "Imports are server startup cost, outside load time. "
                             "Inclusive durations overlap. No artificial JAX synchronization.",
                    "backend_imports": timings.events[0],
                    "trials": results,
                }, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    asyncio.run(profile(args))
