from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import pickle
from typing import Any

import numpy as np

from basketworld_jax.scoring_metrics import SCORING_METRIC_SCHEMA_VERSION


CHECKPOINT_VERSION = 2
LEGACY_PICKLE_CHECKPOINT_VERSION = 1
STATE_SUBDIR = "state"
METADATA_FILENAME = "metadata.json"


def _tree_to_numpy(tree):
    if isinstance(tree, dict):
        return {key: _tree_to_numpy(value) for key, value in tree.items()}
    if isinstance(tree, tuple) and hasattr(tree, "_fields"):
        return type(tree)(*(_tree_to_numpy(value) for value in tree))
    if isinstance(tree, tuple):
        return tuple(_tree_to_numpy(value) for value in tree)
    if isinstance(tree, list):
        return [_tree_to_numpy(value) for value in tree]
    if isinstance(tree, np.ndarray):
        return np.asarray(tree)
    shape = getattr(tree, "shape", None)
    dtype = getattr(tree, "dtype", None)
    if shape is not None and dtype is not None:
        return np.asarray(tree)
    return tree


def _to_jsonable(value):
    if isinstance(value, dict):
        return {key: _to_jsonable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_to_jsonable(item) for item in value]
    if isinstance(value, tuple):
        return {
            "__kind__": "tuple",
            "items": [_to_jsonable(item) for item in value],
        }
    if isinstance(value, np.ndarray):
        return {
            "__kind__": "ndarray",
            "dtype": str(value.dtype),
            "data": value.tolist(),
        }
    if isinstance(value, np.generic):
        return value.item()
    return value


def _from_jsonable(value):
    if isinstance(value, dict):
        kind = value.get("__kind__")
        if kind == "ndarray":
            return np.asarray(value["data"], dtype=np.dtype(value["dtype"]))
        if kind == "tuple":
            return tuple(_from_jsonable(item) for item in value["items"])
        return {key: _from_jsonable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_from_jsonable(item) for item in value]
    return value


def build_checkpoint_payload(
    *,
    update_index: int,
    trainer_config: dict[str, Any],
    policy_spec: dict[str, Any],
    frozen_config: dict[str, Any],
    params,
    opt_state,
    current_state,
    eval_initial_state,
    base_key,
    eval_trajectories: list[dict[str, Any]],
    last_metrics: dict[str, Any] | None,
    selector_opt_state=None,
    opponent_info: dict[str, Any] | None = None,
    opponent_pool_state: dict[str, Any] | None = None,
    env_config: dict[str, Any] | None = None,
    intent_discriminator_state: dict[str, Any] | None = None,
    play_name_metadata: dict[str, Any] | None = None,
    observation_metadata: dict[str, Any] | None = None,
    source_provenance: dict[str, Any] | None = None,
    resolved_training_config: dict[str, Any] | None = None,
    effective_env_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload = {
        "checkpoint_version": CHECKPOINT_VERSION,
        "scoring_metric_schema_version": SCORING_METRIC_SCHEMA_VERSION,
        "saved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "update_index": int(update_index),
        "trainer_config": dict(trainer_config),
        "policy_spec": dict(policy_spec),
        "frozen_config": dict(frozen_config),
        "env_config": dict(env_config) if env_config is not None else None,
        "state": {
            "params": _tree_to_numpy(params),
            "opt_state": _tree_to_numpy(opt_state),
            "current_state": _tree_to_numpy(current_state),
            "eval_initial_state": _tree_to_numpy(eval_initial_state),
            "base_key": _tree_to_numpy(base_key),
        },
        "eval_trajectories": list(eval_trajectories),
        "last_metrics": None if last_metrics is None else dict(last_metrics),
        "opponent_info": None if opponent_info is None else dict(opponent_info),
    }
    if opponent_pool_state is not None:
        pool_state = dict(opponent_pool_state)
        payload["opponent_pool_state"] = {
            "candidate_infos": list(pool_state.get("candidate_infos", [])),
            "rng_state": dict(pool_state.get("rng_state", {})),
            "enabled": bool(pool_state.get("enabled", False)),
            "pfsp_state": pool_state.get("pfsp_state"),
            "roster_pfsp_state": pool_state.get("roster_pfsp_state"),
            "sampling_config": pool_state.get("sampling_config"),
            "cache_state": pool_state.get("cache_state"),
            "evolving_enabled": pool_state.get("evolving_state") is not None,
        }
        if pool_state.get("evolving_state") is not None:
            evolving = pool_state["evolving_state"]
            payload["opponent_pool_state"]["evolving_metadata"] = {
                "version": evolving["version"], "retired": evolving["retired"],
                "branches": [{k: v for k, v in branch.items() if k not in {"opt_state", "key"}}
                             for branch in evolving["branches"]],
            }
            payload["state"]["evolving_opponents"] = _tree_to_numpy({
                "key": evolving["key"], "pending": evolving["pending"],
                "branches": [{"opt_state": branch["opt_state"], "key": branch["key"]}
                             for branch in evolving["branches"]],
            })
        payload["state"]["opponent_candidate_params"] = _tree_to_numpy(
            pool_state.get("candidate_params")
        )
        payload["state"]["opponent_pending_params"] = _tree_to_numpy(
            pool_state.get("pending_params")
        )
        payload["state"]["opponent_assignments"] = _tree_to_numpy(
            pool_state.get("assignments", {})
        )
        payload["state"]["opponent_deterministic_modes"] = _tree_to_numpy(
            pool_state.get("deterministic_modes", {})
        )
    if selector_opt_state is not None:
        payload["state"]["selector_opt_state"] = _tree_to_numpy(selector_opt_state)
    if intent_discriminator_state is not None:
        payload["intent_discriminator_state"] = dict(intent_discriminator_state)
        payload["state"]["intent_discriminator_params"] = _tree_to_numpy(
            intent_discriminator_state.get("params")
        )
        payload["state"]["intent_discriminator_opt_state"] = _tree_to_numpy(
            intent_discriminator_state.get("opt_state")
        )
    if play_name_metadata is not None:
        payload["play_name_metadata"] = dict(play_name_metadata)
    if observation_metadata is not None:
        payload["observation_metadata"] = dict(observation_metadata)
    if source_provenance is not None:
        payload["source_provenance"] = dict(source_provenance)
    if resolved_training_config is not None:
        payload["resolved_training_config"] = dict(resolved_training_config)
    if effective_env_config is not None:
        payload["effective_env_config"] = dict(effective_env_config)
    return payload


def _metadata_from_payload(payload: dict[str, Any]) -> dict[str, Any]:
    metadata = {
        "checkpoint_version": int(payload["checkpoint_version"]),
        "scoring_metric_schema_version": int(payload.get("scoring_metric_schema_version", 1)),
        "saved_at": str(payload["saved_at"]),
        "update_index": int(payload["update_index"]),
        "trainer_config": _to_jsonable(dict(payload["trainer_config"])),
        "policy_spec": _to_jsonable(dict(payload["policy_spec"])),
        "frozen_config": _to_jsonable(dict(payload["frozen_config"])),
        "eval_trajectories": _to_jsonable(payload["eval_trajectories"]),
        "last_metrics": _to_jsonable(payload["last_metrics"]),
        "opponent_info": _to_jsonable(payload.get("opponent_info")),
    }
    if payload.get("opponent_pool_state") is not None:
        metadata["opponent_pool_state"] = _to_jsonable(
            payload["opponent_pool_state"]
        )
    if payload.get("env_config") is not None:
        metadata["env_config"] = _to_jsonable(dict(payload["env_config"]))
    if payload.get("intent_discriminator_state") is not None:
        state = dict(payload["intent_discriminator_state"])
        metadata["intent_discriminator_state"] = _to_jsonable(
            {
                "config": dict(state.get("config", {}) or {}),
                "bonus_stats": dict(state.get("bonus_stats", {}) or {}),
                "enabled": bool(state.get("enabled", False)),
            }
        )
    if payload.get("play_name_metadata") is not None:
        play_name_metadata = dict(payload["play_name_metadata"] or {})
        metadata["play_name_metadata"] = _to_jsonable(play_name_metadata)
        play_name_map = {}
        for item in play_name_metadata.get("play_names", []) or []:
            if not isinstance(item, dict):
                continue
            try:
                intent_index = int(item.get("intent_index"))
            except Exception:
                continue
            play_name = str(item.get("play_name", "")).strip()
            if play_name:
                play_name_map[str(intent_index)] = play_name
        metadata["play_name_map"] = play_name_map
        model_codename = str(play_name_metadata.get("model_codename", "")).strip()
        if model_codename:
            metadata["model_codename"] = model_codename
    if payload.get("observation_metadata") is not None:
        metadata["observation_metadata"] = _to_jsonable(
            dict(payload["observation_metadata"])
        )
    if payload.get("source_provenance") is not None:
        metadata["source_provenance"] = _to_jsonable(
            dict(payload["source_provenance"])
        )
    if payload.get("resolved_training_config") is not None:
        metadata["resolved_training_config"] = _to_jsonable(
            dict(payload["resolved_training_config"])
        )
    if payload.get("effective_env_config") is not None:
        metadata["effective_env_config"] = _to_jsonable(payload["effective_env_config"])
    return metadata


def _payload_from_metadata(metadata: dict[str, Any], state: dict[str, Any]) -> dict[str, Any]:
    payload = {
        "checkpoint_version": int(metadata["checkpoint_version"]),
        "scoring_metric_schema_version": int(metadata.get("scoring_metric_schema_version", 1)),
        "saved_at": metadata["saved_at"],
        "update_index": int(metadata["update_index"]),
        "trainer_config": _from_jsonable(metadata["trainer_config"]),
        "policy_spec": _from_jsonable(metadata["policy_spec"]),
        "frozen_config": _from_jsonable(metadata["frozen_config"]),
        "params": state["params"],
        "opt_state": state["opt_state"],
        "selector_opt_state": state.get("selector_opt_state"),
        "current_state": state["current_state"],
        "eval_initial_state": state["eval_initial_state"],
        "base_key": state["base_key"],
        "eval_trajectories": _from_jsonable(metadata["eval_trajectories"]),
        "last_metrics": _from_jsonable(metadata["last_metrics"]),
        "opponent_info": _from_jsonable(metadata.get("opponent_info")),
    }
    if "opponent_pool_state" in metadata:
        pool_meta = dict(
            _from_jsonable(metadata.get("opponent_pool_state")) or {}
        )
        payload["opponent_pool_state"] = {
            **pool_meta,
            "evolving_state": state.get("evolving_opponents"),
            "candidate_params": state.get("opponent_candidate_params"),
            "pending_params": state.get("opponent_pending_params"),
            "assignments": state.get("opponent_assignments", {}),
            "deterministic_modes": state.get("opponent_deterministic_modes", {}),
        }
        if pool_meta.get("evolving_enabled"):
            tensors = state.get("evolving_opponents")
            descriptors = pool_meta.get("evolving_metadata")
            if tensors is None or descriptors is None or len(tensors["branches"]) != len(descriptors["branches"]):
                raise ValueError("Checkpoint lacks complete evolving opponent state.")
            payload["opponent_pool_state"]["evolving_state"] = {
                **descriptors, **tensors,
                "branches": [{**info, **values} for info, values in
                             zip(descriptors["branches"], tensors["branches"], strict=True)],
            }
    if "env_config" in metadata:
        payload["env_config"] = _from_jsonable(metadata["env_config"])
    if "intent_discriminator_state" in metadata:
        disc_meta = _from_jsonable(metadata["intent_discriminator_state"])
        payload["intent_discriminator_state"] = {
            **dict(disc_meta or {}),
            "params": state.get("intent_discriminator_params"),
            "opt_state": state.get("intent_discriminator_opt_state"),
        }
    if "play_name_metadata" in metadata:
        payload["play_name_metadata"] = _from_jsonable(metadata["play_name_metadata"])
    if "play_name_map" in metadata:
        payload["play_name_map"] = _from_jsonable(metadata["play_name_map"])
    if "model_codename" in metadata:
        payload["model_codename"] = metadata["model_codename"]
    if "observation_metadata" in metadata:
        payload["observation_metadata"] = _from_jsonable(
            metadata["observation_metadata"]
        )
    if "source_provenance" in metadata:
        payload["source_provenance"] = _from_jsonable(metadata["source_provenance"])
    if "resolved_training_config" in metadata:
        payload["resolved_training_config"] = _from_jsonable(
            metadata["resolved_training_config"]
        )
    if "effective_env_config" in metadata:
        payload["effective_env_config"] = _from_jsonable(metadata["effective_env_config"])
    return payload


def _state_dir(path: str | Path) -> Path:
    # Orbax requires absolute checkpoint paths even when our metadata helpers
    # accept relative paths from CLI arguments.
    return Path(path).expanduser().resolve() / STATE_SUBDIR


def _metadata_path(path: str | Path) -> Path:
    return Path(path) / METADATA_FILENAME


def _read_checkpoint_metadata(path: str | Path) -> dict[str, Any]:
    checkpoint_path = Path(path)
    metadata_file = _metadata_path(checkpoint_path)
    if not metadata_file.is_file():
        raise FileNotFoundError(f"JAX checkpoint metadata not found at {metadata_file}.")
    with metadata_file.open("r", encoding="utf-8") as handle:
        metadata = json.load(handle)
    version = int(metadata.get("checkpoint_version", 0))
    if version != CHECKPOINT_VERSION:
        raise ValueError(
            f"Unsupported JAX checkpoint version {version}; expected {CHECKPOINT_VERSION}."
        )
    return metadata


def load_checkpoint_metadata(path: str | Path) -> dict[str, Any]:
    """Load a checkpoint's JSON metadata without restoring its Orbax state.

    Evaluation preflight needs environment and trainer settings, not policy
    tensors.  Reading this compact sidecar prevents an otherwise redundant
    full restore before the runtime performs the one restore it actually needs.
    """
    checkpoint_path = Path(path)
    if checkpoint_path.is_file():
        payload = _load_legacy_pickle_checkpoint(checkpoint_path)
        return {
            key: value
            for key, value in payload.items()
            if key not in {"params", "opt_state", "current_state", "eval_initial_state"}
        }
    metadata = _read_checkpoint_metadata(checkpoint_path)
    payload: dict[str, Any] = {
        "checkpoint_version": int(metadata["checkpoint_version"]),
        "scoring_metric_schema_version": int(metadata.get("scoring_metric_schema_version", 1)),
        "saved_at": metadata["saved_at"],
        "update_index": int(metadata["update_index"]),
        "trainer_config": _from_jsonable(metadata["trainer_config"]),
        "policy_spec": _from_jsonable(metadata["policy_spec"]),
        "frozen_config": _from_jsonable(metadata["frozen_config"]),
    }
    for key in (
        "env_config",
        "observation_metadata",
        "source_provenance",
        "resolved_training_config",
        "effective_env_config",
        # Resume preflight needs persisted matchmaking state without loading tensors.
        "opponent_pool_state",
    ):
        if key in metadata:
            payload[key] = _from_jsonable(metadata[key])
    return payload


def _save_orbax_state(path: str | Path, state: dict[str, Any]) -> None:
    import orbax.checkpoint as ocp

    checkpointer = ocp.StandardCheckpointer()
    # StandardCheckpointer cannot write zero-sized tensors (for example the
    # random-roster mode's empty roster history). Preserve them losslessly.
    import jax
    def encode_empty(value):
        if isinstance(value, np.ndarray) and value.size == 0:
            return {"__bw_empty_shape__": np.asarray(value.shape, dtype=np.int64),
                    "__bw_empty_dtype__": np.frombuffer(value.dtype.str.encode("ascii"), dtype=np.uint8)}
        return value
    encoded = jax.tree.map(encode_empty, state)
    checkpointer.save(_state_dir(path), encoded, force=True)
    checkpointer.wait_until_finished()
    checkpointer.close()


def _load_orbax_state(path: str | Path) -> dict[str, Any]:
    import orbax.checkpoint as ocp

    checkpointer = ocp.StandardCheckpointer()
    try:
        restored = checkpointer.restore(_state_dir(path))
        import jax
        def is_empty(value):
            return isinstance(value, dict) and set(value) == {"__bw_empty_shape__", "__bw_empty_dtype__"}
        def decode_empty(value):
            if is_empty(value):
                dtype = bytes(np.asarray(value["__bw_empty_dtype__"], dtype=np.uint8)).decode("ascii")
                return np.empty(tuple(np.asarray(value["__bw_empty_shape__"], dtype=int)), dtype=dtype)
            return value
        return dict(jax.tree.map(decode_empty, restored, is_leaf=is_empty))
    finally:
        checkpointer.close()


def _load_legacy_pickle_checkpoint(path: str | Path) -> dict[str, Any]:
    checkpoint_path = Path(path)
    with checkpoint_path.open("rb") as handle:
        payload = pickle.load(handle)
    version = int(payload.get("checkpoint_version", 0))
    if version != LEGACY_PICKLE_CHECKPOINT_VERSION:
        raise ValueError(
            f"Unsupported legacy JAX checkpoint version {version}; expected {LEGACY_PICKLE_CHECKPOINT_VERSION}."
        )
    return {"scoring_metric_schema_version": 1, **payload}


def save_checkpoint(path: str | Path, payload: dict[str, Any]) -> Path:
    checkpoint_path = Path(path)
    checkpoint_path.mkdir(parents=True, exist_ok=True)
    _save_orbax_state(checkpoint_path, dict(payload["state"]))
    with _metadata_path(checkpoint_path).open("w", encoding="utf-8") as handle:
        json.dump(_metadata_from_payload(payload), handle, indent=2, sort_keys=True)
    return checkpoint_path


def load_checkpoint(path: str | Path) -> dict[str, Any]:
    checkpoint_path = Path(path)
    if checkpoint_path.is_file():
        return _load_legacy_pickle_checkpoint(checkpoint_path)

    metadata = _read_checkpoint_metadata(checkpoint_path)
    state = _load_orbax_state(checkpoint_path)
    return _payload_from_metadata(metadata, state)


def build_checkpoint_paths(
    checkpoint_dir: str | Path,
    *,
    update_index: int,
) -> tuple[Path, Path]:
    root = Path(checkpoint_dir)
    numbered = root / f"update_{int(update_index):07d}"
    latest = root / "latest"
    return numbered, latest
