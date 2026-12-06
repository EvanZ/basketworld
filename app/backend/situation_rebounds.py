"""Read-only, all-target rebound probabilities for a frozen Situation draft."""
import numpy as np

from basketworld_jax.env.minimal import (
    _rebound_winner_logits_for_positions,
    build_shot_profile_batch,
)


def situation_rebound_probabilities(runtime):
    """P(player wins | miss), with positions fixed and the loaded kernel rules.

    Integrate every landing cell, not the observation's optional top-N
    approximation. This neither samples an outcome nor consumes any RNG.
    """
    state, static = runtime.state, runtime.static
    holder = int(np.asarray(state.ball_holder)[0])
    offense = set(map(int, runtime._active_team_ids(offense=True)))
    unavailable = lambda reason: {"available": False, "reason": reason}
    if not bool(np.asarray(static.enable_rebounds)):
        return unavailable("Rebounds are disabled")
    if holder < 0 or holder not in offense:
        return unavailable("Select an offensive ball handler")
    positions = np.asarray(state.positions[0])
    coords = np.asarray(static.cell_coords)
    cells = np.flatnonzero(np.all(coords == positions[holder], axis=-1))
    if not len(cells):
        return unavailable("Ball handler is outside the court")
    profile = build_shot_profile_batch(static, state, runtime.jnp)
    shot_type = int(np.asarray(profile["shot_type"])[0, holder])
    raw = np.asarray(static.rebound_target_probs)[shot_type, int(cells[0])]
    mix = float(np.asarray(static.rebound_target_uniform_mix))
    mixed = (1 - mix) * raw + mix / len(raw)
    target_logits = np.log(np.maximum(mixed, 1e-8)) / float(np.asarray(static.rebound_target_temperature))
    target_probs = runtime._softmax_np(target_logits)
    # The same winner-logit function used by the environment, broadcast over
    # every possible target. NumPy keeps this small UI diagnostic off the JIT path.
    host_static = runtime.jax.device_get(static)
    logits, _, _ = _rebound_winner_logits_for_positions(
        host_static, positions[None, :, :], np.asarray(state.rebound_skill[0])[None, :],
        np.arange(len(coords), dtype=np.int32)[:, None], np,
    )
    weights = np.exp(logits - logits.max(axis=-1, keepdims=True))
    conditional = weights / weights.sum(axis=-1, keepdims=True)
    probs = target_probs @ conditional
    probs = probs / probs.sum()
    orb = float(sum(probs[i] for i in offense))
    return {"available": True, "shooter_id": holder, "condition": "miss", "positions_fixed": True,
            "player_probs": {str(i): float(p) for i, p in enumerate(probs)},
            "orb_probability": orb, "drb_probability": float(1 - orb),
            "offense_team": "team_a" if int(np.asarray(state.offense_team)[0]) == 0 else "team_b"}
