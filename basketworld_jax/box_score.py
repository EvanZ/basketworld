"""Shared live-app and season box-score event accounting (host-side only)."""
from __future__ import annotations

import numpy as np

from basketworld_jax.env.minimal import SHOT_TYPE_DUNK, SHOT_TYPE_THREE

BOX_SCORE_FIELDS = (
    "pts", "fgm", "fga", "two_pm", "two_pa", "three_pm", "three_pa",
    "dunk_m", "dunk_a", "orb", "drb", "reb", "ast", "stl", "blk", "tov",
    "perimeter_contests", "rim_contests",
)
EVENT_FIELDS = (
    "shot_attempt", "shot_success", "shot_shooter", "shot_type", "shot_value",
    "shot_blocked", "shot_blocker", "assist", "assist_passer", "rebound_attempt",
    "rebound_winner", "offensive_rebound", "defensive_rebound", "turnover",
    "turnover_player", "steal_player", "shot_perimeter_contest_candidates",
    "shot_rim_contest_candidates",
)


def empty_box_score():
    return dict.fromkeys(BOX_SCORE_FIELDS, 0)


def record_event(players, unattributed_turnovers, event, *, prior_offense_team, attribution_seed, step):
    """Players are stable slot-ordered dictionaries; returns no gameplay data."""
    def line(pid):
        index = int(pid)
        return players[index] if 0 <= index < len(players) else None

    def credit(pid, stat, amount=1):
        row = line(pid)
        if row is not None:
            row[stat] += amount

    if event.get("shot_attempt", 0):
        shooter = event["shot_shooter"]
        made = int(bool(event["shot_success"]))
        shot_type = int(event["shot_type"])
        prefix = "three" if shot_type == SHOT_TYPE_THREE else "two"
        credit(shooter, "fga")
        credit(shooter, "fgm", made)
        credit(shooter, f"{prefix}_pa")
        credit(shooter, f"{prefix}_pm", made)
        if shot_type == SHOT_TYPE_DUNK:
            credit(shooter, "dunk_a")
            credit(shooter, "dunk_m", made)
        credit(shooter, "pts", made * int(round(float(event["shot_value"]))))
        for kind, (field, stat) in enumerate((
            ("shot_perimeter_contest_candidates", "perimeter_contests"),
            ("shot_rim_contest_candidates", "rim_contests"),
        )):
            mask = int(event.get(field, 0) or 0)
            candidates = [pid for pid in range(len(players)) if mask & (1 << pid)]
            if candidates:
                rng = np.random.default_rng(np.random.SeedSequence([attribution_seed, step, kind]))
                credit(int(rng.choice(candidates)), stat)
    if event.get("shot_blocked", 0):
        credit(event.get("shot_blocker", -1), "blk")
    if event.get("assist", 0):
        credit(event.get("assist_passer", -1), "ast")
    if event.get("rebound_attempt", 0):
        winner = event.get("rebound_winner", -1)
        if event.get("offensive_rebound", 0):
            credit(winner, "orb")
            credit(winner, "reb")
        elif event.get("defensive_rebound", 0):
            credit(winner, "drb")
            credit(winner, "reb")
    if event.get("turnover", 0):
        loser = event.get("turnover_player", -1)
        if line(loser) is None:
            unattributed_turnovers[int(prior_offense_team)] += 1
        else:
            credit(loser, "tov")
        credit(event.get("steal_player", -1), "stl")
