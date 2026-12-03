"""Load dev-game rosters from the loaded checkpoint's immutable training league."""
from pathlib import Path

import numpy as np

from app.backend.inference_adapters import get_policy_metadata
from basketworld_jax.eval.skills import ACTIVE_PLAYER_SKILL_REGISTRY
from basketworld_jax.leagues import load_league_snapshot


def training_league(game_state):
    runtime = game_state.jax_runtime
    metadata = get_policy_metadata(game_state.unified_policy) or {}
    reference = (metadata.get('trainer_config') or {}).get('league_reference')
    if not reference:
        raise ValueError('This checkpoint was not trained with a saved league.')
    checkpoint = getattr(game_state, 'unified_policy_path', None)
    if not checkpoint or not (Path(checkpoint) / 'league.json').is_file():
        raise ValueError('The training league snapshot is missing from this checkpoint.')
    return load_league_snapshot(
        Path(checkpoint) / 'league.json', reference=reference,
        environment=vars(runtime.environment_config),
    )


def league_catalog(game_state):
    try:
        snapshot = training_league(game_state)
    except ValueError as exc:
        return {'available': False, 'reason': str(exc)}
    return {
        'available': True, 'name': snapshot['name'], 'version': snapshot['version'],
        'sha256': snapshot['sha256'],
        'rosters': [{'id': r['id'], 'name': r['name']} for r in snapshot['rosters']],
    }


def prepare_rosters(runtime, snapshot, player_roster_id, opponent_roster_id):
    """Resolve every slot before changing the game; mirrors use distinct slot IDs."""
    rosters = {r['id']: r for r in snapshot['rosters']}
    if player_roster_id not in rosters or opponent_roster_id not in rosters:
        raise ValueError('Select two rosters from this checkpoint’s training league.')
    players = {p['id']: p for p in snapshot['players']}
    slots, teams = {}, {}
    for is_user, roster_id in ((True, player_roster_id), (False, opponent_roster_id)):
        roster = rosters[roster_id]
        is_a = runtime.user_team_is_a if is_user else not runtime.user_team_is_a
        ids = runtime._team_ids(is_a)
        if len(ids) != len(roster['members']):
            raise ValueError('Roster size does not match this game.')
        teams['team_a' if is_a else 'team_b'] = {'id': roster_id, 'name': roster['name']}
        for slot, member in zip(ids, roster['members']):
            player = players[member['player_id']]
            slots[str(slot)] = {**player, 'jersey_number': member['jersey_number']}
    updates = {
        d.runtime_field: np.asarray([[slots[str(i)]['skills'].get(d.key, 0.)
                                     for i in range(runtime.n_players)]], dtype=np.float32)
        for d in ACTIVE_PLAYER_SKILL_REGISTRY.descriptors
    }
    updates['rebound_skill_specialist'] = np.zeros((1, runtime.n_players), dtype=np.float32)
    identity = {
        'league_id': snapshot['league_id'], 'name': snapshot['name'],
        'version': snapshot['version'], 'sha256': snapshot['sha256'],
        'player_roster_id': player_roster_id, 'opponent_roster_id': opponent_roster_id,
        'teams': teams,
        'players': {slot: {key: player[key] for key in ('id', 'name', 'jersey_number')}
                    for slot, player in slots.items()},
    }
    return updates, identity
