"""Pooled roster matchup estimates and bounded, local runtime evidence (#89)."""
from collections import deque
from datetime import datetime, timezone
import json
from pathlib import Path
import numpy as np
from basketworld_jax.train.pfsp import competitive_weights

DEFAULTS = {'roster_matchmaking': 'uniform', 'roster_pfsp_epsilon': .10, 'roster_pfsp_exponent': 1.0,
            'roster_pfsp_half_life_updates': 500., 'roster_pfsp_max_effective_games': 256.}
MODES = ('sampled', 'deterministic')


def config_values(args):
    get = args.get if isinstance(args, dict) else lambda k, d: getattr(args, k, d)
    values = {k: get(k, v) for k, v in DEFAULTS.items()}
    if values['roster_matchmaking'] not in ('uniform', 'pfsp'):
        raise ValueError('Invalid roster_matchmaking.')
    for k in list(DEFAULTS)[1:]:
        v = float(values[k])
        if not np.isfinite(v) or (not 0 <= v <= 1 if k.endswith('epsilon') else v <= 0):
            raise ValueError(f'Invalid {k}.')
        values[k] = v
    if values['roster_matchmaking'] == 'pfsp' and get('roster_source', 'random') != 'league':
        raise ValueError('Roster PFSP requires a published league (roster_source=league).')
    if values['roster_matchmaking'] == 'pfsp' and get('grouped_opponent_sampling', False):
        raise ValueError('Roster PFSP requires game-pinned opponents; disable grouped_opponent_sampling.')
    return values


class RosterPFSP:
    VERSION = 1

    def __init__(self, snapshot, config, payload=None):
        self.config = config_values({**config, 'roster_source': 'league'})
        self.reference = {k: snapshot[k] for k in ('league_id', 'version', 'sha256')}
        self.teams = [{'id': t['id'], 'name': t['name']} for t in snapshot['rosters']]
        self.n = len(self.teams)
        self.update = 0
        self.score = np.zeros((2, self.n, self.n))
        self.evidence = np.zeros_like(self.score)
        self.games = np.zeros_like(self.score, dtype=np.int64)
        self.wins = np.zeros_like(self.games)
        self.ties = np.zeros_like(self.games)
        self.intervals = {}
        self.recent = deque(maxlen=100)
        if payload is not None:
            saved_config = dict(payload.get('config') or {})
            saved_config.setdefault('roster_pfsp_exponent', 1.0)
            if (payload.get('version') != self.VERSION or saved_config != self.config
                    or payload.get('league_reference') != self.reference):
                raise ValueError('Roster PFSP checkpoint contract mismatch.')
            self.update = int(payload['update'])
            for name in ('score', 'evidence', 'games', 'wins', 'ties'):
                array = np.asarray(payload[name], dtype=getattr(self, name).dtype)
                if array.shape != self.score.shape or not np.all(np.isfinite(array)) or np.any(array < 0):
                    raise ValueError(f'Invalid roster PFSP checkpoint {name}.')
                setattr(self, name, array)
            if np.any(self.score > self.evidence) or np.any(self.wins + self.ties > self.games):
                raise ValueError('Invalid roster PFSP checkpoint outcome totals.')
            if len(payload.get('recent', [])) > 100 or len(payload.get('intervals', {})) > 100:
                raise ValueError('Invalid unbounded roster PFSP diagnostics.')
            self.recent.extend(payload.get('recent', []))
            for key, value in payload.get('intervals', {}).items():
                bucket = self._bucket(int(key))
                for name in bucket:
                    a = np.asarray(value[name], dtype=bucket[name].dtype)
                    if a.shape != bucket[name].shape or not np.isfinite(a).all() or (a < 0).any():
                        raise ValueError('Invalid roster PFSP interval.')
                    bucket[name] = a

    def advance(self, update):
        if update < self.update:
            raise ValueError('Roster PFSP update cannot move backwards.')
        decay = 2. ** (-(update - self.update) / self.config['roster_pfsp_half_life_updates'])
        self.score *= decay
        self.evidence *= decay
        self.update = int(update)
        self.intervals = {u: b for u, b in self.intervals.items() if u > update - 100}

    def estimates(self):
        return (self.score + 1.) / (self.evidence + 2.)

    def probabilities(self):
        p = self.estimates()
        w = competitive_weights(p, self.config['roster_pfsp_exponent'])
        total = w.sum(axis=-1, keepdims=True)
        even = np.divide(w, total, out=np.full_like(w, 1. / self.n), where=total > 0)
        epsilon = self.config['roster_pfsp_epsilon']
        return ((1. - epsilon) * even + epsilon / self.n).astype(np.float32)

    def _bucket(self, update):
        if update not in self.intervals:
            self.intervals[update] = {'actual': np.zeros_like(self.games),
                                      'expected': np.zeros_like(self.score),
                                      'learner': np.zeros(self.n, dtype=np.int64)}
        return self.intervals[update]

    def assignments(self, ids, modes, probabilities, *, update, learner_side):
        ids = np.asarray(ids).reshape(-1, 2)
        modes = np.asarray(modes, dtype=int).reshape(-1)
        bucket = self._bucket(update)
        a, b = ids[:, learner_side], ids[:, 1 - learner_side]
        np.add.at(bucket['learner'], a[a >= 0], 1)
        eligible = (a >= 0) & (b >= 0)
        a, b, modes = a[eligible], b[eligible], modes[eligible]
        np.add.at(bucket['actual'], (modes, a, b), 1)
        # Add one complete conditional distribution per actual roster draw.
        for mode in range(2):
            counts = np.bincount(a[modes == mode], minlength=self.n)
            bucket['expected'][mode] += counts[:, None] * probabilities[mode]

    def observe_rollouts(self, trajectories, probabilities, *, update, candidates=None):
        self.advance(update)
        records = []
        for role, trajectory in trajectories.items():
            d = trajectory.roster_diagnostics
            if d is None:
                raise ValueError('Roster PFSP requires runtime assignment diagnostics.')
            d = {k: np.asarray(v) for k, v in d.items()}
            side = 0 if role == 'offense' else 1
            assigned = d['assigned'].astype(bool)
            self.assignments(d['next_ids'][assigned], d['next_mode'][assigned], probabilities,
                             update=update, learner_side=side)
            completed = (np.asarray(trajectory.dones).astype(bool)
                         & np.asarray(trajectory.active_mask).astype(bool)
                         & ~np.asarray(trajectory.truncated).astype(bool))
            ids = d['ids'][completed]
            a, b = ids[:, side], ids[:, 1-side]
            mode = np.asarray(trajectory.opponent_deterministic_episode)[completed].astype(int)
            score = np.asarray(trajectory.terminal_learner_win_score)[completed]
            if not np.isin(score, [0., .5, 1.]).all():
                raise ValueError('Invalid roster PFSP outcome.')
            eligible = (a >= 0) & (b >= 0)
            index = (mode[eligible], a[eligible], b[eligible])
            np.add.at(self.score, index, score[eligible])
            np.add.at(self.evidence, index, 1.)
            np.add.at(self.games, index, 1)
            np.add.at(self.wins, index, (score[eligible] == 1).astype(int))
            np.add.at(self.ties, index, (score[eligible] == .5).astype(int))
            # Only materialize the bounded tail of this rollout's completed games.
            positions = np.argwhere(completed)
            for t, lane in positions[-100:]:
                team_ids = d['ids'][t, lane]
                opponent = int(np.asarray(trajectory.opponent_assignment)[t, lane])
                infos = (candidates or {}).get(role, [])
                info = infos[opponent] if 0 <= opponent < len(infos) else {'source': 'uniform_legal'}
                records.append((int(t), role, int(lane), {
                    'completion_update': update, 'assignment_update': int(d['assignment_update'][t, lane]),
                    'learner_roster': int(team_ids[side]), 'opponent_roster': int(team_ids[1-side]),
                    'opponent_policy': info, 'opponent_mode': MODES[int(np.asarray(trajectory.opponent_deterministic_episode)[t, lane])],
                    'selection_probability': float(d['probability'][t, lane]) if team_ids[1-side] >= 0 else None,
                    'learner_score': float(np.asarray(trajectory.terminal_learner_score)[t, lane]),
                    'opponent_score': float(np.asarray(trajectory.terminal_opponent_score)[t, lane]),
                    'win_score': float(np.asarray(trajectory.terminal_learner_win_score)[t, lane]),
                }))
        cap = self.config['roster_pfsp_max_effective_games']
        scale = np.minimum(1., cap / np.maximum(self.evidence, 1e-30))
        self.score *= scale
        self.evidence *= scale
        for _, _, _, record in sorted(records, key=lambda r: r[:3])[-100:]:
            self.recent.append(record)

    def payload(self):
        return {'version': self.VERSION, 'config': self.config, 'league_reference': self.reference,
                'update': self.update, **{k: getattr(self, k).tolist() for k in ('score', 'evidence', 'games', 'wins', 'ties')},
                'intervals': {str(u): {k: v.tolist() for k, v in b.items()} for u, b in self.intervals.items()},
                'recent': list(self.recent)}

    def report(self):
        buckets = list(self.intervals.values())
        zero = np.zeros_like(self.score)
        actual = sum((b['actual'] for b in buckets), zero.copy())
        expected = sum((b['expected'] for b in buckets), zero.copy())
        learner = sum((b['learner'] for b in buckets), np.zeros(self.n))
        return {'version': self.VERSION, 'update': self.update,
                'published_at': datetime.now(timezone.utc).isoformat(),
                'league_reference': self.reference, 'config': self.config, 'teams': self.teams,
                'window_start': max(0, self.update - 99), 'window_end': self.update,
                'win_scores': self.estimates().tolist(), 'probabilities': self.probabilities().tolist(),
                'completed_games': self.games.tolist(), 'weighted_evidence': self.evidence.tolist(),
                'wins': self.wins.tolist(), 'ties': self.ties.tolist(),
                'actual_selections': actual.tolist(), 'expected_selections': expected.tolist(),
                'learner_selections': learner.tolist(), 'recent_games': list(reversed(self.recent))}

    def publish(self, checkpoint_dir):
        if not checkpoint_dir:
            return
        path = Path(checkpoint_dir).parent / 'roster_matchmaking.json'
        temp = path.with_suffix('.tmp')
        path.parent.mkdir(parents=True, exist_ok=True)
        temp.write_text(json.dumps(self.report(), allow_nan=False), encoding='utf-8')
        temp.replace(path)
