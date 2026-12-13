"""Equal-budget, selected-player possession rollouts. No search or live RNG use."""
from __future__ import annotations

import math

import numpy as np

from basketworld_jax.box_score import BOX_SCORE_FIELDS, EVENT_FIELDS, empty_box_score, record_event
from basketworld_jax.env.minimal import (
    build_action_masks_batch, build_policy_observation_batch_with_role_flag,
    build_policy_intent_context_batch_with_role_flag, step_batch_game_clock, step_batch_minimal,
)
from basketworld_jax.eval.mcts_regret_jax import _observation_kwargs
from basketworld_jax.eval.native import _adapt_policy_observation_to_spec
from basketworld_jax.models import run_actor_critic


class AnalysisCancelled(Exception):
    pass


def interval(values):
    """95% normal-approximation MC interval over independent rollout indices."""
    values = np.asarray(values, dtype=float)
    if not len(values):
        return None, None
    mean = float(values.mean())
    if len(values) < 2:
        return mean, None
    half = 1.959963984540054 * float(values.std(ddof=1)) / math.sqrt(len(values))
    return mean, [mean - half, mean + half]


def summarize(samples, actions, probabilities, reference, team_ids, selected_team):
    """Use common completed seed indices so means and paired differences agree."""
    by_action = {action: {r['index']: r for r in samples if r['action'] == action} for action in actions}
    common = set.intersection(*(set(rows) for rows in by_action.values()))
    common = sorted(i for i in common if all(by_action[a][i]['completed'] for a in actions))
    rows = []
    for action in actions:
        records = [by_action[action][i] for i in common]
        values = [r['value'] for r in records]
        differences = [by_action[action][i]['value'] - by_action[reference][i]['value'] for i in common]
        mean, ci = interval(values)
        critic_mean, critic_ci = interval([r['critic_estimate'] for r in records if r.get('critic_estimate') is not None])
        advantage, advantage_ci = interval(differences)
        box = []
        if records:
            means = np.mean([r['players'] for r in records], axis=0)
            scores = np.mean([r['scores'] for r in records], axis=0)
            unattributed = np.mean([r['unattributed_turnovers'] for r in records], axis=0)
            for team, ids in enumerate(team_ids):
                players = [{'player_id': pid, **dict(zip(BOX_SCORE_FIELDS, means[pid].tolist()))} for pid in ids]
                totals = {name: sum(p[name] for p in players) for name in BOX_SCORE_FIELDS}
                totals['pts'] = float(scores[team])
                totals['tov'] += float(unattributed[team])
                box.append({'team': team, 'players': players, 'totals': totals})
        rows.append({'action': action, 'policy_probability': float(probabilities[action]),
                     'reference': action == reference, 'mean': mean, 'ci': ci,
                     'critic_estimate': critic_mean, 'critic_ci': critic_ci,
                     'advantage': advantage, 'advantage_ci': advantage_ci, 'box_score': box,
                     'completed': sum(r['completed'] for r in by_action[action].values()),
                     'truncated': sum(not r['completed'] for r in by_action[action].values()),
                     'paired_count': len(common)})
    return sorted(rows, key=lambda r: -(r['mean'] if r['mean'] is not None else -math.inf))


class PossessionActionEvaluator:
    def __init__(self, *, static, config, state, models, deterministic, selected_player, jax, jnp, role_flags=(1., -1.)):
        self.jax, self.jnp = jax, jnp
        self.static, self.config, self.state = static, config, state
        self.models, self.deterministic = models, deterministic
        self.role_flags = role_flags
        self.selected_player = int(selected_player)
        self.team_ids = [list(map(int, np.asarray(ids))) for ids in (static.offense_ids, static.defense_ids)]
        self.selected_team = 0 if self.selected_player in self.team_ids[0] else 1
        for raw in models:
            if raw is None or not hasattr(raw, 'spec') or not hasattr(raw, 'params'):
                raise ValueError('Both teams need a loaded JAX policy for action comparison.')
            if bool(getattr(raw.spec, 'intent_selector_enabled', False)):
                raise ValueError('Action comparison does not yet support learned intent selectors.')
        mask = np.asarray(build_action_masks_batch(static, state, jnp))[0, self.selected_player]
        self.actions = [int(a) for a in np.flatnonzero(mask)]
        if not self.actions:
            raise ValueError('The selected player has no legal actions.')
        self.step = jax.jit(self._step)
        self.critic_step = jax.jit(self._critic_step)
        self.value_after_step = jax.jit(self._critic_target)
        self.root_policy = jax.jit(self._root_policy)
        self.root_policy_batch = jax.jit(jax.vmap(self._root_policy))
        self.root_raw_policy = jax.jit(self._root_raw_policy)

    def _team_inputs(self, state, team):
        jnp, raw = self.jnp, self.models[team]
        ids = jnp.asarray(self.team_ids[team], dtype=jnp.int32)
        role = jnp.where(state.offense_team == team, self.role_flags[0], self.role_flags[1])
        obs = build_policy_observation_batch_with_role_flag(self.static, state, role, jnp, **_observation_kwargs(raw.spec))
        obs = _adapt_policy_observation_to_spec(obs, self.static, raw.spec, jnp)
        context = build_policy_intent_context_batch_with_role_flag(self.static, state, role, jnp)
        mask = build_action_masks_batch(self.static, state, jnp)[:, ids]
        return obs, mask, context

    def _team(self, state, team, key, forced_action):
        jax, jnp, raw = self.jax, self.jnp, self.models[team]
        ids = jnp.asarray(self.team_ids[team], dtype=jnp.int32)
        obs, mask, context = self._team_inputs(state, team)
        forced = jnp.where(ids[None, :] == self.selected_player, forced_action, -1)
        if str(getattr(raw.spec, 'team_action_mode', 'independent')) == 'autoregressive':
            out = run_actor_critic(raw.params, obs, mask, raw.spec, key, jax, jnp,
                                   intent_context=context, ball_holder=state.ball_holder,
                                   controlled_player_ids=ids, forced_actions=forced,
                                   generate_deterministic_actions=self.deterministic[team])
            if self.deterministic[team]:
                return out['deterministic_actions'][0], out['deterministic_probs'][0]
            return out['sampled_actions'][0], out['probs'][0]
        out = raw._masked_runner(raw.params, obs, mask, context)
        actions = out['deterministic_actions'] if self.deterministic[team] else jax.random.categorical(key, out['masked_logits'], axis=-1)
        return jnp.where(forced >= 0, forced, actions)[0].astype(jnp.int32), out['probs'][0]

    def _root_policy(self, key):
        # A recorded, unforced decode context defines the displayed AR probabilities.
        _, probabilities = self._team(self.state, self.selected_team, key, -1)
        return probabilities[self.team_ids[self.selected_team].index(self.selected_player)]

    def _root_raw_policy(self, key):
        raw = self.models[self.selected_team]
        if str(getattr(raw.spec, 'team_action_mode', 'independent')) != 'autoregressive':
            return self._root_policy(key)
        ids = self.jnp.asarray(self.team_ids[self.selected_team], dtype=self.jnp.int32)
        role = self.jnp.where(self.state.offense_team == self.selected_team, self.role_flags[0], self.role_flags[1])
        obs = build_policy_observation_batch_with_role_flag(self.static, self.state, role, self.jnp, **_observation_kwargs(raw.spec))
        obs = _adapt_policy_observation_to_spec(obs, self.static, raw.spec, self.jnp)
        context = build_policy_intent_context_batch_with_role_flag(self.static, self.state, role, self.jnp)
        mask = build_action_masks_batch(self.static, self.state, self.jnp)[:, ids]
        return raw._player_first_runner(raw.params, obs, mask, context)[self.team_ids[self.selected_team].index(self.selected_player)]

    def _transition(self, states, keys, forced_actions):
        jax, jnp = self.jax, self.jnp
        def choose(state, key, forced):
            splits = jax.random.split(key, 4)
            batched = jax.tree_util.tree_map(lambda x: x[None], state)
            a, _ = self._team(batched, 0, splits[1], forced)
            b, _ = self._team(batched, 1, splits[2], forced)
            full = jnp.zeros((state.positions.shape[0],), dtype=jnp.int32)
            full = full.at[jnp.asarray(self.team_ids[0])].set(a).at[jnp.asarray(self.team_ids[1])].set(b)
            return full, splits[0], splits[3]
        actions, next_keys, env_keys = jax.vmap(choose)(states, keys, forced_actions)
        step = step_batch_game_clock if self.config.episode_end_mode == 'game_clock' else step_batch_minimal
        out = step(self.static, states, actions, env_keys, jax, jnp)
        return out, next_keys

    def _step(self, states, keys, forced_actions):
        out, next_keys = self._transition(states, keys, forced_actions)
        events = {field: getattr(out, field) for field in EVENT_FIELDS}
        truncated = out.truncated.astype(bool)
        ended = out.possession_ended.astype(bool) | out.done.astype(bool) | truncated
        return out.state, next_keys, ended, truncated, events, out.rewards, out.done

    def _critic_step(self, states, keys, forced_actions, gamma, reward_scale):
        out, _ = self._transition(states, keys, forced_actions)
        return self._critic_target(out.state, out.rewards, out.done, out.truncated, gamma, reward_scale)

    def _critic_target(self, state, rewards, done, truncated, gamma, reward_scale):
        team = self.selected_team
        raw = self.models[team]
        obs, mask, context = self._team_inputs(state, team)
        continuation = raw._masked_runner(raw.params, obs, mask, context)['values']
        # PPO bootstraps at game-clock time limits, but never after a true terminal.
        bootstrap = ~done.astype(bool) | (truncated.astype(bool) & (self.config.episode_end_mode == 'game_clock'))
        reward = self.jnp.sum(rewards[:, self.team_ids[team]], axis=1) * reward_scale
        return reward + gamma * self.jnp.where(bootstrap, continuation, 0.)

    def run(self, *, count, seed, cancel, progress, chunk_size=4, max_steps=256, analysis_mode='possession'):
        jax, jnp = self.jax, self.jnp
        base = jax.random.PRNGKey(seed)
        root_key = jax.random.fold_in(base, 0x7fffffff)
        raw_probabilities = np.asarray(self.root_raw_policy(root_key)).tolist()
        metadata = getattr(self.models[self.selected_team], 'metadata', {})
        gamma = metadata.get('trainer_config', {}).get('gamma')
        reward_scale = float(self.static.task_reward_scale) * float(metadata.get('last_metrics', {}).get('task_reward_scale', 1.0))
        if analysis_mode == 'critic':
            if gamma is None:
                raise ValueError('The selected checkpoint does not record its training discount (gamma).')
            return self._run_critic(count, base, raw_probabilities, cancel, progress, chunk_size, gamma, reward_scale)
        # Match the policy keys used on the first rollout step, without forcing
        # the selected player's action. Average over player orders and prior actions.
        sums = np.zeros(len(raw_probabilities), dtype=float)
        for offset in range(0, count, 16):
            indices = jnp.asarray(np.arange(offset, min(offset + 16, count)), dtype=jnp.uint32)
            keys = jax.vmap(lambda i: jax.random.split(jax.random.fold_in(base, i), 4)[1 + self.selected_team])(indices)
            sums += np.asarray(self.root_policy_batch(keys)).sum(axis=0)
        probabilities = (sums / count).tolist()
        reference = max(self.actions, key=lambda a: (probabilities[a], -a))
        samples = []
        start_scores = np.array([np.asarray(self.state.team_a_score)[0], np.asarray(self.state.team_b_score)[0]])
        n_players = self.state.positions.shape[1]
        for offset in range(0, count, chunk_size):
            if cancel.is_set():
                raise AnalysisCancelled()
            # Pad the final chunk to keep compilation shapes stable; discard padding.
            indices = np.repeat(np.arange(offset, offset + chunk_size), len(self.actions))
            candidates = np.tile(self.actions, chunk_size)
            size = len(candidates)
            states = jax.tree_util.tree_map(lambda x: jnp.repeat(x, size, axis=0), self.state)
            keys = jax.vmap(lambda i: jax.random.fold_in(base, i))(jnp.asarray(indices, dtype=jnp.uint32))
            active = np.ones(size, dtype=bool)
            truncated = np.zeros(size, dtype=bool)
            players = [[empty_box_score() for _ in range(n_players)] for _ in range(size)]
            turnovers = [[0, 0] for _ in range(size)]
            first_step_values = None
            for step_index in range(max_steps):
                if cancel.is_set():
                    raise AnalysisCancelled()
                prior_offense = np.asarray(states.offense_team)
                previous = states
                forced = jnp.asarray(candidates if step_index == 0 else np.full(size, -1), dtype=jnp.int32)
                updated, keys, ended, step_truncated, events, rewards, done = self.step(states, keys, forced)
                if step_index == 0 and gamma is not None:
                    first_step_values = np.asarray(self.value_after_step(updated, rewards, done, step_truncated, gamma, reward_scale))
                ended, step_truncated, events = jax.device_get((ended, step_truncated, events))
                truncated |= active & np.asarray(step_truncated)
                for row in np.flatnonzero(active):
                    event = {name: value[row].item() for name, value in events.items()}
                    record_event(players[row], turnovers[row], event, prior_offense_team=int(prior_offense[row]),
                                 attribution_seed=int(seed ^ int(indices[row])), step=step_index)
                keep = jnp.asarray(active)
                states = jax.tree_util.tree_map(lambda new, old: jnp.where(keep.reshape((size,) + (1,) * (new.ndim - 1)), new, old), updated, previous)
                active &= ~np.asarray(ended)
                if not active.any():
                    break
            scores = np.stack([np.asarray(states.team_a_score), np.asarray(states.team_b_score)], axis=-1) - start_scores
            for row, (index, action) in enumerate(zip(indices, candidates)):
                if index >= count:
                    continue
                difference = scores[row, self.selected_team] - scores[row, 1 - self.selected_team]
                samples.append({'index': int(index), 'action': int(action), 'completed': not bool(active[row] or truncated[row]),
                                'value': float(difference), 'scores': scores[row].tolist(),
                                'critic_estimate': float(first_step_values[row]) if first_step_values is not None else None,
                                'players': [[p[f] for f in BOX_SCORE_FIELDS] for p in players[row]],
                                'unattributed_turnovers': turnovers[row]})
            progress(min(count, offset + chunk_size) * len(self.actions), count * len(self.actions))
        rows = summarize(samples, self.actions, probabilities, reference, self.team_ids, self.selected_team)
        for row in rows:
            row['raw_probability'] = float(raw_probabilities[row['action']])
        return {'rows': rows, 'gamma': gamma, 'reward_scale': reward_scale,
                'policy_probability_method': 'mean_unforced_rollout_contexts',
                'samples': samples, 'box_score_fields': list(BOX_SCORE_FIELDS), 'reference_action': reference,
                'probabilities': probabilities, 'selected_team': self.selected_team, 'team_ids': self.team_ids,
                'interval_method': '95% normal approximation; paired differences; common completed seed indices',
                'root_policy_key': np.asarray(root_key).tolist(), 'max_steps': max_steps}

    def _run_critic(self, count, base, probabilities, cancel, progress, chunk_size, gamma, reward_scale):
        jax, jnp = self.jax, self.jnp
        samples = []
        estimates = []
        candidates = np.tile(self.actions, chunk_size)
        states = jax.tree_util.tree_map(lambda x: jnp.repeat(x, len(candidates), axis=0), self.state)
        for offset in range(0, count, chunk_size):
            if cancel.is_set():
                raise AnalysisCancelled()
            indices = np.repeat(np.arange(offset, offset + chunk_size), len(self.actions))
            keys = jax.vmap(lambda i: jax.random.fold_in(base, i))(jnp.asarray(indices, dtype=jnp.uint32))
            batch = np.asarray(self.critic_step(states, keys, jnp.asarray(candidates), gamma, reward_scale))
            valid = indices < count
            estimates.append(batch[valid].reshape(-1, len(self.actions)))
            samples.extend({'index': int(i), 'action': int(a), 'critic_estimate': float(v)}
                           for i, a, v in zip(indices[valid], candidates[valid], batch[valid]))
            progress(len(samples), count * len(self.actions))
        rows = []
        for action, values in zip(self.actions, np.concatenate(estimates).T):
            mean, ci = interval(values)
            rows.append({'action': action, 'raw_probability': probabilities[action],
                         'critic_estimate': mean, 'ci': ci})
        return {'analysis_mode': 'critic', 'rows': rows, 'samples': samples, 'selected_team': self.selected_team,
                'gamma': gamma, 'reward_scale': reward_scale}
