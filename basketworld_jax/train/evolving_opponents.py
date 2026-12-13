"""Independent PPO state for branches in the bounded game-pinned opponent cache."""
from collections import defaultdict

import numpy as np


def validate_evolving_config(values):
    get = values.get if isinstance(values, dict) else lambda k, d=None: getattr(values, k, d)
    if not get('train_opponents', False):
        return
    if not get('enable_multi_possession', False) or get('disable_opponent_pool', False):
        raise ValueError('Train opponents too requires multi-possession games and an enabled pool.')
    if int(get('opponent_snapshot_every_updates', 0)) <= 0 or int(get('opponent_pool_size', 0)) < 2:
        raise ValueError('Train opponents too requires positive snapshot cadence and pool size >= 2.')
    incompatible = ('deterministic_opponent', 'grouped_opponent_sampling',
                    'start_fixed_opponent_branch', 'frozen_opponent_checkpoint',
                    'frozen_opponent_run_id', 'continue_run_id', 'intent_selector_enabled', 'enable_intent_learning')
    conflicts = [k for k in incompatible if get(k, False)]
    conflicts += [k for k in ('opponent_deterministic_episode_prob',
        'opponent_deterministic_episode_prob_start', 'opponent_deterministic_episode_prob_end')
        if float(get(k, 0) or 0) != 0]
    if conflicts:
        raise ValueError('Train opponents too requires sampled game-pinned policies. Disable: ' + ', '.join(conflicts))


def opponent_rollout(rollout, scale):
    training = dict(rollout.trajectory.opponent_training)
    training['rewards'] = training['rewards'] * scale
    return rollout._replace(
        trajectory=rollout.trajectory._replace(**training, opponent_training=None),
        bootstrap_values=rollout.opponent_bootstrap_values,
        opponent_bootstrap_values=None)


def _build_shared_batch(rollouts, trainer_config):
    """Compute the two banks' returns in a single compiled call."""
    import jax
    import jax.numpy as jnp
    from basketworld_jax.train.types import build_ppo_batch, concatenate_ppo_batches

    return concatenate_ppo_batches(
        [build_ppo_batch(rollout, trainer_config, jax, jnp) for rollout in rollouts], jnp
    )


def _prepare_opponent_batch(batch, indices, count):
    """Gather one branch across both banks and exclude padded rows from every loss."""
    import jax
    import jax.numpy as jnp

    batch = jax.tree.map(lambda field: field[indices], batch)
    valid = jnp.arange(indices.size) < count
    masks = {}
    for name in (
        "active_mask", "loss_weights", "rebound_aux_mask", "rebound_positioning_mask",
        "rebound_counterfactual_mask", "intent_active_mask",
    ):
        mask = getattr(batch, name)
        masks[name] = mask * valid.reshape((indices.size,) + (1,) * (mask.ndim - 1))
    batch = batch._replace(**masks)

    def normalize(values, mask):
        denominator = jnp.maximum(jnp.sum(mask), 1.0)
        mean = jnp.sum(values * mask) / denominator
        variance = jnp.sum(jnp.square(values - mean) * mask) / denominator
        return jnp.where(mask > 0, (values - mean) / jnp.sqrt(jnp.maximum(variance, 1e-8)), 0.0)

    task = normalize(batch.returns - batch.old_values, batch.active_mask)
    rebound = normalize(batch.rebound_aux_targets - batch.rebound_values, batch.rebound_aux_mask)
    raw = batch.rebound_counterfactual_raw_advantages
    mask = batch.rebound_counterfactual_mask
    mean_square = jnp.sum(jnp.square(raw) * mask) / jnp.maximum(jnp.sum(mask), 1.0)
    return batch._replace(
        advantages=task, task_advantages=task, rebound_advantages=rebound,
        rebound_counterfactual_advantages=jnp.where(mask > 0, raw / jnp.sqrt(jnp.maximum(mean_square, 1e-8)), 0.0),
        loss_denominator=jnp.full_like(batch.loss_denominator, count),
    )


class EvolvingOpponents:
    def __init__(self, cache, opt_state, key, *, jax, jnp, restore=None):
        self.cache, self.jax, self.jnp = cache, jax, jnp
        self._shared_batch = jax.jit(_build_shared_batch, static_argnums=(1,))
        self._prepare_batch = jax.jit(_prepare_opponent_batch)
        self.states = {}
        self.pending = None
        self.retired = []
        self.key = key
        if restore is not None:
            if restore.get('version') != 1:
                raise ValueError('Invalid evolving opponent recovery version.')
            from basketworld_jax.train.main import _restore_like_template
            self.key = jnp.asarray(restore['key'])
            self.retired = list(restore['retired'])
            def restore_optimizer(saved):
                if saved is None or len(jax.tree.leaves(saved)) != len(jax.tree.leaves(opt_state)):
                    raise ValueError('Incomplete evolving opponent optimizer state.')
                restored = _restore_like_template(saved, opt_state)
                for value, template in zip(jax.tree.leaves(restored), jax.tree.leaves(opt_state), strict=True):
                    if np.shape(value) != np.shape(template) or not np.isfinite(np.asarray(value)).all():
                        raise ValueError('Invalid evolving opponent optimizer tensors.')
                return jax.device_put(restored)
            self.pending = restore['pending']
            if (self.pending is None) != (cache.pending_params is None):
                raise ValueError('Incomplete pending evolving admission.')
            if self.pending is not None:
                self.pending = restore_optimizer(self.pending)
            for saved in restore['branches']:
                entry = dict(saved)
                entry['opt_state'] = restore_optimizer(entry['opt_state'])
                entry['key'] = jnp.asarray(entry['key'])
                self.states[entry['identity']] = entry
            if set(self.states) != {c['info']['pfsp_id'] for c in cache.candidates}:
                raise ValueError('Evolving pool identities do not match recovery state.')
        else:
            for candidate in cache.candidates:
                self.admit(candidate['info'], opt_state)

    def admit(self, info, opt_state):
        identity = info['pfsp_id']
        self.states[identity] = dict(identity=identity, source_update=info['update_index'],
            opt_state=opt_state, key=self.jax.random.fold_in(self.key, int(info['update_index'])),
            version=0, games=0, wins=0, training_steps=0,
            learning_updates=0, last_trained_at=None)

    def observe(self, rollouts):
        for rollout in rollouts.values():
            trace = rollout.trajectory
            done = (np.asarray(trace.dones).astype(bool) & (np.asarray(trace.active_mask) > 0)
                    & ~(np.asarray(trace.truncated) > 0))
            assignments = np.asarray(trace.opponent_assignment)
            scores = np.asarray(trace.terminal_learner_win_score)
            for slot, candidate in enumerate(self.cache.candidates):
                selected = done & (assignments == slot)
                entry = self.states[candidate['info']['pfsp_id']]
                entry['games'] += int(selected.sum())
                entry['wins'] += int((selected & (scores < .5)).sum())

    def train(self, rollouts, trainer_config, update_runner, entropy, update, scale):
        jax, jnp = self.jax, self.jnp
        converted = [opponent_rollout(r, scale) for r in rollouts.values()]
        entries = [self.states[c["info"]["pfsp_id"]] for c in self.cache.candidates]
        slots = np.concatenate([np.asarray(r.trajectory.opponent_assignment).ravel() for r in converted])
        active = np.concatenate([np.asarray(r.trajectory.active_mask).ravel() for r in converted]) > 0
        versions = np.concatenate([np.asarray(r.trajectory.opponent_behavior_version).ravel() for r in converted])
        # Slot -1 denotes a legal-random opponent and has no trainable policy.
        assigned = active & (slots >= 0)
        active_slots = slots[assigned]
        if np.any(slots[active] < -1) or np.any(active_slots >= len(entries)):
            raise ValueError("Invalid opponent assignment in active PPO samples.")
        if np.any(versions[assigned] != np.asarray([e["version"] for e in entries])[active_slots]):
            raise ValueError("Opponent PPO samples do not match the current behavior version.")

        # Compute temporal returns before separating any games or policies.
        batch = self._shared_batch(tuple(converted), trainer_config)
        eligible = np.flatnonzero((np.asarray(batch.active_mask) > 0) & assigned)
        ordered = eligible[np.argsort(slots[eligible], kind="stable")]
        counts = np.bincount(slots[ordered], minlength=len(entries))
        groups = defaultdict(list)
        offset = 0
        unit = max(1, trainer_config.ppo_minibatches)
        for slot in np.flatnonzero(counts):
            count = int(counts[slot])
            indices = ordered[offset:offset + count]
            offset += count
            minibatch_rows = (count + unit - 1) // unit
            size = unit * (1 << (minibatch_rows - 1).bit_length())
            padded = np.pad(indices.astype(np.int32), (0, size - count), mode="edge")
            own_batch = self._prepare_batch(batch, jnp.asarray(padded), count)
            next_key, update_key = jax.random.split(entries[slot]["key"])
            inputs = (self.cache.candidates[slot]["params"], entries[slot]["opt_state"], own_batch, update_key)
            groups[size].append((slot, next_key, inputs))

        for group in groups.values():
            for start in range(0, len(group), 4):
                members = group[start:start + 4]
                results = update_runner(tuple(inputs for _, _, inputs in members), entropy)
                for (slot, next_key, _), (params, opt_state) in zip(members, results, strict=True):
                    self.cache.candidates[slot]["params"] = params
                    self.cache.bank = self.cache._write(self.cache.bank, params, jnp.asarray(slot))
                    entry = entries[slot]
                    entry.update(key=next_key, opt_state=opt_state, last_trained_at=int(update))
                    entry["version"] += 1
                    entry["training_steps"] += int(counts[slot])
                    entry["learning_updates"] += 1
        jax.block_until_ready(self.cache.bank)

    def advance(self, *, update, assignments, params, opt_state):
        # U0 is already seeded; subsequent branches start at the configured interval.
        capture = update > 0 and update % self.cache.interval == 0
        if capture:
            self.pending = opt_state
        event = self.cache.advance(update=update, assignments=assignments,
                                   snapshot_params=params if capture else None)
        if event:
            if event['evicted']:
                old = self.states.pop(event['evicted'])
                self.retired.append({k: v for k, v in old.items() if k not in {'opt_state', 'key'}})
            self.admit(self.cache.candidates[event['slot']]['info'], self.pending)
            self.pending = None
        return event

    def rows(self):
        result = []
        for candidate in self.cache.candidates:
            info = candidate['info']
            row = {k: v for k, v in self.states[info['pfsp_id']].items() if k not in {'opt_state', 'key'}}
            row['name'] = f"ckpt{row['source_update']}"
            row['win_pct'] = 100 * row['wins'] / row['games'] if row['games'] else None
            row['retiring'] = bool(info.get('cache_retiring'))
            result.append(row)
        return result

    def payload(self):
        return dict(version=1, branches=list(self.states.values()), pending=self.pending,
                    retired=self.retired, key=self.key)
