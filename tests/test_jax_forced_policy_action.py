from dataclasses import replace
import numpy as np
import pytest
from basketworld_jax.models import actor_critic as ac


def test_ar_intervention_changes_later_teammate_conditioning(monkeypatch):
    jax = pytest.importorskip('jax'); jnp = jax.numpy
    spec = ac.ActorCriticSpec(3, 2, 3, 6, (), team_action_mode='autoregressive',
                             offense_action_order='canonical', defense_action_order='canonical')
    def forward(params, obs, spec, jnp, *, teacher_actions=None, **kwargs):
        # Player 1 copies player 0's action. A post-hoc override would fail.
        actions = teacher_actions if teacher_actions is not None else jnp.zeros((1,2), dtype=jnp.int32)
        logits = jnp.stack([jnp.array([8., 0., 0.])[None], jax.nn.one_hot(actions[:,0], 3) * 8.], axis=1)
        return {'flat_policy_logits': logits.reshape(1,6)}
    monkeypatch.setattr(ac, 'actor_critic_forward', forward)
    args = ({}, jnp.ones((1,3)), jnp.ones((1,2,3)), spec, jax.random.PRNGKey(1), jax, jnp)
    normal = ac.run_actor_critic(*args)
    forced = ac.run_actor_critic(*args, forced_actions=jnp.array([[2,-1]]))
    np.testing.assert_array_equal(normal['deterministic_actions'], [[0,0]])
    np.testing.assert_array_equal(forced['deterministic_actions'], [[2,2]])
    sampled = ac.run_actor_critic(*args, forced_actions=jnp.array([[2,-1]]), generate_deterministic_actions=False)
    np.testing.assert_array_equal(sampled['sampled_actions'], [[2,2]])
    # An all-negative intervention must leave both sampled and greedy decoding intact.
    untouched = ac.run_actor_critic(*args, forced_actions=jnp.full((1,2), -1))
    np.testing.assert_array_equal(untouched['sampled_actions'], normal['sampled_actions'])
    np.testing.assert_array_equal(untouched['deterministic_actions'], normal['deterministic_actions'])


def test_real_autoregressive_network_preserves_unforced_decode():
    from basketworld_jax.config import JaxEnvironmentConfig
    from basketworld_jax.env.minimal import (build_kernel_static_from_config, reset_batch_minimal,
        build_policy_observation_batch_with_role_flag, build_action_masks_batch, token_observation_dims)
    from basketworld_jax.eval.situation_actions import PossessionActionEvaluator
    from basketworld_jax.eval.mcts_regret_jax import _observation_kwargs
    from types import SimpleNamespace
    jax = pytest.importorskip('jax'); jnp = jax.numpy
    config = JaxEnvironmentConfig(players=3, grid_size=9, enable_multi_possession=True)
    static = build_kernel_static_from_config(config, jnp)
    state = reset_batch_minimal(static, jax.random.split(jax.random.PRNGKey(7), 1), jax, jnp)
    obs = build_policy_observation_batch_with_role_flag(static, state, 1., jnp, model_type='attention', multi_possession_features=True)
    mask = build_action_masks_batch(static, state, jnp)[:, static.offense_ids]
    token_dim, global_dim = token_observation_dims(multi_possession_features=True)
    spec = ac.build_actor_critic_spec(np.asarray(obs), np.asarray(mask), (), model_type='attention',
         multi_possession_features=True, observation_schema_version=4,
         token_player_count=6, token_dim=token_dim, global_dim=global_dim,
         attention_embed_dim=8, attention_num_heads=2, attention_token_mlp_dim=8,
         team_action_mode='autoregressive', offense_action_order='ball_handler_last', defense_action_order='random')
    raw = SimpleNamespace(params=ac.init_actor_critic_params(jax,jnp,spec,seed=9), spec=spec)
    evaluator = PossessionActionEvaluator(static=static,config=config,state=state,models=[raw,raw],
        deterministic=[False,True],selected_player=0,jax=jax,jnp=jnp)
    key = jax.random.PRNGKey(11)
    context = __import__('basketworld_jax.env.minimal',fromlist=['build_policy_intent_context_batch_with_role_flag']).build_policy_intent_context_batch_with_role_flag(static,state,1.,jnp)
    expected = ac.run_actor_critic(raw.params,obs,mask,spec,key,jax,jnp,intent_context=context,
        ball_holder=state.ball_holder,controlled_player_ids=static.offense_ids,generate_deterministic_actions=False)
    actual_actions, actual_probs = jax.jit(lambda: evaluator._team(state,0,key,-1))()
    np.testing.assert_array_equal(actual_actions, expected['sampled_actions'][0])
    np.testing.assert_allclose(actual_probs, expected['probs'][0], atol=1e-6)
    # Court values put each player first, independently of the sampled order.
    from basketworld_jax.inference.policy import JAXInferenceModel
    runner = JAXInferenceModel._build_player_first_runner(SimpleNamespace(jax=jax, jnp=jnp, spec=spec))
    player_first = np.asarray(runner(raw.params, obs, mask, context))
    for player in range(3):
        order = jnp.asarray([[(player + i) % 3 for i in range(3)]])
        direct = ac.run_actor_critic(raw.params, obs, mask, spec, key, jax, jnp,
            intent_context=context, ball_holder=state.ball_holder,
            controlled_player_ids=static.offense_ids, action_order=order,
            generate_deterministic_actions=False)
        np.testing.assert_allclose(player_first[player], np.asarray(direct['probs'][0, player]), atol=1e-6)
    forced_actions,_ = jax.jit(lambda: evaluator._team(state,0,key,evaluator.actions[-1]))()
    assert int(forced_actions[0]) == evaluator.actions[-1]
