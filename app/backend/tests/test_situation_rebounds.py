import numpy as np
import pytest
from app.backend.situation_rebounds import situation_rebound_probabilities
from app.backend.tests.test_jax_dev_runtime import _make_runtime
from basketworld_jax.env.minimal import build_shot_profile_batch,build_rebound_observation_features_batch

@pytest.fixture(scope='module')
def runtime():
 r=_make_runtime(env_params={'enable_multi_possession':True,'episode_end_mode':'game_clock','game_clock_seconds':300})
 raw=r.jnp.broadcast_to(r.jnp.arange(1,r.static.cell_coords.shape[0]+1,dtype=r.jnp.float32),r.static.rebound_target_probs.shape)
 r.static=r.static._replace(enable_rebounds=r.jnp.asarray(True),rebound_target_probs=raw/raw.sum(axis=-1,keepdims=True))
 return r

@pytest.mark.parametrize('local',[0,1])
def test_matches_kernel_and_integrates_all_targets(runtime,local):
 r=runtime;r.reset(seed=27)
 original=r.static
 try:
  r.static=r.static._replace(rebound_contest_mode=r.jnp.asarray(local),rebound_obs_top_n_targets=r.jnp.asarray(0),rebound_target_uniform_mix=r.jnp.asarray(.2),rebound_target_temperature=r.jnp.asarray(.7))
  state_before=r.capture_snapshot();result=situation_rebound_probabilities(r)
  profile=build_shot_profile_batch(r.static,r.state,r.jnp)
  f=build_rebound_observation_features_batch(r.static,r.state,profile,r.jnp,include_win_prob_features=True)
  np.testing.assert_allclose(list(result['player_probs'].values()),np.asarray(f['win_prob'])[0],atol=2e-6)
  assert sum(result['player_probs'].values())==pytest.approx(1)
  assert result['orb_probability']+result['drb_probability']==pytest.approx(1)
  r.static=r.static._replace(rebound_obs_top_n_targets=r.jnp.asarray(1))
  assert situation_rebound_probabilities(r)==result
  for name in r.state._fields:np.testing.assert_array_equal(getattr(r.state,name),getattr(state_before['state'],name))
  # Changing who attacks changes ORB/DRB interpretation; all players remain represented.
  r.state=r.state._replace(offense_team=1-r.state.offense_team,ball_holder=r.jnp.asarray([int(r.static.defense_ids[0])]))
  flipped=situation_rebound_probabilities(r)
  assert flipped['offense_team']=='team_b'
  assert flipped['orb_probability']==pytest.approx(sum(flipped['player_probs'][str(i)] for i in r._active_team_ids(offense=True)))
 finally:r.static=original

def test_disabled_and_position_response(runtime):
 r=runtime;r.reset(seed=27);s=r.static
 try:
  a=situation_rebound_probabilities(r)
  r.state=r.state._replace(positions=r.state.positions.at[:,[0,3],:].set(r.state.positions[:,[3,0],:]))
  b=situation_rebound_probabilities(r)
  assert a['player_probs']!=b['player_probs']
  r.static=s._replace(enable_rebounds=r.jnp.asarray(False))
  assert not situation_rebound_probabilities(r)['available']
 finally:r.static=s
