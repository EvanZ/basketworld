from types import SimpleNamespace
import json
import numpy as np
import pytest
from basketworld_jax.leagues import generate_league, snapshot_digest
from basketworld_jax.train.roster_pfsp import RosterPFSP, DEFAULTS, config_values


def league(size=3, count=4):
    s = generate_league(name='PFSP test', team_count=count, team_size=size, seed=89)
    s['version'] = 1
    s['sha256'] = snapshot_digest(s)
    return s


def matcher(s=None, **overrides):
    return RosterPFSP(s or league(), {**DEFAULTS, 'roster_matchmaking':'pfsp', **overrides})


def trajectory(ids, scores, *, modes=None, truncated=None, assigned=None):
    ids = np.asarray(ids, dtype=int)[None]
    shape = ids.shape[:2]
    scores = np.asarray(scores)[None]
    return SimpleNamespace(roster_diagnostics={
        'ids': ids, 'probability': np.full(shape,.25), 'assignment_update':np.zeros(shape),
        'assigned':np.zeros(shape,bool) if assigned is None else np.asarray(assigned)[None],
        'next_ids':ids, 'next_mode':np.zeros(shape,int)},
        dones=np.ones(shape,bool), active_mask=np.ones(shape),
        truncated=np.zeros(shape,bool) if truncated is None else np.asarray(truncated)[None],
        opponent_deterministic_episode=np.zeros(shape) if modes is None else np.asarray(modes)[None],
        terminal_learner_win_score=scores, opponent_assignment=np.zeros(shape,int),
        terminal_learner_score=scores*10, terminal_opponent_score=(1-scores)*10)


def test_prior_decay_modes_cap_and_restore(tmp_path):
    s=league(); m=matcher(s)
    np.testing.assert_allclose(m.probabilities(), .25)
    m.observe_rollouts({'offense':trajectory([[0,1],[0,1],[0,2]], [1,.5,0], modes=[0,0,1])},m.probabilities(),update=1)
    assert m.games[0,0,1]==2 and m.games[1,0,2]==1
    assert m.estimates()[0,0,1]==2.5/4
    m.advance(501)
    assert m.evidence[0,0,1]==1 and m.score[0,0,1]==.75
    m.observe_rollouts({'offense':trajectory([[0,1]]*400,[1]*400)},m.probabilities(),update=501)
    assert m.evidence[0,0,1]==256 and m.games[0,0,1]==402
    restored=RosterPFSP(s,m.config,json.loads(json.dumps(m.payload())))
    np.testing.assert_array_equal(m.probabilities(),restored.probabilities())
    assert len(m.recent)==100
    m.publish(tmp_path/'checkpoints')
    report=json.loads((tmp_path/'roster_matchmaking.json').read_text())
    assert report['completed_games'][0][0][1]==402
    assert report['weighted_evidence'][0][0][1]==256
    bad=m.payload();bad['evidence'][0][0][1]=-1
    with pytest.raises(ValueError):RosterPFSP(s,m.config,bad)


def test_probabilities_and_assignment_time_expectations():
    m=matcher();m.score[0,0]=[0,4,8,4];m.evidence[0,0]=8
    # Posterior probabilities .1, .5, .9, .5, with competitive weights .09,.25,.09,.25.
    np.testing.assert_allclose(m.probabilities()[0,0],.9*np.array([.09,.25,.09,.25])/.68+.1/4)
    p=m.probabilities();m.assignments([[0,1]]*10,[0]*10,p,update=1,learner_side=0)
    m.score[0,0]=[8,0,4,0];q=m.probabilities()
    m.assignments([[0,2]]*10,[0]*10,q,update=2,learner_side=0)
    m.advance(100);r=m.report()
    np.testing.assert_allclose(r['expected_selections'][0][0],10*p[0,0]+10*q[0,0])
    assert r['actual_selections'][0][0]==[0,10,10,0]
    m.advance(101);assert m.report()['actual_selections'][0][0]==[0,0,10,0]


def test_stable_side_truncation_fresh_and_pooled_checkpoints():
    m=matcher()
    t=trajectory([[1,0],[2,0],[-1,0],[3,0]],[1,0,.5,0],truncated=[False,True,False,False])
    m.observe_rollouts({'defense':t},m.probabilities(),update=1,candidates={'defense':[{'update_index':50}]})
    assert m.games[0,0,1]==1 and m.games[0,0,2]==0 and m.games.sum()==2
    assert len(m.recent)==3 and m.recent[0]['learner_roster']==0
    m.observe_rollouts({'defense':trajectory([[1,0]],[0])},m.probabilities(),update=2,candidates={'defense':[{'update_index':500}]})
    assert m.games[0,0,1]==2 and m.recent[-1]['opponent_policy']['update_index']==500
    assert m.wins[0,0,1]==1


@pytest.mark.parametrize('size',[3,4,5])
def test_compiled_sampler_exact_skills_modes_and_source_mix(size):
    import jax
    import jax.numpy as jnp
    from basketworld_jax.config import JaxEnvironmentConfig
    from basketworld_jax.env.minimal import build_kernel_static_from_config, reset_batch_minimal, replace_done_states
    from basketworld_jax.roster_sampling import compile_league, SKILLS, evaluation_static
    s=league(size);pool=compile_league(s,jnp)
    static=build_kernel_static_from_config(JaxEnvironmentConfig(players=size,enable_multi_possession=True),xp=jnp)
    probs=np.zeros((2,4,4),np.float32);probs[0,:,1]=1;probs[1,:,2]=1
    static=static._replace(league_pool=pool,league_team_probability=jnp.array(.9),roster_pfsp_probabilities=jnp.array(probs),roster_update=jnp.array(7))
    modes=jnp.arange(2048)%2
    reset=jax.jit(lambda keys,prev=None:reset_batch_minimal(static,keys,jax,jnp,roster_state=prev,opponent_modes=modes))
    keys=jax.random.split(jax.random.PRNGKey(9),2048);state=reset(keys)
    ids=np.asarray(state.roster_ids);both=(ids>=0).all(axis=1)
    np.testing.assert_array_equal(ids[both,1],np.where(np.asarray(modes)[both],2,1))
    np.testing.assert_allclose(np.asarray(state.roster_counts).mean(axis=0),[.81,.18,.01],atol=.025)
    np.testing.assert_allclose(np.bincount(ids[ids[:,0]>=0,0],minlength=4)/(ids[:,0]>=0).sum(),.25,atol=.035)
    for i,d in enumerate(SKILLS):
        values=np.asarray(getattr(state,d.runtime_field)).reshape(2048,2,size)
        np.testing.assert_array_equal(values[ids>=0],np.asarray(pool.skills)[ids[ids>=0],:,i])
    again=reset(keys,state);resumed=reset(jax.random.split(jax.random.PRNGKey(99),2048),state)
    np.testing.assert_array_equal(again.roster_ids,resumed.roster_ids)
    np.testing.assert_array_equal(again.roster_rng,resumed.roster_rng)
    mask=jnp.arange(2048)%3==0;kept=replace_done_states(state,again,mask,jnp)
    np.testing.assert_array_equal(kept.roster_ids[~mask],state.roster_ids[~mask])
    assert evaluation_static(static,jnp).roster_pfsp_probabilities is None
    # Reverse stable learner side, including mirrored rosters.
    reverse=static._replace(training_player_mask=1-static.training_player_mask)
    reverse_state=jax.jit(lambda keys:reset_batch_minimal(reverse,keys,jax,jnp,opponent_modes=modes))(keys)
    ids=np.asarray(reverse_state.roster_ids);both=(ids>=0).all(axis=1)
    np.testing.assert_array_equal(ids[both,0],np.where(np.asarray(modes)[both],2,1))
    assert np.any(both & (ids[:,0]==ids[:,1]))
    if size == 3:
        target = np.array([.05, .15, .3, .5], dtype=np.float32)
        weighted = static._replace(roster_pfsp_probabilities=jnp.broadcast_to(jnp.asarray(target), (2,4,4)))
        sampled = jax.jit(lambda k: reset_batch_minimal(weighted,k,jax,jnp,opponent_modes=modes))(keys)
        ids = np.asarray(sampled.roster_ids); both = (ids >= 0).all(axis=1)
        np.testing.assert_allclose(np.bincount(ids[both,1], minlength=4)/both.sum(), target, atol=.03)


@pytest.mark.parametrize('key,value',[('roster_pfsp_epsilon',-1),('roster_pfsp_epsilon',float('nan')),('roster_pfsp_half_life_updates',0),('roster_pfsp_max_effective_games',float('inf'))])
def test_invalid_config(key,value):
    with pytest.raises(ValueError):config_values({key:value})


def test_zero_total_competitive_weights_fall_back_to_uniform():
    m = matcher()
    m.estimates = lambda: np.zeros((2,4,4))
    np.testing.assert_allclose(m.probabilities(), .25)


@pytest.mark.parametrize('diagnostics_enabled', [False, True])
def test_rollout_concatenation_supports_optional_diagnostics(diagnostics_enabled):
    from collections import namedtuple
    import jax.numpy as jnp
    from basketworld_jax.train.runtime import _concatenate_namedtuple_batch
    Row = namedtuple('Row', 'values diagnostics')
    values = jnp.ones((3, 2))
    diagnostics = {'ids': jnp.ones((3, 2, 2), dtype=jnp.int32)} if diagnostics_enabled else None
    result = _concatenate_namedtuple_batch([Row(values, diagnostics)] * 2, jnp, axis=1)
    assert result.values.shape == (3, 4)
    if diagnostics_enabled:
        assert result.diagnostics['ids'].shape == (3, 4, 2)
    else:
        assert result.diagnostics is None


@pytest.mark.parametrize("exponent", [1.0, 4.0])
def test_roster_exponent_formula_and_restore(exponent):
    s = league()
    m = matcher(s, roster_pfsp_exponent=exponent)
    m.score[0, 0] = [0, 4, 8, 4]
    m.evidence[0, 0] = 8
    weights = np.array([.09, .25, .09, .25]) ** exponent
    np.testing.assert_allclose(m.probabilities()[0, 0], .9 * weights/weights.sum() + .1/4)
    restored = RosterPFSP(s, m.config, m.payload())
    np.testing.assert_array_equal(restored.probabilities(), m.probabilities())
    assert restored.report()['config']['roster_pfsp_exponent'] == exponent


def test_legacy_roster_payload_defaults_exponent_but_rejects_change():
    s = league(); m = matcher(s)
    payload = json.loads(json.dumps(m.payload()))
    del payload['config']['roster_pfsp_exponent']
    restored = RosterPFSP(s, m.config, payload)
    np.testing.assert_array_equal(restored.probabilities(), m.probabilities())
    with pytest.raises(ValueError, match='contract mismatch'):
        RosterPFSP(s, {**m.config, 'roster_pfsp_exponent': 4}, payload)
