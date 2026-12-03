"""Bounded real PPO/checkpoint exercise, CPU only and no MLflow."""
import json
import numpy as np
from tests.test_jax_roster_pfsp import league


def test_real_training_resume_and_runtime_report(tmp_path):
    from basketworld_jax.train.main import parse_args, run_training_loop
    from basketworld_jax.checkpoints import load_checkpoint
    s=league(); path=tmp_path/'league.json';path.write_text(json.dumps(s))
    common=['--run-train-loop','--enable-multi-possession','--players','3',
        '--roster-source','league','--league-snapshot-path',str(path),'--league-team-probability','1',
        '--roster-matchmaking','pfsp','--opponent-pool-sampling','pfsp',
        '--opponent-snapshot-every-updates','2','--opponent-pool-size','2',
        '--multi-possession-limit','2','--multi-possession-overtime-round-cap','0',
        '--shot-clock','1','--min-shot-clock','1','--check-setup-steps','0',
        '--kernel-batch-size','2','--rollout-horizon','16','--policy-hidden-dims','8',
        '--policy-update-epochs','1','--ppo-minibatches','1','--checkpoint-every-updates','0',
        '--log-every-updates','1','--eval-every-updates','0','--eval-deploy-every-updates','0',
        '--eval-deploy-batches','0','--no-progress']
    directory=tmp_path/'checkpoints'
    result=run_training_loop(parse_args([*common,'--checkpoint-dir',str(directory),'--num-updates','3']))
    assert np.isfinite(result['final_metrics']['total_loss'])
    saved=load_checkpoint(directory/'latest');p=saved['opponent_pool_state']['roster_pfsp_state']
    assert np.asarray(p['games']).sum()>0
    for state in saved['current_state'].values():
        assert state['roster_selection_probability'].shape==(2,)
    report=json.loads((tmp_path/'roster_matchmaking.json').read_text())
    assert report['update']==3 and report['recent_games']
    assert all(g['assignment_update']<=g['completion_update'] for g in report['recent_games'])
    assert all(g['opponent_policy'].get('source') for g in report['recent_games'])
    # Two independent resumes must continue identically from saved skills, RNG and estimates.
    resumed=[]
    for suffix in ('a','b'):
        dest=tmp_path/suffix/'checkpoints'
        run_training_loop(parse_args([*common,'--resume-checkpoint',str(directory/'latest'),'--checkpoint-dir',str(dest),'--num-updates','4']))
        resumed.append(load_checkpoint(dest/'latest'))
    a,b=resumed
    pa=a['opponent_pool_state']['roster_pfsp_state'];pb=b['opponent_pool_state']['roster_pfsp_state']
    assert pa==pb
    assert np.asarray(pa['games']).sum()>=np.asarray(p['games']).sum()
    for role in ('offense','defense'):
        for key in ('roster_ids','roster_rng','roster_selection_probability','roster_assignment_update'):
            np.testing.assert_array_equal(a['current_state'][role][key],b['current_state'][role][key])
