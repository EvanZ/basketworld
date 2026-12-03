from types import SimpleNamespace

from app.backend.jax_dev_runtime import JaxDevRuntime
from basketworld_jax.config.environment import JaxEnvironmentConfig


def test_cosmetic_metadata_uses_checkpoint_distributions_and_rule_flags():
    config = JaxEnvironmentConfig(
        rebound_skill_std=1.25, ball_handling_skill_mean=0.5,
        ball_handling_skill_std=0.75, rim_protection_enabled=True,
        rim_protection_beta_alpha=2.0, rim_protection_beta_beta=5.0,
    )
    values = JaxDevRuntime._appearance_skill_distributions(SimpleNamespace(environment_config=config))
    assert values['rebound'] == {'type': 'normal', 'mean': 0.0, 'std': 1.25, 'enabled': True}
    assert values['ball_handling'] == {'type': 'normal', 'mean': 0.5, 'std': 0.75, 'enabled': True}
    assert values['rim_protection']['alpha'] == 2.0
    assert values['rim_protection']['beta'] == 5.0
    assert values['rim_protection']['enabled'] is True
    assert values['contested_shooting']['enabled'] is False


def test_specialist_rebounding_uses_empirical_normalization():
    config = JaxEnvironmentConfig(rebound_skill_sampling_mode='specialist')
    values = JaxDevRuntime._appearance_skill_distributions(SimpleNamespace(environment_config=config))
    assert values['rebound'] == {'type': 'empirical'}
