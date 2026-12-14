"""Public host entry point for the calibrated personal-memory profile."""
from moyuan_budget_router import from_config as _build

def from_config(config, *, memory_profile='general'):
    if memory_profile=='personal_timeline' and (not isinstance(config,dict) or not config.get('policy_path')):
        raise ValueError('personal_timeline requires the 2.4.x expert policy_path')
    factory=_build(config,memory_profile=memory_profile)
    if memory_profile=='personal_timeline' and factory.experts is None:
        raise ValueError('personal_timeline requires a configuration with calibrated experts')
    return factory
