"""Objective definitions and direction-aware comparisons."""

OBJECTIVES = {
    "p95_e2e_s": "minimize",
    "p95_ttft_s": "minimize",
    "p95_tpot_s": "minimize",
    "output_tokens_per_s": "maximize",
}


def direction_for(objective):
    return OBJECTIVES[objective]


def maximize(study):
    return study.direction.name == "MAXIMIZE"


def best(study, values, key=None):
    return (max if maximize(study) else min)(values, key=key)
