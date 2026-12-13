"""Adapted from Confiron's scalar qLogNEI; evaluated only over verified discrete choices.

Quality/TTFT/TPOT constraints are enforced after evaluation, not injected into a
scalar acquisition as if they were extra objectives. No continuous rounding.
"""


def propose(study, candidates, seed):
    import torch
    from botorch.acquisition.logei import qLogNoisyExpectedImprovement
    from botorch.fit import fit_gpytorch_mll
    from botorch.models import SingleTaskGP
    from botorch.models.transforms.outcome import Standardize
    from gpytorch.mlls import ExactMarginalLogLikelihood
    from optuna.trial import TrialState

    rows = [t for t in study.trials if t.state == TrialState.COMPLETE]
    # One-hot discrete kernel inputs avoid imposing numeric distance on branch IDs.
    choices = torch.eye(len(candidates), dtype=torch.double)
    ids = [t.user_attrs.get("acquisition_candidate", t.params["candidate"]) for t in rows]
    x = choices[ids]
    from ..objectives import maximize

    sign = 1 if maximize(study) else -1
    y = torch.tensor([[sign * t.value] for t in rows], dtype=torch.double)
    torch.manual_seed(seed)
    model = SingleTaskGP(x, y, outcome_transform=Standardize(m=1))
    fit_gpytorch_mll(ExactMarginalLogLikelihood(model.likelihood, model))
    acquisition = qLogNoisyExpectedImprovement(model=model, X_baseline=x)
    remaining = [i for i in range(len(candidates)) if i not in ids]
    if not remaining:
        return 0
    with torch.no_grad():
        values = acquisition(choices[remaining].unsqueeze(1))
    return remaining[int(values.argmax())]
