import ast
import json
from pathlib import Path

import optuna
import pytest


def test_optional_botorch_discrete_proposal():
    pytest.importorskip("botorch")
    from confiron_metal.optimization.botorch import propose

    study = optuna.create_study(direction="minimize")
    for i in range(3):
        trial = study.ask()
        study.enqueue_trial({"candidate": i})
        # Fixed trials make the history independent of a particular sampler's RNG.
        study.tell(trial, state=optuna.trial.TrialState.FAIL)
        trial = study.ask()
        assert trial.suggest_categorical("candidate", [0, 1, 2, 3]) == i
        study.tell(trial, float(3 - i))
    assert propose(study, [{"x": i} for i in range(4)], seed=4) == 3


def test_notebook_cells_compile():
    root = Path(__file__).resolve().parents[1]
    notebook = json.loads((root / "notebooks/metal_campaign.ipynb").read_text())
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            ast.parse("".join(cell["source"]))
