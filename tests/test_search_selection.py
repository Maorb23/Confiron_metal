import ast
import json
from pathlib import Path

import pytest

from confiron_metal.config import DEFAULTS, identity, merge
from confiron_metal.spaces import DOMAINS, provisional, selected_candidates, validated_candidates


def settings(mode="single", **extra):
    return merge(
        DEFAULTS,
        {
            "search_space": {
                "parameters": {
                    "max_num_batched_tokens": [256, 1024],
                    "MLX_MAX_OPS_PER_BUFFER": [256, 512],
                },
                "mode": mode,
                **extra,
            }
        },
    )


def test_single_grid_and_explicit_combinations():
    single = selected_candidates(settings())
    grid = selected_candidates(settings("grid"))
    assert len(single) == len(grid) == 4
    assert all(len(c) == 1 for c in single)
    assert all(len(c) == 2 for c in grid)
    assert {"max_num_batched_tokens": 1024, "MLX_MAX_OPS_PER_BUFFER": 512} in grid
    explicit = selected_candidates(settings(candidates=[grid[0], grid[0]]))
    assert len(explicit) == 5
    assert selected_candidates(DEFAULTS) is None


@pytest.mark.parametrize(
    "selection",
    [
        {"parameters": {"unknown": [1]}},
        {"parameters": {"block_size": [True]}},
        {"parameters": {"block_size": []}},
        {"parameters": {"max_num_batched_tokens": [0]}},
        {"mode": "unbounded"},
        {"candidates": [{}]},
    ],
)
def test_invalid_selection_rejected(selection):
    with pytest.raises(ValueError):
        selected_candidates(merge(DEFAULTS, {"search_space": selection}))


def test_bounded_expansion_and_advanced_opt_in():
    with pytest.raises(ValueError, match="max_candidates"):
        selected_candidates(settings("grid", max_candidates=3))
    config = settings()
    config["spaces"]["turboquant"] = True
    config["search_space"]["max_candidates"] = 9
    with pytest.raises(ValueError, match="max_candidates"):
        provisional(config, {"model": {"head_dim": 128}})
    config["search_space"]["include_advanced"] = False
    assert len(provisional(config, {"model": {"head_dim": 128}})) == 4


def test_selection_changes_identity_and_excludes_unselected_probes():
    config = settings()
    manifest = {
        "identity": "runtime",
        "model": {},
        "hardware": {},
        "parameters": {k: {"accepted": True} for k in DOMAINS},
    }
    changed = settings("grid")
    assert identity(config, manifest) != identity(changed, manifest)
    candidate = {"block_size": 32}
    probes = [
        {
            "candidate": candidate,
            "status": "effective",
            "resolved": {"engine": candidate, "env": {}},
        }
    ]
    accepted, excluded = validated_candidates(config, manifest, probes)
    assert not accepted
    assert "candidate outside selected search_space" in excluded[0]["reasons"]


def test_notebook_controls_reach_generated_config_and_cli(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    nb = json.loads((root / "notebooks/metal_campaign.ipynb").read_text())
    sources = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    namespace = {}
    for source in sources[:3]:
        exec(source, namespace)
    namespace.update(ROOT=root, BASE_CONFIG=root / "examples/smoke.json", OUTPUT=tmp_path)
    for source in sources:
        tree = ast.parse(source)
        functions = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
        if functions:
            exec(
                compile(ast.Module(body=functions, type_ignores=[]), "notebook-functions", "exec"),
                namespace,
            )
    path = namespace["prepare_config"](1)
    saved = json.loads(path.read_text())
    assert saved["workload"]["concurrency"] == 1
    assert saved["search_space"]["parameters"] == namespace["active_parameters"](1)
    assert saved["search_space"]["mode"] == "sample"
    assert selected_candidates(saved) == []
    assert saved["telemetry"] == namespace["TELEMETRY"]
    assert "max_num_seqs" not in saved["search_space"]["parameters"]
    calls = []
    monkeypatch.setattr(namespace["subprocess"], "run", lambda *a, **kw: calls.append((a, kw)))
    namespace["run"]("doctor", 1, "--probe")
    assert not calls  # Preview never launches an engine.
    namespace["DO_RUN"] = True
    namespace["run"]("doctor", 1, "--probe")
    argv = calls[0][0][0]
    assert argv[argv.index("--config") + 1] == str(path)
    assert argv[-1] == "--probe"
    namespace["optional_params"]["MLX_MAX_OPS_PER_BUFFER"]["enabled"] = True
    assert namespace["prepare_config"](1) != path
