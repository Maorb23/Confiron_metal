# GP sampling

Set `SAMPLER = "gp"` in the notebook or `optimization.sampler` to `"gp"`
in a saved campaign config. This selects Optuna 4.9.0's actual `GPSampler`,
not TPE or the older finite-candidate BoTorch path.

Install optional dependencies in the optimizer/notebook environment:

```bash
uv pip install --python .venv/bin/python -e '.[gp]'
```

No change to the vLLM Metal engine environment is needed. GP fitting uses CPU
PyTorch and SciPy; inference continues to use the configured Metal runtime.
Missing or broken dependencies raise before the initial baseline. There is no
silent fallback to another sampler.

The GP sampler receives the configured seed, startup trial count, a seeded
RandomSampler for startup/independent sampling, noisy-objective modeling
(`deterministic_objective=False`), and the existing TTFT/TPOT/optional accuracy
constraints. It samples the named categorical dimensions directly, with no
pre-probe, enumeration, integer configuration ID, or restored compatibility gates.
Completed imported observations count toward startup. Failed/pruned trials do
not count as completed GP observations. Dynamic/advanced branches can trigger
independent sampling warnings; keep them disabled for fixed-dimensional GP runs.

On opening a study, `sampler_ready` logs the actual sampler class (`GPSampler`),
completed trial count, and startup threshold. Before the threshold is reached,
startup remains random. The existing study identity excludes sampler choice,
but code/package changes alter capability identity; never relabel old source
snapshots or remove provenance checks just to force historical data into a study.

Runtime and application changes can create a new study identity. Keep historical
measurements tied to the runtime and source recorded with them.

GP support is implemented but not empirically verified until tests or a campaign
are explicitly authorized. Static syntax checks do not establish runtime success.

[Optuna GPSampler reference](https://optuna.readthedocs.io/en/stable/reference/samplers/generated/optuna.samplers.GPSampler.html)
