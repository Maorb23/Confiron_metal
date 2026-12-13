"""Regression coverage for final-choice parsing and optional tracking (no inference)."""

from types import SimpleNamespace

import pytest

from confiron_metal.benchmark.scorers import gpqa_score
from confiron_metal.wandb_tracking import WandbTracker, trial_row


@pytest.mark.parametrize("answer", ["C", "c", "**C**", "<c>", "(c)", "__C__",
                                    "Final answer: **C**", "Final answer: <c>",
                                    "Reasoning mentions A and B.\nFinal answer:\n<c>"])
def test_gpqa_final_choice_formats(answer):
    assert gpqa_score(answer, {"answer": "C"}) == {"accuracy": 1.0, "predicted": "C"}


@pytest.mark.parametrize("answer", ["C or D", "Thinking about C", "Final answer: C\nActually D",
                                    "Final answer: C\nFinal answer: D", "", "<c> <d>"])
def test_gpqa_ambiguous_or_missing_answer_is_wrong(answer):
    assert gpqa_score(answer, {"answer": "C"}) == {"accuracy": 0.0, "predicted": None}


def fake_trial(number=0, state="COMPLETE"):
    return SimpleNamespace(
        number=number, state=SimpleNamespace(name=state), value=1.0 if state == "COMPLETE" else None,
        params={"gpu_memory_utilization": 0.65}, user_attrs={
            "constraints": [-0.1, -0.1],
            "evidence": {"metrics": {"p95_e2e_s": 1.0, "accuracy": 0.75, "accuracy_n": 16}},
            "baseline_metrics": {"p95_e2e_s": 2.0, "accuracy": 0.75, "accuracy_n": 16},
        })


def test_tracking_uses_matched_baseline_and_keeps_accuracy_denominator():
    row = trial_row(fake_trial())
    assert row["e2e_speedup"] == 2.0
    assert row["accuracy"] == row["baseline_accuracy"] == 0.75
    assert row["accuracy_n"] == row["baseline_accuracy_n"] == 16
    assert row["feasible"]


def test_failed_trial_is_never_feasible_or_given_a_speedup():
    row = trial_row(fake_trial(state="FAIL"))
    assert not row["feasible"]
    assert "e2e_speedup" not in row


def test_tracking_custom_axis_and_resume_cursor():
    payloads = []
    run = SimpleNamespace(summary={}, log=payloads.append)
    tracker = WandbTracker(run=run)
    trial = fake_trial()
    study = SimpleNamespace(trials=[trial])
    tracker.trial(study, trial)
    tracker.trial(study, trial)
    assert len(payloads) == 1
    assert payloads[0]["trial/number"] == 0
    assert payloads[0]["benchmark/e2e_speedup"] == 2.0
    assert payloads[0]["search/best_feasible_value"] == 1.0


def test_sdk_logging_failure_does_not_raise():
    def fail(payload):
        raise RuntimeError("unavailable")

    tracker = WandbTracker(run=SimpleNamespace(summary={}, log=fail))
    trial = fake_trial()
    tracker.trial(SimpleNamespace(trials=[trial]), trial)


def test_custom_charts_hide_only_their_backing_tables():
    metrics, payloads = [], []
    run = SimpleNamespace(
        define_metric=lambda name, **options: metrics.append((name, options)),
        log=payloads.append,
    )
    tracker = WandbTracker(run=run)
    charts = {"charts/progress": object(), "charts/accuracy": object()}
    tracker._log_charts(charts)
    assert metrics == [
        ("charts/progress_table*", {"hidden": True}),
        ("charts/accuracy_table*", {"hidden": True}),
    ]
    assert payloads == [charts]
