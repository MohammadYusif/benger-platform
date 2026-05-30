"""Unit tests for `_count_evaluation_judge_calls` (issue #132).

Two bugs caused the "evaluate missing only" estimate to overshoot by ~200×:

  Bug 1 — a single *global* max-runs factor (the largest per-judge `runs`
    across the entire selection) was multiplied into every config, so a
    1-run judge in a config alongside a 3-run ensemble was priced as if it
    ran 3 times.

  Bug 2 — the missing-only skip-set matched stored `task_evaluations`
    rows by the *metric* name, but the worker writes `field_name` as
    `<config_id>|<pred_field>|<ref_field>`. Keying off the metric conflated
    configs that share a metric and mis-counted what was already scored.

These tests stub the DB-touching helpers (the functions are module-level,
so monkeypatching the module namespace is enough) and assert the pure
counting/dispatch logic. No DB or app boot."""

from __future__ import annotations

import routers.cost_estimate as ce


def _stub_subject_universe(monkeypatch, *, generations, annotations):
    """Make the subject-resolution helpers return fixed id lists."""
    monkeypatch.setattr(ce, "_completed_generation_ids", lambda db, pid: list(generations))
    monkeypatch.setattr(ce, "_annotation_ids", lambda db, pid: list(annotations))


def test_runs_uses_each_configs_own_count_not_global_max(monkeypatch):
    """Bug 1: a 1-run config must be priced at 1× even when another config
    in the same selection runs 3×. Without the fix the global max (3) was
    applied to both, tripling the 1-run config's contribution."""
    _stub_subject_universe(monkeypatch, generations=["g1", "g2"], annotations=[])
    monkeypatch.setattr(
        ce,
        "_load_llm_judge_configs",
        lambda db, pid, judge: [
            {"config_id": "llm_judge_custom-aaa", "metric": "llm_judge_custom",
             "prediction_fields": ["__all_model__"], "runs": 1},
            {"config_id": "llm_judge_custom-bbb", "metric": "llm_judge_custom",
             "prediction_fields": ["__all_model__"], "runs": 3},
        ],
    )

    total = ce._count_evaluation_judge_calls(
        db=None, project_id="p1", judge_model_id="j", generation_mode="all"
    )

    # 2 generations × (1 run + 3 runs) = 8 calls. The old global-max bug
    # would have priced both configs at 3 runs → 2 × (3 + 3) = 12.
    assert total == 8


def test_missing_mode_skip_set_keys_on_config_id_not_metric(monkeypatch):
    """Bug 2: the missing-only skip lookup must receive the config's own
    `config_id`, because that is what the worker stores in
    `task_evaluations.field_name`. Capturing the kwarg pins the contract."""
    _stub_subject_universe(monkeypatch, generations=["g1", "g2", "g3"], annotations=[])
    monkeypatch.setattr(
        ce,
        "_load_llm_judge_configs",
        lambda db, pid, judge: [
            {"config_id": "llm_judge_custom-zzz", "metric": "llm_judge_custom",
             "prediction_fields": ["__all_model__"], "runs": 1},
        ],
    )

    seen = {}

    def fake_already_scored(db, pid, *, config_id, pred_field):
        seen["config_id"] = config_id
        seen["pred_field"] = pred_field
        # g1 already scored → only g2, g3 remain missing.
        return {("generation", "g1")}

    monkeypatch.setattr(ce, "_already_scored_subjects", fake_already_scored)

    total = ce._count_evaluation_judge_calls(
        db=None, project_id="p1", judge_model_id="j", generation_mode="missing"
    )

    assert seen["config_id"] == "llm_judge_custom-zzz"
    assert seen["pred_field"] == "__all_model__"
    # 3 generations − 1 already scored = 2 missing, × 1 run.
    assert total == 2


def test_two_configs_sharing_a_metric_get_independent_skip_sets(monkeypatch):
    """The headline scenario from issue #132: a project has two configs with
    the *same* metric but distinct `config_id`s — one fully covered, one
    brand new. Each config's skip-set must be resolved by its own
    `config_id`. Keying off the shared metric (the old bug) would apply the
    covered config's scored rows to the new one (or vice versa) and mis-count
    the missing set. Here we make coverage depend on `config_id`, so a
    correct implementation drops the covered config to zero and prices only
    the new one."""
    _stub_subject_universe(monkeypatch, generations=["g1", "g2"], annotations=[])
    monkeypatch.setattr(
        ce,
        "_load_llm_judge_configs",
        lambda db, pid, judge: [
            {"config_id": "llm_judge_custom-covered", "metric": "llm_judge_custom",
             "prediction_fields": ["__all_model__"], "runs": 1},
            {"config_id": "llm_judge_custom-new", "metric": "llm_judge_custom",
             "prediction_fields": ["__all_model__"], "runs": 1},
        ],
    )

    # Coverage is per-config_id: the "covered" config has both generations
    # scored, the "new" one has none.
    coverage = {
        "llm_judge_custom-covered": {("generation", "g1"), ("generation", "g2")},
        "llm_judge_custom-new": set(),
    }
    monkeypatch.setattr(
        ce,
        "_already_scored_subjects",
        lambda db, pid, *, config_id, pred_field: coverage[config_id],
    )

    total = ce._count_evaluation_judge_calls(
        db=None, project_id="p1", judge_model_id="j", generation_mode="missing"
    )

    # covered → 0 missing, new → 2 missing × 1 run = 2.
    assert total == 2
