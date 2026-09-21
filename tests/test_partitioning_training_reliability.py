"""Independent replicas, matched comparisons and validation checkpoint selection."""

import importlib
import json
from pathlib import Path
import pickle
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
runner = importlib.import_module("run_partitioning_assessment")
trainer = importlib.import_module("train_omusa_categorical")


def test_bounded_assessment_uses_independent_models_and_common_corpora():
    args = runner.apply_profile(runner.parser().parse_args(["--assessment"]))
    assert args.training_seeds == [6001, 6002, 6003]
    assert args.meshes == ["3x3"] and args.costs == [100, 5000]
    assert runner.counts(args) == dict(train=256, validation=64, test=4, final=256)
    stages = runner.plan(args)
    assert len(stages) == 77
    trains = [s for s in stages if s["name"].endswith(("/core", "/joint"))]
    assert len(trains) == 48
    assert len({s["command"][s["command"].index("--out") + 1] for s in trains}) == 48
    for method in args.partitioners:
        commands = [s["command"] for s in trains if s["name"].startswith(method + "/")]
        assert {c[c.index("--seed") + 1] for c in commands} == {"6001", "6002", "6003"}
        assert len({c[c.index("--population") + 1] for c in commands}) == 1
        assert all(c[c.index("--validation-jobs") + 1] == "64" for c in commands)
        assert all(
            c[c.index("--updates") + 1] == "30" and "--skip-test" in c for c in commands
        )
    for stage in stages:
        if stage not in trains:
            child = runner.apply_profile(
                runner.parser().parse_args(stage["command"][3:])
            )
            assert (
                child.training_seeds == args.training_seeds
                and child.meshes == args.meshes
            )
    extended = runner.apply_profile(
        runner.parser().parse_args(["--assessment", "--include-4x4"])
    )
    assert extended.meshes == ["3x3", "4x4"]
    assert len(runner.plan(extended)) == 149
    assert runner.counts(extended)["final"] == 480


def test_paired_interval_preserves_effect_and_accounts_for_both_axes():
    assert runner.paired_interval(np.full((3, 32), 0.25)) == (0.25, 0.25, 0.25)
    for values in (np.tile([-0.5, 0, 0.5], (32, 1)).T, np.tile([-0.5, 0, 0.5], (3, 1))):
        mean, lo, hi = runner.paired_interval(values)
        assert mean == 0 and lo < 0 < hi
        assert runner.paired_interval(-values)[0] == -mean
    with pytest.raises(ValueError):
        runner.paired_interval([])


def test_initial_policy_remains_eligible_and_resume_preserves_selection(
    tmp_path, monkeypatch
):
    # Force training to change actual model weights while validation deteriorates.
    # This reproduces the bug where only update 10 could become best.pth.
    population = tmp_path / "population.pkl"
    population.write_bytes(
        pickle.dumps(
            {k: [(None, [{"split": k}])] for k in ("train", "validation", "test")}
        )
    )
    monkeypatch.setattr(trainer, "Environment", lambda *a, **k: object())
    validations = iter([1.0, -1.0, -2.0])
    monkeypatch.setattr(
        trainer, "evaluate", lambda *a, **k: ({"reward": next(validations)}, [], [])
    )
    monkeypatch.setattr(trainer, "episode", lambda *a, **k: ({"reward": 0.0}, [], []))

    def update(model, optimizer, records):
        with torch.no_grad():
            next(model.actor.parameters()).add_(0.01)
        return {}

    monkeypatch.setattr(trainer, "ppo_update", update)
    base = [
        "train",
        "--cost",
        "100",
        "--out",
        str(tmp_path / "model"),
        "--population",
        str(population),
        "--batch-jobs",
        "1",
        "--validation-jobs",
        "1",
        "--episodes-per-update",
        "1",
        "--skip-test",
        "--seed",
        "6002",
    ]
    monkeypatch.setattr(sys, "argv", base + ["--updates", "1"])
    trainer.main()
    out = tmp_path / "model"
    initial = torch.load(out / "initial.pth", weights_only=True)
    best = torch.load(out / "best.pth", weights_only=True)
    last = torch.load(out / "last.pth", weights_only=True)
    assert all(torch.equal(initial[k], best[k]) for k in initial)
    assert any(not torch.equal(initial[k], last[k]) for k in initial)
    selected = json.loads((out / "selection.json").read_text())
    assert selected["best_update"] == 0 and selected["evaluated_updates"] == [0, 1]
    monkeypatch.setattr(sys, "argv", base + ["--updates", "2", "--resume"])
    trainer.main()
    selected = json.loads((out / "selection.json").read_text())
    assert selected["best_update"] == 0 and selected["evaluated_updates"] == [0, 1, 2]
    best = torch.load(out / "best.pth", weights_only=True)
    assert all(torch.equal(initial[k], best[k]) for k in initial)
    monkeypatch.setattr(
        sys, "argv", base + ["--updates", "2", "--resume", "--seed", "6003"]
    )
    with pytest.raises(SystemExit):
        trainer.main()
