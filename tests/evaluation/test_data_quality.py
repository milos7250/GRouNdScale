import json
from collections.abc import Iterator
from configparser import ConfigParser
from pathlib import Path

import numpy as np
import pytest
import scanpy as sc

from tests.resources.constants import TRAIN_FILE

from .. import pytestmark  # pyright: ignore[reportUnusedImport]  # noqa: F401


class TestAggregateEvaluations:
    def test_mean_and_sample_std(self, tmp_path: Path) -> None:
        from evaluation.data_quality import aggregate_evaluations

        runs = [{"a": 1.0, "b": 10.0}, {"a": 2.0, "b": 10.0}, {"a": 4.0, "b": 10.0}]
        aggregate_evaluations(runs, tmp_path / "summary.json")

        summary = json.loads((tmp_path / "summary.json").read_text())
        assert summary["n_runs"] == 3
        assert summary["metrics"]["a"]["mean"] == pytest.approx(7 / 3)
        assert summary["metrics"]["a"]["std"] == pytest.approx(np.std([1.0, 2.0, 4.0], ddof=1))
        assert summary["metrics"]["b"]["mean"] == pytest.approx(10.0)
        assert summary["metrics"]["b"]["std"] == pytest.approx(0.0)

    def test_summary_keeps_run_order(self, tmp_path: Path) -> None:
        from evaluation.data_quality import aggregate_evaluations

        runs = [{"m": 3.0}, {"m": 1.0}, {"m": 2.0}]
        aggregate_evaluations(runs, tmp_path / "summary.json")

        summary = json.loads((tmp_path / "summary.json").read_text())
        assert summary["metrics"]["m"]["values"] == [3.0, 1.0, 2.0]

    def test_creates_parent_directory(self, tmp_path: Path) -> None:
        from evaluation.data_quality import aggregate_evaluations

        output_path = tmp_path / "nested" / "dir" / "summary.json"
        aggregate_evaluations([{"m": 1.0}, {"m": 2.0}], output_path)

        assert output_path.exists()

    def test_empty_metrics(self, tmp_path: Path) -> None:
        from evaluation.data_quality import aggregate_evaluations

        aggregate_evaluations([{}, {}], tmp_path / "summary.json")

        summary = json.loads((tmp_path / "summary.json").read_text())
        assert summary == {"n_runs": 2, "metrics": {}}


def distances_only_config(output_dir: Path) -> ConfigParser:
    from custom_parser import get_configparser

    cfg = get_configparser()
    cfg.read_dict({
        "EXPERIMENT": {"output directory": str(output_dir)},
        "Data": {"test": str(TRAIN_FILE)},
        "Evaluation": {
            "simulated data path": str(TRAIN_FILE),
            "plot umap": "False",
            "compute euclidean distance": "True",
            "compute cosine distance": "False",
            "compute rf auroc": "False",
            "compute MMD": "False",
            "compute miLISI": "False",
        },
    })
    return cfg


@pytest.fixture
def cfg(tmp_path: Path) -> ConfigParser:
    return distances_only_config(tmp_path)


def expected_euclidean_control(seed: int, run: int) -> float:
    """The Euclidean control distance of the fixture's test cells for the split drawn from `seed` and `run`."""
    from evaluation.data_quality import compute_distances, control_split

    real = sc.read_h5ad(TRAIN_FILE).X
    group1, group2 = control_split(real.shape[0], seed, run)  # pyright: ignore[reportOptionalMemberAccess]
    return compute_distances(real[group1, :], real[group2, :])[0]  # pyright: ignore[reportOptionalSubscript]


class TestControlSplit:
    def test_odd_count_covers_all_cells(self) -> None:
        from evaluation.data_quality import control_split

        group1, group2 = control_split(7, seed=1, run=0)

        assert (len(group1), len(group2)) == (3, 4)
        assert sorted(np.concatenate([group1, group2]).tolist()) == list(range(7))
        assert np.all(np.diff(group1) > 0) and np.all(np.diff(group2) > 0)

    def test_split_depends_only_on_seed_and_run(self) -> None:
        from evaluation.data_quality import control_split

        first = control_split(1000, seed=5, run=2)
        again = control_split(1000, seed=5, run=2)

        assert all(np.array_equal(a, b) for a, b in zip(first, again, strict=True))
        assert not np.array_equal(first[0], control_split(1000, seed=5, run=3)[0])
        assert not np.array_equal(first[0], control_split(1000, seed=6, run=2)[0])
        assert not np.array_equal(first[0], np.arange(500))  # not the first half of the test set

    def test_split_leaves_global_numpy_state_unchanged(self) -> None:
        from evaluation.data_quality import control_split

        # The legacy global state is what the MMD bootstrap draws from, so it is what must stay untouched
        np.random.seed(0)  # noqa: NPY002
        expected = np.random.rand(5)  # noqa: NPY002
        np.random.seed(0)  # noqa: NPY002

        control_split(1000, seed=5, run=1)

        assert np.array_equal(np.random.rand(5), expected)  # noqa: NPY002


class TestEvaluateReturnsResults:
    def test_returns_and_writes_same_results(self, cfg: ConfigParser, tmp_path: Path) -> None:
        from evaluation.data_quality import evaluate

        results = evaluate(cfg)

        # Euclidean and cosine distances are computed together, so enabling one returns both
        assert set(results) == {
            "euclidean_distance_real_vs_fake",
            "euclidean_distance_control",
            "cosine_distance_real_vs_fake",
            "cosine_distance_control",
        }
        # Real and simulated data are the same file, so the real-vs-fake distance is zero
        assert results["euclidean_distance_real_vs_fake"] == pytest.approx(0.0, abs=1e-6)
        written = json.loads((tmp_path / "evaluation_results.json").read_text())
        assert written == pytest.approx(results)


class TestEvaluateControlSplit:
    @pytest.fixture(autouse=True)
    def restore_seeds(self, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
        """These tests set the program seed; restore it and the global random states afterwards."""
        import random

        import randomness

        monkeypatch.setattr(randomness, "random_seed", randomness.random_seed)
        numpy_state, python_state = np.random.get_state(), random.getstate()  # noqa: NPY002
        yield
        np.random.set_state(numpy_state)  # noqa: NPY002
        random.setstate(python_state)

    def test_control_uses_seeded_random_split(self, cfg: ConfigParser) -> None:
        import randomness
        from evaluation.data_quality import compute_distances, evaluate

        randomness.set_seeds(123)
        results = evaluate(cfg, run=1)

        assert results["euclidean_distance_control"] == pytest.approx(expected_euclidean_control(123, 1))
        real = sc.read_h5ad(TRAIN_FILE).X
        half = real.shape[0] // 2  # pyright: ignore[reportOptionalMemberAccess]
        halves = compute_distances(real[:half, :], real[half:, :])[0]  # pyright: ignore[reportOptionalSubscript]
        assert results["euclidean_distance_control"] != pytest.approx(halves)

    def test_same_seed_and_run_reproduce_controls(self, cfg: ConfigParser) -> None:
        import randomness
        from evaluation.data_quality import evaluate

        randomness.set_seeds(123)
        first = evaluate(cfg, run=2)
        randomness.set_seeds(123)
        again = evaluate(cfg, run=2)
        other_run = evaluate(cfg, run=3)

        assert again == first
        assert other_run["euclidean_distance_control"] != pytest.approx(first["euclidean_distance_control"])

    def test_split_follows_seed_set_after_import(self, cfg: ConfigParser) -> None:
        import randomness
        from evaluation import data_quality  # imported before the seed is set

        randomness.set_seeds(321)
        results = data_quality.evaluate(cfg, run=1)

        assert results["euclidean_distance_control"] == pytest.approx(expected_euclidean_control(321, 1))

    def test_split_uses_program_seed_when_none_configured(
        self, cfg: ConfigParser, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import randomness
        from evaluation.data_quality import evaluate

        monkeypatch.setattr(randomness, "random_seed", 99)
        randomness.set_seeds(None)
        results = evaluate(cfg, run=1)

        assert results["euclidean_distance_control"] == pytest.approx(expected_euclidean_control(99, 1))
