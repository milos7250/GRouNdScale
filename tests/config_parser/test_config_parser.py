import os
from configparser import NoOptionError
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from tests.resources.constants import CAUSAL_GRAPH_FILE, TRAIN_FILE, VALID_FILE

from .. import pytestmark  # pyright: ignore[reportUnusedImport]  # noqa: F401
from ..training.test_trainers import check_num_outputs, check_short_outputs

if TYPE_CHECKING:
    from ..conftest import MakeGanCheckpoint


class TestTrain:
    def update_env_vars(self, output_dir: Path) -> None:
        os.environ["PYTEST_OUTPUT_DIR"] = str(output_dir)
        os.environ["PYTEST_TRAIN_FILE"] = str(TRAIN_FILE)
        os.environ["PYTEST_VALID_FILE"] = str(VALID_FILE)
        os.environ["PYTEST_TEST_FILE"] = str(VALID_FILE)  # Using the same file for validation and test for simplicity
        os.environ["PYTEST_CAUSAL_GRAPH_FILE"] = str(CAUSAL_GRAPH_FILE)

    def test_config_parser_defaults(self, tmp_path: Path) -> None:
        self.update_env_vars(tmp_path)

        from custom_parser import get_configparser

        cfg_parser = get_configparser()
        cfg_parser.read("tests/resources/configs/gan_train.cfg")

        assert cfg_parser.get("EXPERIMENT", "output directory") == os.environ["PYTEST_OUTPUT_DIR"]
        assert cfg_parser.get("Data", "train") == os.environ["PYTEST_TRAIN_FILE"]
        assert cfg_parser.get("Data", "validation") == os.environ["PYTEST_VALID_FILE"]
        assert cfg_parser.get("Data", "test") == os.environ["PYTEST_TEST_FILE"]

        # Test handling of missing environment variable with fallback
        assert cfg_parser.get("EXPERIMENT", "nonexistent variable", fallback="default_value") == "default_value"
        with pytest.raises(NoOptionError):
            cfg_parser.get("EXPERIMENT", "nonexistent variable")
        assert (
            cfg_parser.get("EXPERIMENT", "checkpoint", fallback="test") is None
        )  # FALLBACK VALUE IS NOT USED FOR EMPTY VALUES
        assert cfg_parser.get("EXPERIMENT", "checkpoint") is None

        # Also test new getpath method
        assert cfg_parser.getpath("EXPERIMENT", "nonexistent path", fallback="default_path") == Path("default_path")
        with pytest.raises(NoOptionError):
            cfg_parser.getpath("EXPERIMENT", "nonexistent path")
        assert cfg_parser.getpath("EXPERIMENT", "checkpoint", fallback="default_path") is None
        assert cfg_parser.getpath("EXPERIMENT", "checkpoint") is None
        assert cfg_parser.getpath("EXPERIMENT", "output directory") == Path(os.environ["PYTEST_OUTPUT_DIR"])

    def test_config_parsing(self, tmp_path: Path) -> None:
        from main import main

        config_path = Path("tests/resources/configs/gan_train.cfg")
        output_dir = tmp_path / "results/GAN"

        self.update_env_vars(output_dir)

        main(config=config_path)

        assert (output_dir / config_path.name).exists()

    def test_gan_factory(self, tmp_path: Path) -> None:
        from main import main

        config_path = Path("tests/resources/configs/gan_train.cfg")
        output_dir = tmp_path / "results/GAN"

        self.update_env_vars(output_dir)

        main(config=config_path, train=True)

        assert (output_dir / config_path.name).exists()
        check_short_outputs(output_dir)

    def test_conditional_cat_gan_factory(self, tmp_path: Path) -> None:
        from main import main

        config_path = Path("tests/resources/configs/conditional_cat_gan_train.cfg")
        output_dir = tmp_path / "results/catGAN"

        self.update_env_vars(output_dir)

        main(config=config_path, train=True)

        assert (output_dir / config_path.name).exists()
        check_short_outputs(output_dir)

    def test_conditional_proj_gan_factory(self, tmp_path: Path) -> None:
        from main import main

        config_path = Path("tests/resources/configs/conditional_proj_gan_train.cfg")
        output_dir = tmp_path / "results/projGAN"

        self.update_env_vars(output_dir)

        main(config=config_path, train=True)

        assert (output_dir / config_path.name).exists()
        check_short_outputs(output_dir)

    def test_causal_gan_factory(self, tmp_path: Path) -> None:
        from main import main

        config_path = Path("tests/resources/configs/causalgan_train.cfg")
        output_dir = tmp_path / "results/CausalGAN"

        self.update_env_vars(output_dir)

        main(config=config_path, train=True)

        assert (output_dir / config_path.name).exists()
        check_short_outputs(output_dir / "CC")  # Check that CC also ran and produced outputs
        check_short_outputs(output_dir)

    def test_causal_gan_factory_with_checkpoint(self, tmp_path: Path, make_gan_checkpoint: "MakeGanCheckpoint") -> None:
        from gans import GAN
        from main import main

        config_path = Path("tests/resources/configs/causalgan_train_with_checkpoint.cfg")
        output_dir = tmp_path / "results/CausalGAN"

        gan = GAN(
            genes_no=991,
            batch_size=32,
            latent_dim=10,
            gen_layers=[64, 128],
            crit_layers=[128, 64],
            library_size=20_000,
        )

        cc_checkpoint = make_gan_checkpoint(gan)
        os.environ["PYTEST_CC_CHECKPOINT_FILE"] = str(cc_checkpoint)

        self.update_env_vars(output_dir)

        main(config=config_path, train=True)

        assert (output_dir / config_path.name).exists()
        check_short_outputs(output_dir)


class TestHyperopt:
    def update_env_vars(self, output_dir: Path) -> None:
        os.environ["PYTEST_OUTPUT_DIR"] = str(output_dir)
        os.environ["PYTEST_TRAIN_FILE"] = str(TRAIN_FILE)
        os.environ["PYTEST_VALID_FILE"] = str(VALID_FILE)
        os.environ["PYTEST_TEST_FILE"] = str(VALID_FILE)  # Using the same file for validation and test for simplicity
        os.environ["PYTEST_CAUSAL_GRAPH_FILE"] = str(CAUSAL_GRAPH_FILE)

    def test_config_resolving_for_hyperopt(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        import optuna

        from custom_parser import get_configparser
        from hyperparameter_optimization import resolve_hyperparameters

        config_path = Path("tests/resources/configs/gan_hyperopt.cfg")
        output_dir = tmp_path / "results/GAN_hyperopt"

        self.update_env_vars(output_dir)

        cfg_parser = get_configparser()
        cfg_parser.read(config_path)

        class MockTrial:
            def __init__(self) -> None:
                self.number = 0

            def suggest_int(self, name: str, low: int, high: int, log: bool = False, step: int = 1) -> int:
                return low + 1  # Always return the lower bound for simplicity

            def suggest_float(
                self, name: str, low: float, high: float, log: bool = False, step: float | None = None
            ) -> float:
                return low + 0.1  # Always return the lower bound for simplicity

        monkeypatch.setattr(optuna, "Trial", MockTrial)

        resolved_cfg_parser = get_configparser()
        resolved_cfg_parser.read(resolve_hyperparameters(cfg_parser, MockTrial()))  # pyright: ignore[reportArgumentType]

        assert resolved_cfg_parser.get("EXPERIMENT", "output directory") == str(output_dir / "0")
        assert resolved_cfg_parser.get("Model", "generator layers") == "17 33 49"
        assert resolved_cfg_parser.get("Model", "critic layers") == "49 33 17"
        assert resolved_cfg_parser.getint("Model", "latent dim") == 65
        assert resolved_cfg_parser.getint("Model", "lambda") == 2
        assert resolved_cfg_parser.getint("Training", "batch size") == 32  # log step=16: multiplier 1 + 1
        assert resolved_cfg_parser.getint("Training", "critic iterations") == 2
        assert resolved_cfg_parser.getint("Training", "maximum steps") == 110
        # The betas are log1m-scaled: the trial suggests 1 - beta from (1 - maximum, 1 - minimum)
        assert resolved_cfg_parser.getfloat("Optimizer", "beta1") == pytest.approx(1 - (0.01 + 0.1))
        assert resolved_cfg_parser.getfloat("Optimizer", "beta2") == pytest.approx(1 - (0.0001 + 0.1))
        assert resolved_cfg_parser.getfloat("Learning Rate", "generator initial") == pytest.approx(1e-5 + 0.1)
        assert resolved_cfg_parser.getfloat("Learning Rate", "generator final") == pytest.approx(1e-6)
        assert resolved_cfg_parser.getfloat("Learning Rate", "critic initial") == pytest.approx(1e-5 + 0.1)
        assert resolved_cfg_parser.getfloat("Learning Rate", "critic final") == pytest.approx(1e-6)

    @pytest.mark.parametrize(
        ("section", "key", "expected"),
        [
            ("HO Training", "batch size", "log"),
            ("HO CC Training", "batch size", "log"),
            ("HO Training", "critic iterations", "log"),
            ("HO Training", "labeler and antilabeler training intervals", "log"),
            ("HO Model", "lambda", "log"),
            ("HO Optimizer", "beta1", "log1m"),
            ("HO CC Optimizer", "beta2", "log1m"),
            ("HO Learning Rate", "generator initial", "log"),
            ("HO CC Learning Rate", "critic final", "log"),
            ("HO Model", "critic layers", "linear"),
            ("HO Model", "latent dim", "linear"),
            ("HO Model", "depth per gene", "linear"),
        ],
    )
    def test_default_scale(self, section: str, key: str, expected: str) -> None:
        from hyperparameter_optimization import default_scale

        assert default_scale(section, key) == expected

    @pytest.mark.parametrize(
        ("key", "type_", "expected"),
        [
            ("batch size", int, 128),
            ("generator layers", int, 16),
            ("critic layers", int, 16),
            ("latent dim", int, 16),
            ("critic iterations", int, 1),
            ("depth per gene", int, 1),
            ("lambda", int, 1),
            ("lambda", float, None),
            ("generator initial", float, None),
        ],
    )
    def test_default_step(self, key: str, type_: type, expected: int | None) -> None:
        from hyperparameter_optimization import default_step

        assert default_step(key, type_) == expected

    @pytest.mark.parametrize(
        ("value", "type_", "scale", "step", "expected", "call"),
        [
            # (value, type, scale and step used without one in the value, suggested value,
            #  (name, low, high, log, step))
            ("(16 2048)", int, "log", 1, 16, ("x", 16, 2048, True, 1)),
            ("(2048 16 log)", int, "linear", None, 16, ("x", 16, 2048, True, 1)),
            ("(16 2048 linear)", int, "log", 1, 16, ("x", 16, 2048, False, 1)),
            ("(100 2048 pow2)", int, "log", 128, 128, ("log2 x", 7, 11, False, 1)),  # pow2 ignores the step
            ("(256 2048 pow2)", int, "linear", 1, 256, ("log2 x", 8, 11, False, 1)),
            ("(0.9 0.9999 log1m)", float, "linear", None, 0.9999, ("1 - x", 0.0001, 0.1, True, None)),
            ("(256 2048 log step=128)", int, "linear", 1, 256, ("x / 128", 2, 16, True, 1)),
            ("(100 2000)", int, "log", 128, 128, ("x / 128", 1, 15, True, 1)),  # multiples within the bounds
            ("(100 2000 log)", int, "linear", 128, 128, ("x / 128", 1, 15, True, 1)),  # a named scale keeps the step
            ("(100 2000 log step=1)", int, "log", 128, 100, ("x", 100, 2000, True, 1)),  # step 1: every integer
            ("(10 100 log step=16)", int, "linear", 1, 16, ("x / 16", 1, 6, True, 1)),
            ("(0 1024 linear step=64)", int, "log", 1, 0, ("x", 0, 1024, False, 64)),  # linear: Optuna's own step
            ("(100 300 linear)", int, "log", 16, 112, ("x", 112, 288, False, 16)),  # from the lowest multiple
            ("(1e-2 1e-5)", float, "log", None, 1e-5, ("x", 1e-5, 1e-2, True, None)),
            ("(0.1 0.5 linear)", float, "log", None, 0.1, ("x", 0.1, 0.5, False, None)),
            ("(5 5 pow2)", int, "log", 1, 5, None),  # equal bounds give the bound without a suggestion
        ],
    )
    def test_scales(
        self, value: str, type_: type, scale: str, step: int | None, expected: float, call: tuple | None
    ) -> None:
        from hyperparameter_optimization import suggest_from_tuple

        calls = []

        def suggest(name: str, low: float, high: float, log: bool = False, step: float | None = None) -> float:
            calls.append((name, low, high, log, step))
            return low

        assert suggest_from_tuple(value, type_, suggest, "x", scale, step) == pytest.approx(expected)
        if call is None:
            assert not calls
        else:
            assert len(calls) == 1
            name, low, high, log, step_ = calls[0]
            assert (name, log, step_) == (call[0], call[3], call[4])
            assert (low, high) == pytest.approx(call[1:3])

    @pytest.mark.parametrize(
        ("value", "type_"),
        [
            ("(16 2048 cubic)", int),  # unknown scale
            ("(300 500 pow2)", int),  # no power of 2 in the range
            ("(0.1 0.9 pow2)", float),  # pow2 needs integers
            ("(0.5 1.5 log1m)", float),  # log1m needs floats below 1
            ("(16 100 log step=128)", int),  # no multiple of 128 in the range
            ("(0 100 log step=128)", int),  # no positive multiple of 128 in the range
            ("(0.5 10.5 log step=2)", float),  # steps need integers
            ("(16 2048 pow2 step=16)", int),  # steps need a linear or log scale
            ("(16 2048 log step=0)", int),  # the step must be positive
            ("(16 2048 log 128)", int),  # the step is written step=<n>
            ("(16 2048 step=128)", int),  # the step follows a scale
            ("(16 2048 log128)", int),  # not a scale
            ("(1 2 log step=1 x)", int),  # too many elements
        ],
    )
    def test_invalid_scales(self, value: str, type_: type) -> None:
        from hyperparameter_optimization import suggest_from_tuple

        with pytest.raises(ValueError):
            suggest_from_tuple(value, type_, lambda name, low, high, **kwargs: low, "x")

    @pytest.mark.parametrize(
        "config_name",
        ["gan_hyperopt.cfg", "causalgan_hyperopt.cfg", "causalgan_hyperopt_with_checkpoint.cfg"],
        ids=["GAN", "CausalGAN", "CausalGAN w/ckpt"],
    )
    def test_hyperopt(self, tmp_path: Path, config_name: str, make_gan_checkpoint: "MakeGanCheckpoint") -> None:
        from gans import GAN
        from main import main

        config_path = Path(f"tests/resources/configs/{config_name}")
        output_dir = tmp_path / "results/hyperopt"

        if config_name == "causalgan_hyperopt_with_checkpoint.cfg":
            gan = GAN(
                genes_no=991,
                batch_size=32,
                latent_dim=10,
                gen_layers=[64, 128],
                crit_layers=[128, 64],
                library_size=20_000,
            )

            cc_checkpoint = make_gan_checkpoint(gan)
            os.environ["PYTEST_CC_CHECKPOINT_FILE"] = str(cc_checkpoint)

        self.update_env_vars(output_dir)

        main(config=config_path, optimize_hyperparameters=True)

        assert (output_dir / config_path.name).exists()
        assert (output_dir / "optuna_study.db").exists()
        assert (output_dir / "optuna_stop.txt").exists()
        check_num_outputs(output_dir / "0", 3, 5, 15, 3)
        check_num_outputs(output_dir / "1", 3, 5, 15, 3)
        assert not (output_dir / "2").exists()  # Only 2 trials should have run
