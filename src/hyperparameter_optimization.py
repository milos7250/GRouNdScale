import os
import re
from collections.abc import Callable
from copy import deepcopy
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar

from optuna import Trial, create_study
from optuna.pruners import HyperbandPruner
from optuna.study import Study
from optuna.trial import FrozenTrial, TrialState
from optunahub import load_module
from torch._dynamo import reset as dynamo_reset
from torch.cuda import empty_cache as empty_cuda_cache

from custom_parser import MyConfigParser
from loggers import setup_logger
from main import main
from randomness import random_seed

if TYPE_CHECKING:
    from optuna.samplers import BaseSampler

_T = TypeVar("_T", int, float, str)

logger = setup_logger("optuna")

SCALES = ("linear", "log", "log1m", "pow2")
"""Scales a range can name as its third element, e.g. "(16 2048 log)". See `suggest_from_tuple`."""

STEP_PATTERN = re.compile(r"step=([1-9][0-9]*)")
"""Optional fourth element of an integer range with a linear or log scale, e.g. "(256 2048 log step=128)": only
multiples of the step are sampled."""

LOG_SCALED_KEYS = frozenset({"critic iterations", "labeler and antilabeler training intervals", "lambda"})
"""Options sampled log-uniformly when their range names no scale, because they act multiplicatively."""

BATCH_SIZE_SCALE = "log step=128"
"""Scale and step of a batch-size range that names no scale: log-spaced multiples of 128. Batch sizes that are odd, or
divisible by only a small power of 2, make the compiled causal generator up to ~12% slower per cell
(publication/batch-align)."""

LOG1M_SCALED_KEYS = frozenset({"beta1", "beta2"})
"""Options whose 1 - x is sampled log-uniformly when their range names no scale: Adam's betas, whose averaging horizon
is 1 / (1 - beta)."""


def default_scale(section: str, key: str) -> str:
    """
    Scale of a range that does not name one, possibly followed by a step (see `suggest_from_tuple`).

    Parameters
    ----------
    section
        The "HO ..." section of the range, e.g. "HO Learning Rate".
    key
        The option of the range, e.g. "generator initial".

    Returns
    -------
    str
        "log" for learning rates (every option of an "HO ... Learning Rate" section) and for `LOG_SCALED_KEYS`,
        `BATCH_SIZE_SCALE` for "batch size", "log1m" for `LOG1M_SCALED_KEYS`, and "linear" for everything else, such
        as layer widths and latent dimensions.
    """
    key = key.lower()
    if section.lower().endswith("learning rate") or key in LOG_SCALED_KEYS:
        return "log"
    if key == "batch size":
        return BATCH_SIZE_SCALE
    if key in LOG1M_SCALED_KEYS:
        return "log1m"
    return "linear"


def suggest_from_tuple(
    str_tuple: str,
    type_: type[_T],
    suggest_fun: Callable[..., _T],
    var_name: str,
    scale: str = "linear",
    **kwargs: Any,
) -> _T:
    """
    Used with optuna trials. Suggest a value from a tuple string representation using the provided suggest function
    (e.g., trial.suggest_int or trial.suggest_float). The _T needs to match the type of the suggest function.
    If both bounds are equal, the bound value is returned and the suggest function is not called.

    The tuple is "(minimum maximum)", "(minimum maximum scale)" or "(minimum maximum scale step=n)"; a scale given in
    the tuple overrides `scale`, step included:

    - "linear": uniform, with the step passed in the keyword arguments;
    - "log": log-uniform, e.g. batch sizes, "(16 2048 log)" (step 1 for integers and none for floats, as Optuna
      requires on a log scale);
    - "log1m": 1 - x log-uniform, for floats below 1 that lie close to 1, such as Adam's betas, "(0.9 0.9999 log1m)";
      the trial records the sampled 1 - x as "1 - <var_name>";
    - "pow2": a power of 2 within the bounds, all of them equally likely, for integers only, e.g. "(256 2048 pow2)"
      gives 256, 512, 1024 or 2048; the trial records the exponent as "log2 <var_name>".

    "step=n", with n a positive integer, after a linear or log scale restricts an integer range to the multiples of n
    within the bounds: "(256 2048 log step=128)" gives 256, 384, 512, ..., 2048 with each factor of 2 equally likely,
    and "(64 1024 linear step=64)" gives 64, 128, ..., 1024, all equally likely. The trial records the multiplier as
    "<var_name> / <n>".

    Parameters
    ----------
    str_tuple
        String representation of a tuple, e.g. "(0.1 1.0)" or "(16 2048 log)".
    type_
        The type of the values inside the tuple.
    suggest_fun
        Function to suggest a value from the given range. The type of the suggested value needs to match _T.
    var_name
        Name of the variable to suggest. Used in the suggest function.
    scale
        Scale used when the tuple names none, one of `SCALES`, possibly followed by "step=<n>" (see `default_scale`).
    **kwargs
        Additional keyword arguments to pass to the suggest function.

    Returns
    -------
    _T
        Suggested value of the specified type, e.g., 0.5.
    """
    elements = str_tuple.strip("()").split()
    if len(elements) not in (2, 3, 4):
        raise ValueError(f"Invalid tuple string: {str_tuple}")
    scale, *step = elements[2:] or scale.split()
    if scale not in SCALES:
        raise ValueError(f"Unknown scale {scale!r} in {str_tuple}, expected one of: {', '.join(SCALES)}")
    multiple = None
    if step:
        match = STEP_PATTERN.fullmatch(step[0]) if len(step) == 1 else None
        if match is None:
            raise ValueError(f"Expected step=<n>, with n a positive integer, after the scale in {str_tuple}")
        multiple = int(match[1])
    bounds = (type_(elements[0]), type_(elements[1]))
    if bounds[0] == bounds[1]:
        return bounds[0]
    elif issubclass(type_, (float, int)) and float(bounds[0]) > float(bounds[1]):
        bounds = (bounds[1], bounds[0])
    if multiple is not None:
        if scale not in ("linear", "log") or not issubclass(type_, int):
            raise ValueError(f"step=<n> needs integer bounds and a linear or log scale: {str_tuple}")
        # Multipliers from ceil(minimum / n) to floor(maximum / n), at least 1 on a log scale
        low, high = -(-bounds[0] // multiple), bounds[1] // multiple
        if scale == "log":
            low = max(low, 1)
        if low > high:
            raise ValueError(f"No {'positive ' if scale == 'log' else ''}multiple of {multiple} in {str_tuple}")
        kwargs |= {"log": scale == "log", "step": 1}
        return type_(multiple * suggest_fun(f"{var_name} / {multiple}", low, high, **kwargs))
    if scale == "log":
        kwargs |= {"log": True, "step": 1 if issubclass(type_, int) else None}
    elif scale == "log1m":
        if not issubclass(type_, float) or not float(bounds[1]) < 1:
            raise ValueError(f"log1m needs float bounds below 1: {str_tuple}")
        kwargs |= {"log": True, "step": None}
        return type_(1 - suggest_fun(f"1 - {var_name}", 1 - bounds[1], 1 - bounds[0], **kwargs))
    elif scale == "pow2":
        if not issubclass(type_, int) or bounds[0] < 1:
            raise ValueError(f"pow2 needs positive integer bounds: {str_tuple}")
        # Exponents from ceil(log2(minimum)) to floor(log2(maximum))
        low, high = (bounds[0] - 1).bit_length(), bounds[1].bit_length() - 1
        if low > high:
            raise ValueError(f"No power of 2 in {str_tuple}")
        kwargs |= {"log": False, "step": 1}
        return type_(2 ** suggest_fun(f"log2 {var_name}", low, high, **kwargs))
    return suggest_fun(var_name, bounds[0], bounds[1], **kwargs)


def suggest_list_from_tuples(
    str_list: str,
    type_: type[_T],
    suggest_fun: Callable[..., _T],
    var_name: str,
    scale: str = "linear",
    **kwargs: Any,
) -> list[_T]:
    """
    Used with optuna trials. Suggests list of values from a string representation of tuples using the provided suggest
    function (e.g., trial.suggest_int or trial.suggest_float). The _T needs to match the type of the suggest
    function.

    Parameters
    ----------
    str_list
        String representation of a list of tuples, e.g. "(0.1 1.0) (0.2 1.1)" or "(16 32 linear) (32 48 linear)".
        Note: No enclosing brackets. Each tuple may name its own scale (see `suggest_from_tuple`).
    type_
        The type of the values inside the tuple.
    suggest_fun
        Function to suggest a value from the given range. The type of the suggested value needs to match _T.
    var_name
        Name of the variable to suggest. Used in the suggest function.
    scale
        Scale used for the tuples that name none, one of `SCALES`, possibly followed by "step=<n>".
    **kwargs
        Additional keyword arguments to pass to the suggest function.

    Returns
    -------
    list[_T]
        Suggested list of values of the specified type, e.g., [0.5, 1.0].
    """
    tuples = re.findall(r"\((.+? .+?)\)", str_list)
    return [
        suggest_from_tuple(tup, type_, suggest_fun, f"{var_name}_{i}", scale, **kwargs) for i, tup in enumerate(tuples)
    ]


def max_trial_callback(max_trials: int) -> Callable[[Study, FrozenTrial], None]:
    """
    Optuna callback to stop the study after reaching the maximum number of completed trials.

    Parameters
    ----------
    max_trials
        Maximum number of completed trials before stopping the study.

    Returns
    -------
    Callable
        Callback function to be used with Optuna.
    """

    def max_trial_callback(study: Study, trial: FrozenTrial) -> None:
        n_complete = len([t for t in study.trials if t.state == TrialState.COMPLETE])
        if n_complete >= max_trials:
            logger.info("Optuna study reached required number of completed trials, stopping optimization.")
            study.stop()

    return max_trial_callback


def manual_off_switch_callback(control_file_path: Path) -> Callable[[Study, FrozenTrial], None]:
    """
    Optuna callback to stop the study if first line of the control file reads as 'stop'.

    Parameters
    ----------
    control_file_path
        Path to the control file that acts as an off switch.

    Returns
    -------
    Callable
        Callback function to be used with Optuna.
    """

    if not control_file_path.exists():
        with open(control_file_path, "w") as f:
            f.write("# stop\n# To stop the Optuna hyperparameter optimization study, uncomment the first line.")

    def manual_off_switch_callback(study: Study, trial: FrozenTrial) -> None:
        if control_file_path.exists():
            with open(control_file_path, "r") as f:
                first_line = f.readline().strip()
            if first_line == "stop":
                setup_logger("optuna").info(
                    f"Manual off switch file detected at {control_file_path}, stopping Optuna optimization."
                )
                study.stop()

    return manual_off_switch_callback


def resolve_hyperparameters(cfg_parser: MyConfigParser, trial: Trial) -> Path:
    """
    Resolve the ranges of the "HO <section>" sections into values of <section> for one trial, and save the resolved
    config as <output directory>/<trial number>/config.cfg.

    A range is "(minimum maximum)", "(minimum maximum scale)" or "(minimum maximum scale step=n)"; a list of ranges,
    such as "(128 384 linear) (384 768 linear)", gives one value per range (e.g. one width per layer). Bounds written
    with ".", "e" or "E" give floats, all others integers. The scale is one of `SCALES`, and "step=n" keeps only the
    multiples of n (see `suggest_from_tuple`); a range without a scale uses `default_scale`. Options without a range
    keep the value of <section>.

    Parameters
    ----------
    cfg_parser
        The config with the "HO" sections.
    trial
        The Optuna trial that suggests the values.

    Returns
    -------
    Path
        Path of the resolved config of the trial.
    """

    def get_step(*, key: str, value: None = None, type_: type) -> int | None:
        if any(sub in key.lower() for sub in ["layer", "dim"]):
            return 16
        return 1 if type_ == int else None

    def float_or_int(
        *, key: None = None, value: str, trial: "Trial"
    ) -> "tuple[type[float], Callable[..., float]] | tuple[type[int], Callable[..., int]]":
        bounds = [number for tup in re.findall(r"\(([^()]*)\)", value) for number in tup.split()[:2]]  # not scales
        return (float, trial.suggest_float) if any(c in b for b in bounds for c in ".eE") else (int, trial.suggest_int)

    resolved_parser = deepcopy(cfg_parser)
    for section in cfg_parser.sections():
        if section.startswith("HO "):
            for key, value in cfg_parser.items(section):
                if value.startswith("(") and value.endswith(")") and key not in cfg_parser.defaults():
                    if value.count("(") == 1:
                        # Single tuple, suggest a single value
                        type_, suggest_func = float_or_int(value=value, trial=trial)
                        resolved_value = suggest_from_tuple(
                            value,
                            type_,
                            suggest_func,
                            key,
                            default_scale(section, key),
                            step=get_step(key=key, type_=type_),
                        )
                        resolved_parser.set(section[3:], key, str(resolved_value))
                    else:
                        # List of tuples, suggest a list of values
                        type_, suggest_func = float_or_int(value=value, trial=trial)
                        resolved_value = suggest_list_from_tuples(
                            value,
                            type_,
                            suggest_func,
                            key,
                            default_scale(section, key),
                            step=get_step(key=key, type_=type_),
                        )
                        resolved_parser.set(section[3:], key, " ".join([str(v) for v in resolved_value]))

    resolved_parser.set(
        "EXPERIMENT",
        "output directory",
        str(cfg_parser.getpath("EXPERIMENT", "output directory") / f"{trial.number}"),
    )
    resolved_parser_path = cfg_parser.getpath("EXPERIMENT", "output directory") / f"{trial.number}" / "config.cfg"
    resolved_parser.save_interpolated(resolved_parser_path)
    return resolved_parser_path


def optuna_trainer(cfg_parser: MyConfigParser) -> Callable[[], None]:
    def objective(trial: Trial) -> float:
        if worker_id_env := cfg_parser.get(
            "Hyperparameter Optimization", "worker id environment variable", fallback=None
        ):
            trial.set_user_attr("worker_id", os.getenv(worker_id_env, "0"))
        dynamo_reset()  # Reset Dynamo cache between trials to avoid reaching cache limits
        empty_cuda_cache()

        resolved_parser_path = resolve_hyperparameters(cfg_parser, trial=trial)
        return main(resolved_parser_path, train=True, trial=trial)

    AutoSampler: BaseSampler = load_module(package="samplers/auto_sampler").AutoSampler
    storage = cfg_parser.get("Hyperparameter Optimization", "storage", fallback=None)
    study = create_study(
        direction="minimize",
        storage=storage if storage else f"sqlite:///{cfg_parser.get('EXPERIMENT', 'output directory')}/optuna_study.db",
        study_name=cfg_parser.get("Hyperparameter Optimization", "study name", fallback="optuna_study"),
        sampler=AutoSampler(seed=random_seed),  # type: ignore
        # The max_resource should be equal to the maximum number of steps used in training. The min_resource refers
        # to minimum number of steps after which pruning can start. Here, we set it to maximum steps divided by 10
        # to allow pruning after 10% of training is done. The reduction_factor is set to 2 to create 5 brackets as
        # recommended in Optuna docs.
        # (https://optuna.readthedocs.io/en/stable/reference/generated/optuna.pruners.HyperbandPruner.html)
        pruner=HyperbandPruner(
            min_resource=cfg_parser.getint("Training", "maximum steps") // 100,
            max_resource=cfg_parser.getint("Training", "maximum steps"),
            reduction_factor=3,
        ),
        load_if_exists=True,
    )

    if len(study.get_trials(states=[TrialState.COMPLETE])) >= cfg_parser.getint(
        "Hyperparameter Optimization", "number of trials"
    ):
        logger.info("Optuna study already has required number of completed trials, skipping optimization.")
        return lambda: None

    return lambda: study.optimize(
        objective,
        gc_after_trial=True,
        callbacks=[
            max_trial_callback(max_trials=cfg_parser.getint("Hyperparameter Optimization", "number of trials")),
            manual_off_switch_callback(
                control_file_path=cfg_parser.getpath("EXPERIMENT", "output directory") / "optuna_stop.txt"
            ),
        ],
    )
