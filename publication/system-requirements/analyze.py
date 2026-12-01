#!/usr/bin/env python3
"""How many CPUs and how much host RAM does training need? Analyses the runs of run.sh.

Reads results/<run>/{environment.txt,host-usage.csv,host-summary.txt,gpu-usage.csv,train.log}. A run is one
`main.py --train` (causal controller, then causal GAN) of the reference model in causal_gan.cfg. For each run:

- host memory of the job cgroup. The memory that cannot be reclaimed is anon + shmem + kernel: the kernel drops page
  cache (the rest of `file`) before it kills a process, so `memory.current` and `memory.peak`, which include the page
  cache of the container image, the data and the outputs, overstate what the job needs. Peaks are given for the whole
  run and for each window (see WINDOWS).
- CPU use: CPUs busy (cgroup cpu.stat usage per second of wall time), mean per window and the largest 10 s mean.
- times from the training log: start-up (imports, data, UMAP fit), warm-up (steps 0 and 1, which compile), the step
  time from step 10 on (mean and median; the data loading is inside the step), and the hooks of the last step (Random
  Forest AUROC, UMAP plot, generating the cells and saving the checkpoint).
- the projected time of a full run (FULL_RUN) from these: start-up + warm-up + steps x mean step time + hooks.
- peak GPU memory (nvidia-smi, includes the CUDA context and the compile overhead).

Prints a table and writes results/<run>/run-summary.json and summary.csv (one row per run) next to this script.

Usage: python analyze.py [--results results]   (any Python 3.10+, no third-party packages)
"""

import argparse
import copy
import csv
import json
import re
import statistics
from datetime import datetime, timedelta, timezone
from itertools import pairwise
from pathlib import Path

GIB = 1024**3
DAY = 86_400
HERE = Path(__file__).resolve().parent

# Steps and hook frequencies of a full run: those of publication/pbmc-full-genome (200k controller and 500k generator
# steps; validation loss and Random Forest AUROC every 5000 steps, UMAP plot and checkpoint every 50000 steps).
FULL_RUN = {
    "controller": {"steps": 200_000, "summary_every": 5_000, "rf_every": 5_000, "plot_every": 50_000},
    "generator": {"steps": 500_000, "summary_every": 5_000, "rf_every": 5_000, "plot_every": 50_000},
}
PHASES = ("controller", "generator")
STEADY_FROM = 10  # first step counted in the step time
NEW_PHASE = {"events": {}, "steps": {}, "step_times": {}, "validations": []}

TIMESTAMP_RE = re.compile(r"^\[(\d{2}):(\d{2}):(\d{2})\]")
STEP_RE = re.compile(r"Step (\d+)/(\d+) completed in (\d+) milliseconds")
EVENTS = {
    "init": re.compile(r"Initializing training\.\.\."),
    "umap_init": re.compile(r"Initializing UMAP\.\.\."),
    "loop": re.compile(r"Starting training loop"),
    "validation": re.compile(r"Computing validation loss"),
    "umap_plot": re.compile(r"Generating UMAP plots"),
    "rf_start": re.compile(r"Computing Random Forest AUROC"),
    "rf_end": re.compile(r"Computed Random Forest AUROC"),
}


def read_key_values(path: Path) -> dict[str, str]:
    values = {}
    for line in path.read_text().splitlines():
        if "=" in line:
            key, value = line.split("=", 1)
            values[key.strip()] = value.strip()
    return values


def tz_from_offset(text: str) -> timezone:
    """timezone of `date +%Z%z` output such as GMT+0000 or BST+0100."""
    found = re.search(r"([+-])(\d{2})(\d{2})$", text)
    if not found:
        return timezone.utc
    sign = 1 if found.group(1) == "+" else -1
    return timezone(sign * timedelta(hours=int(found.group(2)), minutes=int(found.group(3))))


def parse_log(log: Path, start_epoch: float, tz: timezone) -> dict:
    """Event times (epoch seconds, 1 s resolution) and step times of each phase. Rich prints a timestamp only when it
    changes, so a line without one has the time of the last line with one."""
    midnight = datetime.fromtimestamp(start_epoch, tz).replace(hour=0, minute=0, second=0, microsecond=0).timestamp()
    phases: list[dict] = []
    pending: dict = copy.deepcopy(NEW_PHASE)  # events before the loop of a phase starts
    current_time: float | None = None
    previous_tod: int | None = None
    rollover = 0
    for line in log.read_text(errors="replace").splitlines():
        found = TIMESTAMP_RE.match(line)
        if found:
            tod = int(found.group(1)) * 3600 + int(found.group(2)) * 60 + int(found.group(3))
            if previous_tod is not None and previous_tod - tod > DAY / 2:
                rollover += DAY
            previous_tod = tod
            current_time = midnight + tod + rollover
        if current_time is None:
            continue
        phase = phases[-1] if phases else None
        step = STEP_RE.search(line)
        if step and phase is not None:
            number = int(step.group(1))
            phase["max_steps"] = int(step.group(2))
            phase["steps"][number] = int(step.group(3))
            phase["step_times"][number] = current_time
            continue
        for name, pattern in EVENTS.items():
            if not pattern.search(line):
                continue
            if name == "init":
                pending = copy.deepcopy(NEW_PHASE)
                pending["events"]["init"] = current_time
            elif name == "umap_init":
                pending["events"]["umap_init"] = current_time
            elif name == "loop":
                pending["events"]["loop"] = current_time
                phases.append(pending)
                pending = copy.deepcopy(NEW_PHASE)
            elif name == "validation" and phase is not None and phase["steps"]:
                phase["validations"].append(max(phase["steps"]))  # the summary hook of this step
            elif phase is not None:
                phase["events"].setdefault(name, current_time)  # the hooks of the last step: the first ones
    return {"phases": phases, "last_time": current_time}


def read_host(path: Path) -> list[dict]:
    rows = []
    with path.open() as handle:
        for row in csv.DictReader(handle):
            try:
                rows.append({key: float(value) for key, value in row.items()})
            except (TypeError, ValueError):
                continue  # a row cut off by the end of the job
    for previous, row in pairwise(rows):
        elapsed = row["epoch"] - previous["epoch"]
        row["cpus"] = (row["cpu_usage_usec"] - previous["cpu_usage_usec"]) / 1e6 / elapsed if elapsed > 0 else 0.0
    if rows:
        rows[0]["cpus"] = 0.0
    for row in rows:
        row["unreclaimable"] = row["anon"] + row["shmem"] + row["kernel"]
    return rows


def read_gpu(path: Path, tz: timezone) -> list[tuple[float, float]]:
    samples = []
    if not path.exists():
        return samples
    for line in path.read_text().splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != 2:
            continue
        try:
            moment = datetime.strptime(parts[0], "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=tz).timestamp()
            samples.append((moment, float(parts[1])))
        except ValueError:
            continue
    return samples


def first_summary(phase: dict) -> int | None:
    """The step of the first validation-loss summary before the last step: it compiles the validation graph."""
    times = phase["step_times"]
    early = [step for step in phase["validations"] if step + 1 in times]
    return early[0] if early else None


def windows(log: dict, host: list[dict], summary_end: float) -> list[tuple[str, float, float]]:
    """(name, start, end) of the parts of a run: start-up, warm-up (steps 0-1), the first summary (it compiles), the
    steps after it, the hooks of the last step."""
    result = []
    start = host[0]["epoch"] if host else 0.0
    for name, phase in zip(PHASES, log["phases"]):
        events, times = phase["events"], phase["step_times"]
        loop = events["loop"]
        result.append((f"{name} start-up", start, loop))
        warm_end = times.get(1, loop)
        result.append((f"{name} warm-up", loop, warm_end))
        last_time = times[max(times)] if times else warm_end
        steps_start = times.get(STEADY_FROM, warm_end)
        summary = first_summary(phase)
        if summary is not None:
            result.append((f"{name} first summary", times[summary], times[summary + 1]))
            steps_start = times[summary + 1]
        result.append((f"{name} steps", steps_start, last_time))
        hooks_end = events.get("rf_end", last_time)
        result.append((f"{name} hooks", last_time, hooks_end))
        start = hooks_end
    result.append(("end", start, summary_end))
    return result


def in_window(rows: list[dict], start: float, end: float) -> list[dict]:
    # Samples are 1 s apart and log times have 1 s resolution: widen by a second on both sides.
    return [row for row in rows if start - 1 <= row["epoch"] <= end + 1]


def analyse(run_dir: Path) -> dict:
    environment = read_key_values(run_dir / "environment.txt")
    summary_path = run_dir / "host-summary.txt"
    host_summary = read_key_values(summary_path) if summary_path.exists() else {}
    tz = tz_from_offset(environment.get("timezone", ""))
    start_epoch = float(environment["start_epoch"])
    host = read_host(run_dir / "host-usage.csv")
    log = parse_log(run_dir / "train.log", start_epoch, tz)
    gpu = read_gpu(run_dir / "gpu-usage.csv", tz)
    end_epoch = float(host_summary.get("end_epoch", host[-1]["epoch"] if host else start_epoch))

    memory_max = environment.get("memory_max_bytes", "max")
    result: dict = {
        "run": environment.get("run", run_dir.name),
        "job_id": environment.get("job_id"),
        "host": environment.get("host"),
        "slurm_cpus": int(environment["slurm_cpus"]),
        "memory_limit_gib": None if memory_max == "max" else round(int(memory_max) / GIB, 2),
        "omp_num_threads": int(environment["omp_num_threads"]),
        "compile_threads": int(environment["torchinductor_compile_threads"]),
        "exit_status": int(host_summary["exit_status"]) if "exit_status" in host_summary else None,
        "oom_kills": int(host_summary.get("memory_events_oom_kill", 0)),
        "completed_phases": sum(
            1 for phase in log["phases"] if phase.get("max_steps") in phase["steps"] and "rf_end" in phase["events"]
        ),
        "wall_time_min": round((end_epoch - start_epoch) / 60, 2),
    }
    if host:
        peak = max(host, key=lambda row: row["unreclaimable"])
        result |= {
            "peak_unreclaimable_gib": round(peak["unreclaimable"] / GIB, 3),
            "peak_anon_gib": round(max(row["anon"] for row in host) / GIB, 3),
            "peak_shmem_gib": round(max(row["shmem"] for row in host) / GIB, 3),
            "peak_kernel_gib": round(max(row["kernel"] for row in host) / GIB, 3),
            "peak_memory_current_gib": round(max(row["memory_current"] for row in host) / GIB, 3),
            "cpu_time_min": round((host[-1]["cpu_usage_usec"] - host[0]["cpu_usage_usec"]) / 6e7, 2),
        }
        cpus = [row["cpus"] for row in host[1:]]
        if len(cpus) >= 10:
            result["peak_10s_cpus"] = round(max(sum(cpus[i : i + 10]) / 10 for i in range(len(cpus) - 9)), 2)
    if "memory_peak_bytes" in host_summary:
        result["memory_peak_gib"] = round(int(host_summary["memory_peak_bytes"]) / GIB, 3)
    if gpu:
        result["peak_gpu_mib"] = max(used for _, used in gpu)

    result["windows"] = {}
    for name, start, end in windows(log, host, end_epoch):
        rows = in_window(host, start, end)
        if not rows:
            continue
        result["windows"][name] = {
            "seconds": round(end - start),
            "peak_unreclaimable_gib": round(max(row["unreclaimable"] for row in rows) / GIB, 3),
            "mean_cpus": round(statistics.fmean(row["cpus"] for row in rows), 2),
        }
    if host and result["windows"]:
        peak_time = peak["epoch"]
        result["peak_unreclaimable_window"] = next(
            (name for name, start, end in windows(log, host, end_epoch) if start - 1 <= peak_time <= end + 1), None
        )

    projected = 0.0
    complete = True
    for name, phase in zip(PHASES, log["phases"]):
        events, steps, times = phase["events"], phase["steps"], phase["step_times"]
        steady = [ms for number, ms in steps.items() if number >= STEADY_FROM]
        info: dict = {
            "startup_s": round(events["loop"] - events.get("init", start_epoch)),
            "umap_fit_s": round(events["loop"] - events["umap_init"]) if "umap_init" in events else None,
            "warmup_s": round((steps.get(0, 0) + steps.get(1, 0)) / 1000, 1),
            "steps": len(steps),
        }
        # Validation-loss summaries: the time from their step to the next one, minus that next step's own time
        summary_costs = [
            max(0.0, times[step + 1] - times[step] - steps[step + 1] / 1000)  # below 1 s: within the log resolution
            for step in phase["validations"]
            if step + 1 in times
        ]
        if summary_costs:
            info["first_summary_s"] = round(summary_costs[0])
        if len(summary_costs) > 1:
            info["later_summary_s"] = round(statistics.fmean(summary_costs[1:]), 1)
        if steady:
            info["step_mean_ms"] = round(statistics.fmean(steady), 1)
            info["step_median_ms"] = round(statistics.median(steady), 1)
        last = phase.get("max_steps")
        if last in times and "rf_end" in events:
            info["hooks_s"] = round(events["rf_end"] - times[last])
            if "rf_start" in events:
                info["rf_auroc_s"] = round(events["rf_end"] - events["rf_start"])
            if "umap_plot" in events and "rf_start" in events:
                info["umap_plot_s"] = round(events["rf_start"] - events["umap_plot"])
        result[name] = info

        full = FULL_RUN[name]
        if steady and "hooks_s" in info and "rf_auroc_s" in info:
            rf = info["rf_auroc_s"]
            other_hooks = info["hooks_s"] - rf  # generating the cells, UMAP plot and checkpoint
            summaries = full["steps"] // full["summary_every"]
            later_summary = info.get("later_summary_s", info.get("first_summary_s", 0))
            projected += (
                info["startup_s"]
                + info["warmup_s"]
                + info.get("first_summary_s", 0)
                + (summaries - 1) * later_summary
                + full["steps"] * info["step_mean_ms"] / 1000
                + full["steps"] // full["rf_every"] * rf
                + full["steps"] // full["plot_every"] * other_hooks
            )
        else:
            complete = False
    if complete and len(log["phases"]) == len(PHASES):
        result["projected_full_run_h"] = round(projected / 3600, 2)
    return result


COLUMNS = [
    ("run", "run"),
    ("slurm_cpus", "CPUs"),
    ("memory_limit_gib", "limit GiB"),
    ("exit_status", "exit"),
    ("oom_kills", "OOM kills"),
    ("completed_phases", "phases done"),
    ("peak_unreclaimable_gib", "peak anon+shmem+kernel GiB"),
    ("peak_unreclaimable_window", "at"),
    ("memory_peak_gib", "memory.peak GiB"),
    ("peak_10s_cpus", "peak CPUs (10 s)"),
    ("generator steps mean_cpus", "CPUs busy, generator steps"),
    ("controller warmup_s", "controller warm-up s"),
    ("generator warmup_s", "generator warm-up s"),
    ("generator first_summary_s", "generator first summary s"),
    ("controller step_mean_ms", "controller step ms"),
    ("generator step_mean_ms", "generator step ms"),
    ("generator rf_auroc_s", "RF AUROC s"),
    ("projected_full_run_h", "full run h"),
    ("peak_gpu_mib", "GPU MiB"),
]


def flat(result: dict, key: str):
    if key in result:
        return result[key]
    head, _, tail = key.partition(" ")
    if head in PHASES:
        if tail.endswith("mean_cpus"):
            return result.get("windows", {}).get(f"{head} {tail.split()[0]}", {}).get("mean_cpus")
        return result.get(head, {}).get(tail)
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--results", type=Path, default=HERE / "results")
    args = parser.parse_args()

    results = []
    for run_dir in sorted(path for path in args.results.iterdir() if (path / "environment.txt").exists()):
        result = analyse(run_dir)
        (run_dir / "run-summary.json").write_text(json.dumps(result, indent=2) + "\n")
        results.append(result)
    results.sort(key=lambda result: (-(result["memory_limit_gib"] or 1e9), -result["slurm_cpus"]))

    with (HERE / "summary.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([key for key, _ in COLUMNS])
        for result in results:
            writer.writerow([flat(result, key) for key, _ in COLUMNS])

    print("| " + " | ".join(title for _, title in COLUMNS) + " |")
    print("|" + "---|" * len(COLUMNS))
    for result in results:
        print(
            "| " + " | ".join("" if (value := flat(result, key)) is None else str(value) for key, _ in COLUMNS) + " |"
        )
    for result in results:
        print(f"\n{result['run']}: windows")
        for name, window in result.get("windows", {}).items():
            print(
                f"  {name:26s} {window['seconds']:6d} s  peak {window['peak_unreclaimable_gib']:6.2f} GiB"
                f"  CPUs busy {window['mean_cpus']:5.2f}"
            )


if __name__ == "__main__":
    main()
