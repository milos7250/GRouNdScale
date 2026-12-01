# system-requirements: CPUs and host RAM needed for training

How many CPU cores and how much host RAM does one training run (`main.py --train`: causal controller, then causal
GAN) need? The GPU side is measured elsewhere (`../target-gene-num`, `../compile-overhead`). The results feed the
"System requirements" section of `docs/installation.rst` and of the README.

## Why a new measurement

Slurm accounting only gives an upper bound. Every single training run since 2026-06 (PBMC68k with 17,789 genes, the
paper-v3/v4 models and their larger variants, Arabidopsis) finished inside a 24 GB limit with 16 Slurm CPUs. But:

- `sacct`'s `MaxRSS` (28–39 GB for those jobs, above their 24 GB limit) cannot be used. The cluster uses
  `JobAcctGatherType=jobacct_gather/linux`, which adds up the RSS of every process of the job: the training process,
  its 2 DataLoader workers and the TorchInductor compile workers. These share most of their pages (libraries, the
  forked data), so the sum counts them several times.
- The limit is enforced by the job cgroup (cgroup v2), and a run that exceeds it ends as `OUT_OF_MEMORY` (as
  hyperparameter searches did at 24 GB). So the real peak of those runs was below 24 GB, but not how far below.
- Their average CPU use over 12–46 h was only 1.1–1.3 Slurm CPUs, while short runs, where compilation dominates,
  averaged 7–15.

## Design

- **Reference model** (`causal_gan.cfg`): an average model, not the largest one, because the docs state minimum
  requirements. F = 1000 TFs, G = 9000 targets, k = 15 (the G = 9000 graph and data of `../target-gene-num`: 66,579
  training and 1,000 validation PBMC68k cells, 10,000 genes), B = 1024, 5 critic iterations, d = 2, w = 1, n = 1;
  controller 256 512 1024 / 1024 512 256 at B = 128. The controller is trained too, as in a run from scratch.
- **Short runs**: 1000 controller and 500 generator steps, compiled (the default). Every hook runs once, at the last
  step of each phase: the UMAP fit (before the loop), the UMAP plot, the Random Forest AUROC and the checkpoint. The
  compilation caches are per job (`scripts/common.sh`), so every run compiles from scratch, like a first run.
- **Threads**: `OMP_NUM_THREADS` = Slurm CPUs − 2 (at least 1), leaving two CPUs for the two DataLoader workers
  (`src/sc_dataset.py`); `TORCHINDUCTOR_COMPILE_THREADS` = Slurm CPUs. The Random Forest of the AUROC hook always uses
  `n_jobs=8` (`src/evaluation/data_quality.py`).
- **Slurm CPUs are hardware threads** on this cluster (`TaskPluginParam=threads`): 16 CPUs are both threads of 8
  physical cores (e.g. `cpus_allowed=24-31,88-95`).
- **Measurements** (`run.sh`), outside the container, every second, of the job cgroup:
  - memory: `memory.current` and `memory.stat` `anon`, `file`, `kernel`, `shmem`. The memory the job cannot do
    without is **anon + shmem + kernel**: before the kernel kills a process at the limit it drops page cache, the rest
    of `file` (the container image, the data files, the outputs). `memory.current` and `memory.peak` include that cache
    and overstate the need. DataLoader batches travel through `/dev/shm` and are in `shmem`.
  - CPU: `cpu.stat` `usage_usec`, i.e. CPUs busy per second of wall time.
  - at exit: `memory.peak`, `memory.max`, `memory.events` (`oom_kill`), `cpu.stat`.
  - GPU memory with `nvidia-smi` every second, and the training log at DEBUG level, which has the time of every step.
- **Runs**: a CPU sweep at a 48 GB limit with 16, 8, 4 and 2 Slurm CPUs (8, 4, 2 and 1 physical cores). Then a RAM
  check: the measured peak plus about 15%, rounded up, must finish without an OOM kill, and about 80% of the peak must
  be killed (which shows that anon + shmem + kernel is the quantity that matters).

## Running

```bash
cd publication/system-requirements
sbatch --cpus-per-task=16 --mem=48G run.sh    # likewise 8, 4, 2
sbatch --cpus-per-task=<n> --mem=<m>G run.sh  # the RAM check
python analyze.py                             # any Python 3.10+; reads whatever has finished
```

`run.sh` writes `results/c<CPUs>-m<limit in GiB>/` (`RUN=<name>` to choose another name, `SYSREQ_CONFIG=<file>` for
another config in this directory, `KEEP_OUTPUTS=1` to keep checkpoints, UMAPs and TensorBoard logs):

| File | Content |
|---|---|
| `environment.txt` | node, CPU model, Slurm CPUs and the CPUs they are, memory limit, thread settings, commit, start time |
| `host-usage.csv` | every second: `memory.current`, `anon`, `file`, `kernel`, `shmem` (bytes), `cpu_usage_usec` |
| `host-summary.txt` | exit status, `memory.peak`, `memory.max`, `memory.events`, `cpu.stat` |
| `gpu-usage.csv` | `nvidia-smi` timestamp and memory used (MiB) |
| `train.log` | the training log (git-ignored) |
| `run-summary.json` | written by `analyze.py` |

`analyze.py` reads the log for the start-up (imports, data, UMAP fit), the warm-up (steps 0 and 1, which compile),
the step time from step 10 on (mean and median; the data loading is inside the step) and the time of the last
step's hooks. It splits each phase into start-up, warm-up, steps and hooks, and gives the peak memory and mean CPUs
busy of each. From the times it projects a full run (200k controller and 500k generator steps, Random Forest AUROC
every 5000, UMAP plot and checkpoint every 50000 steps, as in `../pbmc-full-genome`), which shows what fewer CPUs
cost in hours. It writes `results/<run>/run-summary.json` and `summary.csv`, and prints a table.

## Results (Slurm jobs 40434048-40434995, 2026-11-25, commit 56bd9d0 with the uncommitted changes of `dedup`)

Six runs finished and one was stopped by the OOM killer as intended. They ran on n23-64-512-crookshanks, -buckbeak
and -hedwig (2 x AMD EPYC 7543, A100-SXM4-80GB). `summary.csv` has every column, `results/<run>/run-summary.json`
the windows.

| Run | Slurm CPUs (cores) | Limit | Peak anon+shmem+kernel | `memory.peak` | Compile, min | Generator step | Projected full run |
|---|---:|---:|---:|---:|---:|---:|---:|
| `c16-m48` | 16 (8) | 48 GiB | 11.54 GiB | 15.56 GiB | 14.2 | 628 ms | 90.0 h |
| `c8-m48` | 8 (4) | 48 GiB | 10.82 GiB | 14.93 GiB | 16.3 | 624 ms | 88.5 h |
| `c4-m48` | 4 (2) | 48 GiB | 10.50 GiB | 14.55 GiB | 20.8 | 628 ms | 89.3 h |
| `c2-m48` | 2 (1) | 48 GiB | 11.29 GiB | 15.48 GiB | 29.1 | 631 ms | 90.2 h |
| `c16-m16` | 16 (8) | 16 GiB | 11.54 GiB | 15.67 GiB | 14.2 | 632 ms | 90.5 h |
| `c16-m9` | 16 (8) | 9 GiB | 9.00 GiB (killed) | 9.00 GiB | | | |

"Compile" is the warm-up (steps 0 and 1) plus the first validation-loss summary (it compiles the validation graph) of
both phases. The full run is projected for 200k controller and 500k generator steps (see Running).

### Host memory

- The peak is 10.5-11.5 GiB of anon + shmem + kernel, at every CPU count. Most of it is anonymous memory of the
  training process and its workers (10.8 GiB anon at 16 CPUs); shmem (DataLoader batches) is 0.44 GiB and kernel
  memory 0.36-0.39 GiB. The dataset itself is small: 20.8 M nonzeros in the training CSR, about 0.17 GB.
- It is reached in the hooks at the end of the generator phase (checkpoint, generating the validation cells, UMAP,
  Random Forest AUROC), or, with 2 CPUs, at the generator's first validation summary. Compiling the generator
  reaches 9.0-11.0 GiB, the controller phase at most 7.2 GiB.
- **16 GiB is enough**: `c16-m16` finished with no OOM event and the same peak as at 48 GiB (11.54 GiB). The kernel
  kept the page cache within the limit (`memory.peak` 15.67 GiB).
- **9 GiB is not**: `c16-m9` was OOM-killed (2 kills, exit 137) 17 s into the compilation of the generator, at 9.00
  GiB of anon + shmem + kernel. The cgroup has no swap (`memory.swap.max` = 0), so this is the quantity that limits
  a run, as assumed.
- A full-length run holds more than these short runs in only one place: the list of per-step losses, which is never
  cleared. It costs 760 bytes per causal GAN step and 448 per controller step (`tracemalloc`), 0.35 + 0.08 GiB for
  500k + 200k steps. The recommended 16 GB leaves 4 GiB above the 12 GiB this adds up to.

### CPUs

- Steady training keeps about one CPU busy (1.11-1.14 CPUs during the generator steps at every CPU count), and the
  generator step time is the same within 1.5% from 2 to 16 CPUs (624-632 ms, with no trend). A batch of 1024 cells takes one
  DataLoader worker 36 ms to assemble on one core (73 ms with 17,789 genes), far below the step time even of small
  models (96 ms at G = 1000 in `../target-gene-num`), so the two workers keep up on two CPUs.
- Fewer CPUs lengthen the compilation (14 min at 16 CPUs, 29 min at 2) and the hooks (Random Forest AUROC with
  `n_jobs=8`, UMAP; 60 s against 118 s at the end of the generator phase). Projected over a full run these are below
  1%: 88.5-90.5 h at every CPU count.
- Compilation uses every CPU it gets only for short bursts (largest 10 s mean = the CPU count), but averages 2-4 CPUs
  over its duration.
- The controller steps (B = 128, about 25 ms) were slower with 16 CPUs (39 ms, `OMP_NUM_THREADS` = 14) than with 2-8
  (21-27 ms), also on the same node (crookshanks: 28 ms with 8 CPUs). Too many OpenMP threads for a small step is
  the likely cause; it was not investigated. It adds about 0.7 h to 200k controller steps.

### A hang

The first run with 8 CPUs (job 40434049, crookshanks; kept as `results/c8-m48-hang`) stopped making progress at the
generator's step 0 and used no CPU for 22 minutes before it was cancelled. The training process and the 8 compile
workers of TorchInductor's subprocess pool (recreated 7 minutes into the phase) were all waiting on futexes or pipes.
There was no Python stack tool in the container to see more. The rerun (40434991) on another node finished normally,
as did every other run, so it is a rare deadlock of the parallel compilation, not a resource limit.

### GPU

Every complete run peaked at 13,693 MiB in nvidia-smi (torch reserved 6.3 GiB in `../target-gene-num`, plus the
CUDA context and the ~5.8 GiB local-memory pool of `../compile-overhead`). According to `../compile-overhead`, the
G = 9000 model trains with 8 GiB free when `TORCHINDUCTOR_MAX_AUTOTUNE_GEMM_BACKENDS=ATEN` is set (20 steps, no
hooks).

### Disk

A causal GAN checkpoint of the reference model is 1.37 GB, a controller checkpoint 0.35 GB (2.24 GB and 0.60 GB for
the full-genome model of `../pbmc-full-genome`).

### Recommendation (in `docs/installation.rst` and the README)

Minimum: 2 cores, 16 GB RAM, 16 GB GPU memory (8 GB with the low-memory settings), 20 GB disk. Recommended: 4-8
cores, 32 GB RAM (every full-genome training run since 2026-06 finished within a 24 GB limit), 24 GB GPU memory or
more (17.9 GiB nvidia-smi at G = 16789), 50 GB disk. Hyperparameter optimisation needs more RAM: 48 GB for
`../pbmc-full-genome`, and 24 GB was not enough for the Arabidopsis searches.
