#!/bin/bash
#SBATCH --job-name=sysreq
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err
#SBATCH --nodes=1
#SBATCH --nodelist=n23-64-512-aragog,n23-64-512-buckbeak,n23-64-512-crookshanks,n23-64-512-dobby,n23-64-512-fawkes,n23-64-512-nagini,n23-64-1024-hedwig,n24-64-384-angel,n24-64-384-anya,n24-64-384-darla,n24-64-384-drusilla,n24-64-384-lorne,n24-64-384-spike
#SBATCH --gpus=a100:1
#SBATCH --partition=gpu
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G

# How many CPUs and how much host RAM does training need? One training run (`main.py --train`, controller and causal
# GAN) of the reference model in causal_gan.cfg, with the job's cgroup sampled every second. Vary the resources on the
# command line, from this directory:
#
#   sbatch --cpus-per-task=4 --mem=48G run.sh
#
# Slurm CPUs are hardware threads on this cluster (2 per physical core). OMP_NUM_THREADS is the CPU count minus 2 (at
# least 1), leaving two CPUs for the two DataLoader workers; TORCHINDUCTOR_COMPILE_THREADS is the CPU count.
#
# Writes results/<RUN>/ (RUN defaults to c<CPUs>-m<memory limit in GiB>):
#   environment.txt   node, CPUs, limits, thread settings, start time
#   host-usage.csv    every second: job cgroup memory.current and memory.stat anon/file/kernel/shmem (bytes),
#                     cpu.stat usage_usec
#   host-summary.txt  at exit: exit status, memory.peak, memory.max, memory.events, cpu.stat
#   gpu-usage.csv     nvidia-smi memory.used (MiB) every second
#   train.log         the training log (DEBUG, with the time of every step)
# Afterwards: python analyze.py (see README.md).

set -euo pipefail

export CODE_ROOT="${CODE_ROOT:-/mnt/shared/scratch/mmicik/private/Geneformer/simulation/GRouNdScale}"
export CONFIG="$CODE_ROOT/publication/system-requirements/${SYSREQ_CONFIG:-causal_gan.cfg}" # SYSREQ_CONFIG: another config here
source "$CODE_ROOT/scripts/common.sh" # container python(), $PYTHON, $MKTEMP; sets the thread counts to 8

# The container only sees the working directory, which is below CODE_ROOT, but not src/ next to it.
export APPTAINER_BIND="${APPTAINER_BIND:+$APPTAINER_BIND,}$CODE_ROOT"
export GROUNDSCALE_LOGLEVEL=DEBUG
export GROUNDSCALE_NO_TQDM=1
export PYTHONUNBUFFERED=1

CPUS="${SLURM_CPUS_PER_TASK:-$(nproc)}"
export OMP_NUM_THREADS=$((CPUS > 3 ? CPUS - 2 : 1))
export TORCHINDUCTOR_COMPILE_THREADS="$CPUS"

# The job cgroup (cgroup v2): the batch step's cgroup cut before /step_. Slurm sets the memory limit here.
CGROUP_PATH="$(cut -d: -f3 /proc/self/cgroup)"
JOB_CGROUP="/sys/fs/cgroup${CGROUP_PATH%%/step_*}"
if [[ ! -f "$JOB_CGROUP/memory.stat" || ! -f "$JOB_CGROUP/cpu.stat" ]]; then
    echo "Error: no cgroup v2 memory.stat and cpu.stat in $JOB_CGROUP" >&2
    exit 1
fi
MEMORY_MAX="$(<"$JOB_CGROUP/memory.max")"
if [[ "$MEMORY_MAX" == max ]]; then
    MEMORY_GIB=unlimited
else
    MEMORY_GIB=$((MEMORY_MAX / 1024 / 1024 / 1024))
fi

RUN="${RUN:-c${CPUS}-m${MEMORY_GIB}}"
export OUT_DIR="results/$RUN"
if [[ -e "$OUT_DIR" ]]; then
    echo "Error: $OUT_DIR exists; remove it or set RUN" >&2
    exit 1
fi
mkdir -p "$OUT_DIR"

{
    echo "run=$RUN"
    echo "job_id=${SLURM_JOB_ID:-}"
    echo "host=$HOSTNAME"
    echo "cpu_model=$(lscpu | sed -n 's/^Model name:[[:space:]]*//p')"
    echo "slurm_cpus=$CPUS"
    echo "cpus_allowed=$(<"$JOB_CGROUP/cpuset.cpus.effective")"
    echo "memory_max_bytes=$MEMORY_MAX"
    echo "omp_num_threads=$OMP_NUM_THREADS"
    echo "torchinductor_compile_threads=$TORCHINDUCTOR_COMPILE_THREADS"
    echo "job_cgroup=$JOB_CGROUP"
    echo "git_commit=$(git -C "$CODE_ROOT" rev-parse HEAD)"
    echo "start_epoch=$(date +%s.%N)"
    echo "timezone=$(date +%Z%z)"
} > "$OUT_DIR/environment.txt"

sample_host() {
    echo "epoch,memory_current,anon,file,kernel,shmem,cpu_usage_usec"
    while true; do
        printf '%s,%s,%s,%s\n' \
            "$(date +%s.%N)" \
            "$(<"$JOB_CGROUP/memory.current")" \
            "$(awk '$1 == "anon" {a = $2} $1 == "file" {f = $2} $1 == "kernel" {k = $2} $1 == "shmem" {s = $2}
                    END {printf "%s,%s,%s,%s", a, f, k, s}' "$JOB_CGROUP/memory.stat")" \
            "$(awk '$1 == "usage_usec" {print $2}' "$JOB_CGROUP/cpu.stat")"
        sleep 1
    done
}

PIDS=()
STATUS_FILE="$OUT_DIR/host-summary.txt"
on_exit() {
    local status=$?
    sleep 2 # one more host sample after the training process has ended
    for pid in "${PIDS[@]}"; do
        kill "$pid" 2>/dev/null || true
    done
    {
        echo "exit_status=$status"
        echo "end_epoch=$(date +%s.%N)"
        echo "memory_peak_bytes=$(<"$JOB_CGROUP/memory.peak")"
        echo "memory_max_bytes=$(<"$JOB_CGROUP/memory.max")"
        sed 's/^/memory_events_/; s/ /=/' "$JOB_CGROUP/memory.events"
        sed 's/^/cpu_stat_/; s/ /=/' "$JOB_CGROUP/cpu.stat"
    } > "$STATUS_FILE"
    # Checkpoints, UMAPs and TensorBoard logs of the short run are not results, also after a failure.
    # KEEP_OUTPUTS=1 keeps them.
    if [[ "${KEEP_OUTPUTS:-0}" != "1" ]]; then
        find "$OUT_DIR" -mindepth 1 -maxdepth 1 \
            ! -name environment.txt ! -name host-usage.csv ! -name host-summary.txt ! -name gpu-usage.csv \
            ! -name train.log ! -name "$(basename "$CONFIG")" \
            -exec rm -rf {} +
    fi
    rm -rf "$MKTEMP"
    exit "$status"
}
trap on_exit EXIT

sample_host > "$OUT_DIR/host-usage.csv" &
PIDS+=($!)

# nvidia-smi of the host if it has one, else the container's
if command -v nvidia-smi > /dev/null; then
    SMI=(nvidia-smi)
else
    eval "SMI=(${PYTHON% python} nvidia-smi)"
fi
"${SMI[@]}" --query-gpu=timestamp,memory.used --format=csv,noheader,nounits -lms 1000 > "$OUT_DIR/gpu-usage.csv" &
PIDS+=($!)

python "$CODE_ROOT/src/main.py" --config "$CONFIG" --train 2>&1 | tee "$OUT_DIR/train.log"
