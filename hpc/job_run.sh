#!/bin/bash
# Run one spartan-lcl-sims simulation on the shared QOS of Perlmutter's CPU nodes. The driver
# loads the survey once, runs every chunk in a pool of one worker per Slurm CPU, and
# combines the chunks into the run's catalogs.
#
# The default, -c 128, is half a node, the most the shared QOS allows: 128 Slurm CPUs
# (hyperthreads), which are 64 physical cores running 128 workers, two per core. On
# Perlmutter two workers per core finished a full run about 12% sooner than one. Shared jobs
# are charged for the fraction of the node they are given, so give a small run only the CPUs
# its chunks can use: each chunk keeps one worker, and so one Slurm CPU, busy.
#
# The script passes --workers $SLURM_CPUS_PER_TASK before your options, so a --workers of
# your own overrides it (e.g. --workers auto for one worker per physical core).
#
# Submit from the repository root, since the configs' relative paths (e.g. the OpSim file)
# are relative to the directory the job runs in:
#
#   sbatch hpc/job_run.sh CONFIG [spartan-lcl-sims run options]
#
# Examples (options given to sbatch override the #SBATCH lines below):
#
#   # A quick test: 50000 objects are 10 chunks, so 10 workers (-c 10, 5 physical cores).
#   sbatch -c 10 -t 00:15:00 hpc/job_run.sh configs/dr1_lcdm.yaml \
#       --n-sim 50000 --output-dir $SCRATCH/spartan/lcdm_50k
#
#   # The full population, with the log next to the outputs.
#   sbatch --output=$SCRATCH/spartan/%x_%j.log hpc/job_run.sh configs/dr1_lcdm.yaml \
#       --n-sim full --output-dir $SCRATCH/spartan/dr1_lcdm_full
#
#   # A whole node (256 workers) instead: sbatch -q regular -c 256 hpc/job_run.sh ...
#
# The conda environment is $SPARTAN_ENV, a name or a path (default: spartan-lcl), e.g.
#
#   SPARTAN_ENV=/global/common/software/m1727/$USER/envs/spartan-lcl sbatch hpc/job_run.sh ...
#
# If the job fails or runs out of time, resubmit the same command: complete chunks are skipped.

#SBATCH -J spartan-lcl
#SBATCH -A m1727
#SBATCH -q shared
#SBATCH -C cpu
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 128
#SBATCH -t 01:00:00
#SBATCH -L SCRATCH
#SBATCH --output=%x_%j.log

stamp() { echo "[$(date '+%F %T')] $*"; }

if [[ $# -lt 1 ]]; then
    echo "Usage: sbatch hpc/job_run.sh CONFIG [spartan-lcl-sims run options]" >&2
    exit 2
fi
config=$1
shift

cd "${SLURM_SUBMIT_DIR:-.}" || exit 1
if [[ ! -f $config ]]; then
    echo "Config not found: $config (in $PWD). Submit from the repository root." >&2
    exit 2
fi

commit=$(git rev-parse --short HEAD 2>/dev/null || echo unknown)
git diff --quiet HEAD 2>/dev/null || commit="$commit-dirty"
stamp "Job ${SLURM_JOB_ID:-none} (QOS ${SLURM_JOB_QOS:-none}) on $(hostname), in $PWD at $commit"

# Batch scripts do not read ~/.bashrc, so set up conda's shell functions here.
env=${SPARTAN_ENV:-spartan-lcl}
if ! command -v conda >/dev/null 2>&1; then
    module load conda
fi
eval "$(conda shell.bash hook)"
if ! conda activate "$env"; then
    echo "Could not activate the conda environment $env" >&2
    exit 1
fi
stamp "Activated $CONDA_PREFIX"

# One worker per Slurm CPU. Options given after the config come later, so they override this.
workers=()
if [[ -n ${SLURM_CPUS_PER_TASK:-} ]]; then
    workers=(--workers "$SLURM_CPUS_PER_TASK")
fi

stamp "Running: spartan-lcl-sims run --config $config ${workers[*]} $*"
spartan-lcl-sims run --config "$config" "${workers[@]}" "$@"
status=$?
stamp "Finished with exit status $status"
exit $status
