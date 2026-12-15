#!/bin/bash
# Run one spartan-lcl-sims simulation on one Perlmutter CPU node. The driver loads the survey
# once, runs every chunk in a pool of one worker per physical core (128 on a full node), and
# combines the chunks into the run's catalogs.
#
# Submit from the repository root, since the configs' relative paths (e.g. the OpSim file)
# are relative to the directory the job runs in:
#
#   sbatch hpc/job_run.sh CONFIG [spartan-lcl-sims run options]
#
# Examples:
#
#   # A quick test on the debug QOS. Options given to sbatch override the #SBATCH lines below.
#   sbatch -q debug -t 00:10:00 hpc/job_run.sh configs/dr1_lcdm.yaml \
#       --n-sim 50000 --output-dir $SCRATCH/spartan/lcdm_50k
#
#   # The full population, with the log next to the outputs.
#   sbatch --output=$SCRATCH/spartan/%x_%j.log hpc/job_run.sh configs/dr1_lcdm.yaml \
#       --n-sim full --output-dir $SCRATCH/spartan/dr1_lcdm_full
#
# The conda environment is $SPARTAN_ENV, a name or a path (default: spartan-lcl), e.g.
#
#   SPARTAN_ENV=/global/common/software/m1727/$USER/envs/spartan-lcl sbatch hpc/job_run.sh ...
#
# If the job fails or runs out of time, resubmit the same command: complete chunks are skipped.

#SBATCH -J spartan-lcl
#SBATCH -A m1727
#SBATCH -q regular
#SBATCH -C cpu
#SBATCH -N 1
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

stamp "Running: spartan-lcl-sims run --config $config $*"
spartan-lcl-sims run --config "$config" "$@"
status=$?
stamp "Finished with exit status $status"
exit $status
