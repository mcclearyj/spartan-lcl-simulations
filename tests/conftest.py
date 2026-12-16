import os

# Match the command line, which limits each process to one numerical-library thread before
# numpy is imported (see spartan_lcl_sims/cli.py), so the driver process has no extra
# threads when it forks its workers.
for _var in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ.setdefault(_var, "1")
