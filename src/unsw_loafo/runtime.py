"""Scheduler-aware limits for CPU parallelism."""

from __future__ import annotations

import os
import re
from contextlib import contextmanager
from typing import Any, Iterator

from threadpoolctl import threadpool_limits


_SCHEDULER_CPU_VARIABLES = (
    "SLURM_CPUS_PER_TASK",
    "SLURM_CPUS_ON_NODE",
    "SLURM_JOB_CPUS_PER_NODE",
    "PBS_NCPUS",
    "LSB_DJOB_NUMPROC",
)


def _positive_int(value: object) -> int | None:
    match = re.search(r"\d+", str(value))
    if match is None:
        return None
    parsed = int(match.group())
    return parsed if parsed > 0 else None


def parallelism_metadata(config: dict[str, Any]) -> dict[str, Any]:
    """Return the effective worker count and the limits used to derive it."""
    limits: dict[str, int] = {}
    affinity_count: int | None = None
    if hasattr(os, "sched_getaffinity"):
        try:
            affinity_count = len(os.sched_getaffinity(0))
        except OSError:
            affinity_count = None
    if affinity_count:
        limits["process_cpu_affinity"] = affinity_count

    logical_count = os.cpu_count()
    if logical_count:
        limits["logical_cpu_count"] = int(logical_count)

    for variable in _SCHEDULER_CPU_VARIABLES:
        if variable in os.environ:
            parsed = _positive_int(os.environ[variable])
            if parsed:
                limits[variable] = parsed

    capacity = min(limits.values()) if limits else 1
    configured = config.get("n_jobs")
    if configured is None or configured == -1:
        effective = capacity
        selection = "minimum of detected CPU affinity, scheduler allocation, and logical CPU limits"
    else:
        try:
            requested = int(configured)
        except (TypeError, ValueError) as error:
            raise ValueError("n_jobs must be a positive integer, -1, or null") from error
        if requested < 1:
            raise ValueError("n_jobs must be a positive integer, -1, or null")
        effective = min(requested, capacity)
        selection = "configured n_jobs, capped by detected CPU and scheduler limits"

    return {
        "configured_n_jobs": configured,
        "effective_n_jobs": int(max(1, effective)),
        "selection": selection,
        "detected_limits": limits,
    }


def effective_n_jobs(config: dict[str, Any]) -> int:
    return int(parallelism_metadata(config)["effective_n_jobs"])


@contextmanager
def limit_threadpools(config: dict[str, Any]) -> Iterator[None]:
    """Cap BLAS/OpenMP and joblib CPU pools to the estimator worker limit."""
    workers = effective_n_jobs(config)
    previous_loky_limit = os.environ.get("LOKY_MAX_CPU_COUNT")
    os.environ["LOKY_MAX_CPU_COUNT"] = str(workers)
    try:
        with threadpool_limits(limits=workers):
            yield
    finally:
        if previous_loky_limit is None:
            os.environ.pop("LOKY_MAX_CPU_COUNT", None)
        else:
            os.environ["LOKY_MAX_CPU_COUNT"] = previous_loky_limit
