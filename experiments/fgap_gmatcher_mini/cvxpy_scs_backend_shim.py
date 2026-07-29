import csv
import os
import time
from typing import Any, Dict, List, Optional

import cvxpy as cp
import numpy as np


class CvxpySCSBackendShim:
    def __init__(self, enabled: bool = True, force_cpu_when_gpu_unavailable: bool = True, record_path: Optional[str] = None):
        self.enabled = bool(enabled)
        self.force_cpu_when_gpu_unavailable = bool(force_cpu_when_gpu_unavailable)
        self.record_path = record_path
        self.records: List[Dict[str, object]] = []
        self._orig_solve = None
        self._call_id = 0

    def __enter__(self):
        if not self.enabled:
            return self
        self._orig_solve = cp.Problem.solve
        shim = self

        def wrapped(problem, *args, **kwargs):
            shim._call_id += 1
            call_id = shim._call_id
            original_kwargs = dict(kwargs)
            original_solver = kwargs.get("solver", args[0] if args else None)
            original_gpu = kwargs.get("gpu", None)
            original_use_indirect = kwargs.get("use_indirect", None)
            actual_kwargs = dict(kwargs)
            backend_override_used = False
            if shim.force_cpu_when_gpu_unavailable and original_solver == cp.SCS and original_gpu is True:
                actual_kwargs["gpu"] = False
                backend_override_used = True
            start = time.perf_counter()
            exception_type = ""
            exception_message = ""
            solve_success = False
            try:
                result = shim._orig_solve(problem, *args, **actual_kwargs)
                solve_success = True
                return result
            except Exception as exc:
                exception_type = type(exc).__name__
                exception_message = str(exc)
                raise
            finally:
                elapsed = time.perf_counter() - start
                finite = True
                for var in problem.variables():
                    if var.value is not None:
                        arr = np.asarray(var.value, dtype=float)
                        if np.isnan(arr).any() or np.isinf(arr).any():
                            finite = False
                shim.records.append(
                    {
                        "call_id": call_id,
                        "original_solver": str(original_solver),
                        "actual_solver": str(actual_kwargs.get("solver", original_solver)),
                        "original_gpu": original_gpu,
                        "actual_gpu": actual_kwargs.get("gpu", original_gpu),
                        "original_use_indirect": original_use_indirect,
                        "actual_use_indirect": actual_kwargs.get("use_indirect", original_use_indirect),
                        "backend_override_used": backend_override_used,
                        "solve_success": solve_success,
                        "solve_status": str(problem.status),
                        "solve_time_sec": elapsed,
                        "exception_type": exception_type,
                        "exception_message": exception_message,
                        "solution_finite": finite,
                    }
                )

        cp.Problem.solve = wrapped
        return self

    def __exit__(self, exc_type, exc, tb):
        if self._orig_solve is not None:
            cp.Problem.solve = self._orig_solve
        if self.record_path:
            self.write_records(self.record_path)
        return False

    def write_records(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        columns = [
            "call_id",
            "original_solver",
            "actual_solver",
            "original_gpu",
            "actual_gpu",
            "original_use_indirect",
            "actual_use_indirect",
            "backend_override_used",
            "solve_success",
            "solve_status",
            "solve_time_sec",
            "exception_type",
            "exception_message",
            "solution_finite",
        ]
        write_header = not os.path.exists(path) or os.path.getsize(path) == 0
        with open(path, "a", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
            if write_header:
                writer.writeheader()
            writer.writerows(self.records)
