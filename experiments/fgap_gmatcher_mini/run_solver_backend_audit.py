import argparse
import csv
import os
import sys
import time

import cvxpy as cp
import numpy as np


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def write_csv(path: str, rows) -> None:
    ensure_dir(os.path.dirname(path))
    columns = [
        "test_name",
        "cvxpy_version",
        "scs_version",
        "installed_solvers",
        "scs_available",
        "solve_success",
        "status",
        "objective_value",
        "solution_finite",
        "exception_type",
        "exception_message",
        "runtime_sec",
    ]
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def write_text(path: str, text: str) -> None:
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)


def run_problem(test_name, solve_kwargs, cvxpy_version, scs_version, installed):
    x = cp.Variable(2)
    obj = cp.Minimize(cp.sum_squares(np.array([[2.0, 0.0], [0.0, 1.0]]) @ x) - np.array([1.0, 0.5]).T @ x)
    prob = cp.Problem(obj, [x >= 0, cp.sum(x) == 1])
    start = time.perf_counter()
    exception_type = ""
    exception_message = ""
    success = False
    finite = False
    value = ""
    try:
        prob.solve(**solve_kwargs)
        success = x.value is not None
        finite = bool(success and np.isfinite(np.asarray(x.value, dtype=float)).all())
        value = "" if prob.value is None else float(prob.value)
    except Exception as exc:
        exception_type = type(exc).__name__
        exception_message = str(exc)
    return {
        "test_name": test_name,
        "cvxpy_version": cvxpy_version,
        "scs_version": scs_version,
        "installed_solvers": ";".join(installed),
        "scs_available": "SCS" in installed,
        "solve_success": success,
        "status": str(prob.status),
        "objective_value": value,
        "solution_finite": finite,
        "exception_type": exception_type,
        "exception_message": exception_message,
        "runtime_sec": time.perf_counter() - start,
    }


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", default="outputs/fgap_gmatcher_mini")
    return parser.parse_args()


def main():
    args = parse_args()
    import scs

    installed = cp.installed_solvers()
    cvxpy_version = cp.__version__
    scs_version = getattr(scs, "__version__", "unknown")
    rows = [
        run_problem("SCS_gpu_true_indirect", {"solver": cp.SCS, "gpu": True, "use_indirect": True}, cvxpy_version, scs_version, installed),
        run_problem("SCS_gpu_false_indirect", {"solver": cp.SCS, "gpu": False, "use_indirect": True}, cvxpy_version, scs_version, installed),
        run_problem("SCS_indirect", {"solver": cp.SCS, "use_indirect": True}, cvxpy_version, scs_version, installed),
        run_problem("SCS_default", {"solver": cp.SCS}, cvxpy_version, scs_version, installed),
    ]
    write_csv(os.path.join(args.output_dir, "cvxpy_scs_backend_check.csv"), rows)
    gpu_missing = any("_scs_gpu" in str(r["exception_message"]) for r in rows)
    cpu_ok = any(r["test_name"] in {"SCS_gpu_false_indirect", "SCS_indirect", "SCS_default"} and r["solve_success"] for r in rows)
    lines = [
        "# CVXPY / SCS Backend Audit",
        "",
        f"- cvxpy version: {cvxpy_version}",
        f"- scs version: {scs_version}",
        f"- installed solvers: {', '.join(installed)}",
        f"- cp.SCS available: {'SCS' in installed}",
        f"- GPU SCS _scs_gpu missing: {gpu_missing}",
        f"- CPU SCS solve succeeds: {cpu_ok}",
        "",
        "| test | success | status | finite | exception |",
        "|---|---:|---|---:|---|",
    ]
    for row in rows:
        lines.append(f"| {row['test_name']} | {row['solve_success']} | {row['status']} | {row['solution_finite']} | {row['exception_message']} |")
    write_text(os.path.join(args.output_dir, "solver_backend_audit.md"), "\n".join(lines) + "\n")
    print(f"GPU_SCS_AVAILABLE: {not gpu_missing}")
    print(f"CPU_SCS_AVAILABLE: {cpu_ok}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

