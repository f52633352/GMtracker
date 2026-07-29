import argparse
import os
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from experiments.fgap_stage6.threedmatch_paper_metrics import run_stage6g


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage6_output_dir", default=os.path.join("outputs", "fgap_stage6_3dmatch_all"))
    parser.add_argument("--pairs_manifest", required=True)
    parser.add_argument("--max_pairs", type=int, default=10)
    parser.add_argument("--max_points", type=int, default=256)
    parser.add_argument("--methods", nargs="+", default=["full_matching", "random_topk", "affinity_topk", "sensitivity_topk"])
    parser.add_argument("--k_values", nargs="+", type=int, default=[2])
    parser.add_argument("--probe_budget_nodes", type=int, default=8)
    parser.add_argument("--tau_inlier", type=float, default=0.10)
    parser.add_argument("--tau_fmr", type=float, default=0.05)
    parser.add_argument("--tau_rre", type=float, default=15.0)
    parser.add_argument("--tau_rte", type=float, default=0.30)
    parser.add_argument("--output_dir", default=os.path.join("outputs", "fgap_stage6g_3dmatch_paper_metrics"))
    return parser.parse_args()


def main() -> int:
    result = run_stage6g(parse_args())
    print(
        "Stage 6G complete: "
        f"pairs={result['pairs']}, pairwise_rows={result['pairwise_rows']}, "
        f"summary_rows={result['summary_rows']}, failures={result['failures']}, "
        f"output_dir={result['output_dir']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
