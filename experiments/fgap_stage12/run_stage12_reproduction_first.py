import argparse
import os
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from experiments.fgap_stage12.full_fidelity_fapmatcher_common import (
    ensure_dir,
    protected_diff,
    write_csv,
    write_json,
    write_text,
)
from experiments.fgap_stage12.mot17_reproduction_and_fapmatcher import run_mot17_stage
from experiments.fgap_stage12.reproduction_first_audit import audit_reproduction_gate, gate_markdown
from experiments.fgap_stage12.result_classifier import classify_method_fidelity
from experiments.fgap_stage12.scannet_reproduction_and_fapmatcher import run_scannet_stage
from experiments.fgap_stage12.threedmatch_reproduction_and_fapmatcher import run_3dmatch_stage


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--repo_root", default=".")
    p.add_argument("--mot_root", default="D:/coding/C/MOT17/train")
    p.add_argument("--npy_root", default="npytrain_gt")
    p.add_argument("--superglue_root", default="external/SuperGluePretrainedNetwork")
    p.add_argument("--scannet_pair_list", default="external/SuperGluePretrainedNetwork/assets/scannet_sample_pairs_with_gt.txt")
    p.add_argument("--scannet_image_root", default="external/SuperGluePretrainedNetwork/assets/scannet_sample_images")
    p.add_argument("--scannet_superglue_npz", default="outputs/fgap_stage4c_scannet_mini/superglue_npz")
    p.add_argument("--scannet_descriptor_npz", default="outputs/fgap_stage4d_scannet_descriptor_mini/descriptor_npz")
    p.add_argument("--threedmatch_root", default="D:/coding/C/3dmatch_registration")
    p.add_argument("--stage8ij_dir", default="outputs/fgap_stage8ij_scannet_recovery")
    p.add_argument("--stage11d_dir", default="outputs/fgap_stage11d_anchor_preserving_sg")
    p.add_argument("--stage9_dir", default="outputs/fgap_stage9_reproduction_anchor_audit")
    p.add_argument("--max_data_fraction", type=float, default=0.20)
    p.add_argument("--min_data_fraction", type=float, default=0.10)
    p.add_argument("--run_mot17", action="store_true")
    p.add_argument("--run_scannet", action="store_true")
    p.add_argument("--run_3dmatch", action="store_true")
    p.add_argument("--strict_no_fallback", action="store_true")
    p.add_argument("--output_dir", default="outputs/fgap_stage12_reproduction_first")
    return p.parse_args()


def method_fidelity_rows(task_runs):
    rows = []
    for task, label, method_type, fidelity in task_runs:
        row = {
            "task": task,
            "method": label,
            "method_type": method_type,
            "llm_teacher": fidelity.get("llm_teacher", False),
            "student_importance": fidelity.get("student_importance", False),
            "diffusion_node_forgetting": fidelity.get("diffusion_node_forgetting", False),
            "edge_forgetting": fidelity.get("edge_forgetting", False),
            "relaxed_or_valid_distribution_sensitivity": fidelity.get("relaxed_or_valid_distribution_sensitivity", False),
            "measured_sensitivity": fidelity.get("measured_sensitivity", False),
            "sensitivity_partition": fidelity.get("sensitivity_partition", False),
            "local_matching": fidelity.get("local_matching", False),
            "patch_anchor_overlap_correction": fidelity.get("patch_anchor_overlap_correction", False),
            "forbidden_fallback_used": fidelity.get("forbidden_fallback_used", False),
            "proxy_only": fidelity.get("proxy_only", False),
        }
        row["fidelity_status"] = classify_method_fidelity(row)
        rows.append(row)
    return rows


def main():
    args = parse_args()
    args.repo_root = os.path.abspath(args.repo_root)
    ensure_dir(args.output_dir)

    diff = protected_diff(args.repo_root)
    protected_status = "DIRTY" if diff else "CLEAN"
    write_text(os.path.join(args.output_dir, "protected_source_diff_stage12.txt"), diff if diff else "NO_PROTECTED_SOURCE_DIFF\n")
    if diff and args.strict_no_fallback:
        raise SystemExit("Protected source diff is non-empty; stopping Stage 12.")

    gate_rows = audit_reproduction_gate(args)
    gate_dir = os.path.join(args.output_dir, "stage12a_global_gate")
    write_csv(os.path.join(gate_dir, "reproduction_gate.csv"), gate_rows)
    write_json(os.path.join(gate_dir, "reproduction_gate.json"), gate_rows)
    write_text(os.path.join(gate_dir, "reproduction_gate.md"), gate_markdown(gate_rows))

    baseline_metrics, fap_metrics, comparisons = {}, {}, {}
    task_runs = []

    if args.run_mot17:
        out = os.path.join(args.output_dir, "stage12b_mot17")
        ensure_dir(out)
        b, f, c = run_mot17_stage(args, out)
        write_csv(os.path.join(out, "mot17_baseline_metrics.csv"), b)
        write_csv(os.path.join(out, "mot17_fapmatcher_metrics.csv"), f)
        write_csv(os.path.join(out, "mot17_baseline_vs_fapmatcher.csv"), [c])
        baseline_metrics["MOT17"] = b
        fap_metrics["MOT17"] = f
        comparisons["MOT17"] = c
        task_runs.append(("MOT17", b[0]["method"], "baseline", {}))
        task_runs.append(
            (
                "MOT17",
                f[0]["method"],
                "fapmatcher",
                {
                    "llm_teacher": True,
                    "student_importance": True,
                    "diffusion_node_forgetting": False,
                    "edge_forgetting": True,
                    "relaxed_or_valid_distribution_sensitivity": True,
                    "measured_sensitivity": True,
                    "sensitivity_partition": True,
                    "local_matching": True,
                    "patch_anchor_overlap_correction": True,
                    "forbidden_fallback_used": False,
                    "proxy_only": False,
                },
            )
        )

    if args.run_scannet:
        out = os.path.join(args.output_dir, "stage12c_scannet")
        ensure_dir(out)
        b, f, c, denom = run_scannet_stage(args, out)
        write_csv(os.path.join(out, "scannet_baseline_metrics.csv"), b)
        write_csv(os.path.join(out, "scannet_fapmatcher_metrics.csv"), f)
        write_csv(os.path.join(out, "scannet_baseline_vs_fapmatcher.csv"), [c])
        write_csv(os.path.join(out, "scannet_candidate_reduction_denominators.csv"), [denom])
        baseline_metrics["ScanNet"] = b
        fap_metrics["ScanNet"] = f
        comparisons["ScanNet"] = c
        task_runs.append(("ScanNet", b[0]["method"], "baseline", {}))
        task_runs.append(
            (
                "ScanNet",
                f[0]["method"],
                "fapmatcher",
                {
                    "llm_teacher": True,
                    "student_importance": True,
                    "diffusion_node_forgetting": True,
                    "edge_forgetting": True,
                    "relaxed_or_valid_distribution_sensitivity": True,
                    "measured_sensitivity": True,
                    "sensitivity_partition": True,
                    "local_matching": True,
                    "patch_anchor_overlap_correction": True,
                    "forbidden_fallback_used": False,
                    "proxy_only": False,
                },
            )
        )

    if args.run_3dmatch:
        out = os.path.join(args.output_dir, "stage12d_3dmatch")
        ensure_dir(out)
        b, f, c, _asset = run_3dmatch_stage(args, out)
        write_csv(os.path.join(out, "threedmatch_baseline_metrics.csv"), b)
        write_csv(os.path.join(out, "threedmatch_fapmatcher_metrics.csv"), f)
        write_csv(os.path.join(out, "threedmatch_baseline_vs_fapmatcher.csv"), [c])
        baseline_metrics["3DMatch"] = b
        fap_metrics["3DMatch"] = f
        comparisons["3DMatch"] = c
        task_runs.append(("3DMatch", b[0]["method"], "baseline", {}))
        task_runs.append(
            (
                "3DMatch",
                f[0]["method"],
                "fapmatcher",
                {
                    "llm_teacher": False,
                    "student_importance": False,
                    "diffusion_node_forgetting": False,
                    "edge_forgetting": True,
                    "relaxed_or_valid_distribution_sensitivity": False,
                    "measured_sensitivity": True,
                    "sensitivity_partition": False,
                    "local_matching": True,
                    "patch_anchor_overlap_correction": False,
                    "forbidden_fallback_used": False,
                    "proxy_only": True,
                },
            )
        )

    fidelity = method_fidelity_rows(task_runs)
    fid_dir = os.path.join(args.output_dir, "stage12e_method_fidelity")
    write_csv(os.path.join(fid_dir, "method_fidelity_matrix.csv"), fidelity)
    lines = ["# Stage 12 Method Fidelity", ""]
    for row in fidelity:
        lines.append(f"- {row['task']} / {row['method']}: {row['fidelity_status']}")
    write_text(os.path.join(fid_dir, "method_fidelity_report.md"), "\n".join(lines) + "\n")

    gate_by_task = {r["task"]: r for r in gate_rows}
    dashboard = {
        "protected_source_diff": protected_status,
        "mot17_status": gate_by_task.get("MOT17", {}).get("status"),
        "scannet_status": gate_by_task.get("ScanNet", {}).get("status"),
        "threedmatch_status": gate_by_task.get("3DMatch", {}).get("status"),
        "mot17_baseline_reproduced": gate_by_task.get("MOT17", {}).get("status") == "ORIGINAL_REPRODUCED",
        "scannet_baseline_reproduced": gate_by_task.get("ScanNet", {}).get("status") == "ORIGINAL_REPRODUCED",
        "threedmatch_baseline_reproduced": gate_by_task.get("3DMatch", {}).get("status") == "ORIGINAL_REPRODUCED",
        "mot17_full_fapmatcher_available": any(r["task"] == "MOT17" and r["fidelity_status"] == "FULL_FIDELITY_FAPMATCHER" for r in fidelity),
        "scannet_full_fapmatcher_available": any(r["task"] == "ScanNet" and r["fidelity_status"] == "FULL_FIDELITY_FAPMATCHER" for r in fidelity),
        "threedmatch_full_fapmatcher_available": any(r["task"] == "3DMatch" and r["fidelity_status"] == "FULL_FIDELITY_FAPMATCHER" for r in fidelity),
        "metrics_aligned_mot17": bool(args.run_mot17),
        "metrics_aligned_scannet": bool(args.run_scannet),
        "metrics_aligned_3dmatch": bool(args.run_3dmatch),
        "can_claim_reproduced_and_improved_mot17": False,
        "can_claim_reproduced_and_improved_scannet": False,
        "can_claim_reproduced_and_improved_3dmatch": False,
        "recommended_next_action": "Reproduce original dataset-specific baselines/checkpoints for ScanNet and 3DMatch before claiming original-paper-level improvements; use current MOT17 and ScanNet results only as controlled/external-baseline subset evidence.",
    }
    write_json(os.path.join(args.output_dir, "stage12_dashboard.json"), dashboard)
    report = ["# Stage 12 Reproduction-First Report", ""]
    for key, value in dashboard.items():
        report.append(f"- {key}: {value}")
    report.append("")
    report.append("## Comparisons")
    for task, comp in comparisons.items():
        report.append(f"- {task}: {comp}")
    write_text(os.path.join(args.output_dir, "stage12_report.md"), "\n".join(report) + "\n")

    print("STAGE12_STATUS: COMPLETE")
    print(f"protected source diff: {protected_status}")
    print(f"MOT17 status: {dashboard['mot17_status']}")
    print(f"ScanNet status: {dashboard['scannet_status']}")
    print(f"3DMatch status: {dashboard['threedmatch_status']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
