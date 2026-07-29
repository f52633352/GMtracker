from dataclasses import dataclass
from typing import Dict


ORIGINAL_REPRODUCED = "ORIGINAL_REPRODUCED"
CONTROLLED_SUBSET_REPRODUCED = "CONTROLLED_SUBSET_REPRODUCED"
AVAILABLE_EXTERNAL_BASELINE = "AVAILABLE_EXTERNAL_BASELINE"
MINI_PROXY_ONLY = "MINI_PROXY_ONLY"
NOT_REPRODUCED = "NOT_REPRODUCED"

FULL_FIDELITY_FAPMATCHER = "FULL_FIDELITY_FAPMATCHER"
PARTIAL_FAPMATCHER = "PARTIAL_FAPMATCHER"
PROXY_FAPMATCHER = "PROXY_FAPMATCHER"
BASELINE_ONLY = "BASELINE_ONLY"


@dataclass
class ReproductionStatus:
    task: str
    status: str
    baseline_method: str
    local_code_available: bool
    local_checkpoint_available: bool
    local_data_available: bool
    local_eval_available: bool
    previous_result_category: str
    fapmatcher_attachable_to_same_baseline: bool
    notes: str

    def as_dict(self) -> Dict[str, object]:
        return {
            "task": self.task,
            "status": self.status,
            "baseline_method": self.baseline_method,
            "local_code_available": self.local_code_available,
            "local_checkpoint_available": self.local_checkpoint_available,
            "local_data_available": self.local_data_available,
            "local_eval_available": self.local_eval_available,
            "previous_result_category": self.previous_result_category,
            "fapmatcher_attachable_to_same_baseline": self.fapmatcher_attachable_to_same_baseline,
            "notes": self.notes,
        }


def classify_method_fidelity(row: Dict[str, object]) -> str:
    required = [
        "llm_teacher",
        "student_importance",
        "diffusion_node_forgetting",
        "edge_forgetting",
        "measured_sensitivity",
        "sensitivity_partition",
        "local_matching",
    ]
    if str(row.get("method_type", "")).lower() == "baseline":
        return BASELINE_ONLY
    active = [bool(row.get(k, False)) for k in required]
    if all(active) and not bool(row.get("forbidden_fallback_used", False)):
        return FULL_FIDELITY_FAPMATCHER
    if any(active):
        return PARTIAL_FAPMATCHER if not bool(row.get("proxy_only", False)) else PROXY_FAPMATCHER
    return PROXY_FAPMATCHER
