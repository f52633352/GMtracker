from __future__ import annotations

import json
from pathlib import Path


SEQUENCES = ["MOT17-02", "MOT17-05", "MOT17-09", "MOT17-10"]
TUNE_SEQUENCES = ["MOT17-02", "MOT17-09"]
HELDOUT_SEQUENCES = ["MOT17-05", "MOT17-10"]
FRAMES = list(range(1, 51))


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def build_split(output_dir: Path) -> dict:
    stage = ensure_dir(output_dir / "stage37b_b_split")
    split = {
        "controlled_sequences": SEQUENCES,
        "frames_per_sequence": 50,
        "total_frames": 200,
        "tune_split": TUNE_SEQUENCES,
        "heldout_split": HELDOUT_SEQUENCES,
        "selection_rule": "deterministic predefined split; not selected by performance",
        "tuning_policy": "global config selected on tune split only; held-out and all-200 are report-only",
    }
    (stage / "mot17_calibration_split.json").write_text(json.dumps(split, indent=2), encoding="utf-8")
    (stage / "mot17_calibration_split.md").write_text(
        "# MOT17 Calibration Split\n\n"
        "- Tune split: `MOT17-02`, `MOT17-09`\n"
        "- Held-out split: `MOT17-05`, `MOT17-10`\n"
        "- All-200 controlled split is reported after config selection only.\n"
        "- The split is deterministic and was not chosen by performance.\n",
        encoding="utf-8",
    )
    return split

