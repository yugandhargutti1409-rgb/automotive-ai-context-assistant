"""Chooses the abstention thresholds on the dev split only and writes configs/frozen.json.

The objective counts mistakes on dev: unsupported answers (answering an out-of-scope or
unanswerable question) plus false abstentions (declining an answerable one), with unsupported
answers weighted double because a confident wrong answer is worse than a refusal.
"""

from __future__ import annotations

import itertools
import json
import subprocess

from autocontext.config import FROZEN_CONFIG, PROJECT_ROOT, load_settings
from autocontext.evaluation.run import REPORTS, load_split, run_conversations
from autocontext.runtime import load_knowledge_index

SUPPORT_GRID = [round(0.25 + 0.025 * i, 3) for i in range(11)]  # 0.25 .. 0.50
QUESTION_GRID = [round(0.10 + 0.025 * i, 3) for i in range(11)]  # 0.10 .. 0.35
UNSUPPORTED_WEIGHT = 2


def main() -> int:
    from autocontext.assistant import Assistant

    base = load_settings(generator="extractive")
    index = load_knowledge_index(base)
    rows = load_split("dev")
    grid = []
    for support, question in itertools.product(SUPPORT_GRID, QUESTION_GRID):
        settings = base.model_copy(update={"min_support_similarity": support, "min_question_similarity": question})
        results = run_conversations(Assistant(index, settings), rows, "hybrid", memory=True)
        unsupported = sum(r.expect == "abstain" and r.status == "answered" for r in results)
        false_abstain = sum(r.expect == "answer" and r.status != "answered" for r in results)
        grid.append({"min_support_similarity": support, "min_question_similarity": question,
                     "unsupported_answers": unsupported, "false_abstentions": false_abstain,
                     "cost": UNSUPPORTED_WEIGHT * unsupported + false_abstain})
    # Lowest cost; ties go to the more conservative (higher) thresholds.
    best = min(grid, key=lambda g: (g["cost"], -g["min_support_similarity"], -g["min_question_similarity"]))
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT, capture_output=True,
                            text=True, check=False).stdout.strip()
    frozen = {
        "note": "Chosen on the dev split only, before the held-out split was run.",
        "objective": f"{UNSUPPORTED_WEIGHT} x unsupported answers + false abstentions on dev (hybrid, memory on)",
        "chosen_at_commit": commit or None,
        "dev_result": best,
        "settings": {"min_support_similarity": best["min_support_similarity"],
                     "min_question_similarity": best["min_question_similarity"]},
    }
    FROZEN_CONFIG.parent.mkdir(parents=True, exist_ok=True)
    FROZEN_CONFIG.write_text(json.dumps(frozen, indent=2) + "\n", encoding="utf-8")
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "dev_calibration_grid.json").write_text(json.dumps(grid, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(frozen, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
