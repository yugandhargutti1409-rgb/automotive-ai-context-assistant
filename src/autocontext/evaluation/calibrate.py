"""Chooses the abstention thresholds on the dev split only and writes configs/frozen.json.

Method (max margin): run dev with abstention switched off and record, for every turn that reaches
retrieval, the best chunk similarity of the (possibly expanded) query and of the user's own words.
Each threshold is set halfway between the highest value among turns that should be declined and
the lowest value among answerable turns, using only the turns that threshold decides: the support
threshold on turns whose query was not expanded, the question threshold on expanded follow-ups.
If the two groups overlap on dev, the threshold falls back to the value that makes the fewest
weighted mistakes. A grid of both thresholds is also saved so
the choice can be inspected.
"""

from __future__ import annotations

import itertools
import json
import subprocess

from autocontext.config import FROZEN_CONFIG, PROJECT_ROOT, load_settings
from autocontext.evaluation.run import REPORTS, TurnResult, load_split, run_conversations
from autocontext.runtime import load_knowledge_index

SUPPORT_GRID = [round(0.25 + 0.025 * i, 3) for i in range(11)]  # 0.25 .. 0.50
QUESTION_GRID = [round(0.10 + 0.025 * i, 3) for i in range(11)]  # 0.10 .. 0.35
UNSUPPORTED_WEIGHT = 2


def max_margin(answerable: list[float], decline: list[float]) -> dict:
    """Midpoint between the classes if they separate; otherwise the lowest-cost cut point."""
    if not answerable:
        raise ValueError("need answerable turns to calibrate")
    lo, hi = (max(decline) if decline else 0.0), min(answerable)
    if lo < hi:
        return {
            "threshold": round((lo + hi) / 2, 4),
            "separable": True,
            "highest_decline": lo,
            "lowest_answerable": hi,
            "margin": round(hi - lo, 4),
        }
    cuts = sorted(set(answerable + decline))

    def cost(t):
        return UNSUPPORTED_WEIGHT * sum(v >= t for v in decline) + sum(v < t for v in answerable)

    best = min(cuts, key=lambda t: (cost(t), t))
    return {
        "threshold": round(best, 4),
        "separable": False,
        "highest_decline": lo,
        "lowest_answerable": hi,
        "cost": cost(best),
    }


def similarity_table(results: list[TurnResult]) -> list[dict]:
    return [
        {
            "id": f"{r.conversation}/{r.turn}",
            "expect": r.expect,
            "follow_up": r.follow_up,
            "top_similarity": r.top_similarity,
            "question_similarity": r.question_similarity,
        }
        for r in results
        if r.top_similarity is not None and r.expect in ("answer", "abstain")
    ]


def main() -> int:
    from autocontext.assistant import Assistant

    base = load_settings(generator="extractive", min_support_similarity=0.0, min_question_similarity=0.0)
    index = load_knowledge_index(base)
    rows = load_split("dev")
    table = similarity_table(run_conversations(Assistant(index, base), rows, "hybrid", memory=True))
    # A turn is "expanded" when memory added earlier terms to its retrieval query; only then do the two
    # similarities differ. Each threshold is calibrated on the turns where it is the deciding check.
    for t in table:
        t["expanded"] = abs(t["top_similarity"] - t["question_similarity"]) > 1e-6
    support = max_margin(
        [t["top_similarity"] for t in table if t["expect"] == "answer"],
        [t["top_similarity"] for t in table if t["expect"] == "abstain" and not t["expanded"]],
    )
    q_answer = [t["question_similarity"] for t in table if t["expect"] == "answer" and t["expanded"]]
    q_decline = [t["question_similarity"] for t in table if t["expect"] == "abstain" and t["expanded"]]
    question = (
        max_margin(q_answer, q_decline)
        if q_decline
        else {
            "threshold": round(min(q_answer) / 2, 4),
            "separable": True,
            "note": "no expanded dev decline; threshold set at half the lowest answerable expanded value",
        }
    )

    grid = []
    for s, q in itertools.product(SUPPORT_GRID, QUESTION_GRID):
        settings = base.model_copy(update={"min_support_similarity": s, "min_question_similarity": q})
        results = run_conversations(Assistant(index, settings), rows, "hybrid", memory=True)
        unsupported = sum(r.expect == "abstain" and r.status == "answered" for r in results)
        false_abstain = sum(r.expect == "answer" and r.status != "answered" for r in results)
        grid.append(
            {
                "min_support_similarity": s,
                "min_question_similarity": q,
                "unsupported_answers": unsupported,
                "false_abstentions": false_abstain,
                "cost": UNSUPPORTED_WEIGHT * unsupported + false_abstain,
            }
        )

    commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], cwd=PROJECT_ROOT, capture_output=True, text=True, check=False
    ).stdout.strip()
    frozen = {
        "note": "Chosen on the dev split only, before the held-out split was run.",
        "method": "max-margin midpoint between answerable and to-be-declined dev turns (see calibrate.py)",
        "chosen_at_commit": commit or None,
        "support_check": support,
        "question_check": question,
        "settings": {"min_support_similarity": support["threshold"], "min_question_similarity": question["threshold"]},
    }
    FROZEN_CONFIG.parent.mkdir(parents=True, exist_ok=True)
    FROZEN_CONFIG.write_text(json.dumps(frozen, indent=2) + "\n", encoding="utf-8")
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "dev_calibration.json").write_text(
        json.dumps({"similarities": table, "grid": grid}, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(frozen, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
