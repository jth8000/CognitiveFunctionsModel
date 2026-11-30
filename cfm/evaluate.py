"""Accuracy summaries and reference baselines."""

from __future__ import annotations

from collections import Counter, defaultdict


def summarize(examples: list[dict], correct: list[bool]) -> dict:
    """Exact-match accuracy overall and per question type.

    "overall" is the mean of per-type accuracies (macro average), so a type
    that happens to be more frequent in a split doesn't dominate.
    """
    by_type: dict[str, list[bool]] = defaultdict(list)
    for ex, ok in zip(examples, correct):
        by_type[ex["type"]].append(bool(ok))
    per_type = {t: sum(v) / len(v) for t, v in sorted(by_type.items())}
    return {
        "overall": sum(per_type.values()) / len(per_type),
        "by_type": per_type,
        "n": len(examples),
    }


def majority_baseline(train: list[dict], examples: list[dict]) -> dict:
    """Always answer the most common training answer for that question type.

    Evaluation-only types (E2b's "*_new": unseen referents) use their base type's answer.
    """
    by_type: dict[str, Counter] = defaultdict(Counter)
    for q in train:
        by_type[q["type"]][q["answer"]] += 1
    common = {t: c.most_common(1)[0][0] for t, c in by_type.items()}
    return summarize(examples, [q["answer"] == common[q["type"].removesuffix("_new")] for q in examples])


def format_summary(name: str, s: dict) -> str:
    types = " ".join(f"{t.removeprefix('query_')}={v:.3f}" for t, v in s["by_type"].items())
    return f"{name:<9s} overall={s['overall']:.3f}  [{types}]  (n={s['n']})"
