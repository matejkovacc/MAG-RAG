"""Describe how questions of each origin relate to their evidence, without models.

Questions written while reading a passage tend to reuse its words, which favours
lexical retrieval. The profile makes that bias visible per question origin so
synthetic and real student questions can be compared before reading metrics.
"""

from statistics import mean, median

from src.rag.offline import terms

from .controlled import ControlledDataset
from .metrics import tokens
from .reporting import question_origin


def evidence_overlap(question: str, passages: list[str]) -> float | None:
    """Share of the question's content terms that also occur in its evidence."""
    asked = terms(question)
    if not asked or not passages:
        return None
    evidence = set().union(*(terms(text) for text in passages))
    return len(asked & evidence) / len(asked)


def summarize(rows: list[dict]) -> dict:
    """Plain descriptive statistics with explicit denominators."""
    overlaps = [
        row["evidence_overlap"] for row in rows if row["evidence_overlap"] is not None
    ]
    lengths = [row["question_words"] for row in rows]
    return {
        "n": len(rows),
        "with_evidence": len(overlaps),
        "mean_evidence_overlap": round(mean(overlaps), 4) if overlaps else None,
        "median_evidence_overlap": round(median(overlaps), 4) if overlaps else None,
        "share_overlap_at_least_0_8": (
            round(sum(value >= 0.8 for value in overlaps) / len(overlaps), 4)
            if overlaps
            else None
        ),
        "mean_question_words": round(mean(lengths), 2) if lengths else None,
        "median_question_words": median(lengths) if lengths else None,
        "share_answerable": (
            round(sum(row["answerable"] for row in rows) / len(rows), 4)
            if rows
            else None
        ),
    }


def profile_questions(dataset: ControlledDataset) -> dict:
    """Per-item measurements plus summaries by question origin and review state."""
    rows = [
        {
            "id": item.id,
            "origin": question_origin(item.generation_method),
            "review_status": item.review_status,
            "split": item.split,
            "answerable": item.answerable,
            "question_words": len(tokens(item.question)),
            "evidence_overlap": evidence_overlap(
                item.question, [part.text for part in item.supporting_passages]
            ),
        }
        for item in dataset.items
    ]
    origins = sorted({row["origin"] for row in rows})
    return {
        "dataset": dataset.name,
        "corpus_id": dataset.corpus_id,
        "measure": "evidence_overlap = |question terms AND evidence terms| / |question terms|; "
        "terms are the offline retriever's five-character prefixes without stop words",
        "overall": summarize(rows),
        "by_origin": {
            origin: summarize([row for row in rows if row["origin"] == origin])
            for origin in origins
        },
        "items": rows,
    }


def render_profile(profile: dict) -> str:
    """Compact Markdown table for the thesis notes."""
    columns = [
        ("n", "n"),
        ("with_evidence", "with evidence"),
        ("mean_evidence_overlap", "mean overlap"),
        ("median_evidence_overlap", "median overlap"),
        ("share_overlap_at_least_0_8", "overlap >= 0.8"),
        ("mean_question_words", "mean words"),
        ("share_answerable", "answerable"),
    ]
    lines = [
        f"# Question profile: {profile['dataset']}",
        "",
        profile["measure"],
        "",
        "| origin | " + " | ".join(label for _, label in columns) + " |",
        "|---" * (len(columns) + 1) + "|",
    ]
    groups = {**profile["by_origin"], "all": profile["overall"]}
    for origin, stats in groups.items():
        values = ["–" if stats[key] is None else str(stats[key]) for key, _ in columns]
        lines.append(f"| {origin} | " + " | ".join(values) + " |")
    lines += [
        "",
        "Descriptive only: high overlap suggests questions phrased like the source,",
        "not that answers are correct.",
        "",
    ]
    return "\n".join(lines)
