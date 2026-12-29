"""Formatting helpers for the Streamlit dashboard."""

from collections.abc import Mapping, MutableMapping
from datetime import date


def format_flag_score(label: str, flagged: bool, score: float) -> str:
    warning = "⚠️ " if flagged else ""
    return f"{warning}{label}: {score:.2f}"


def format_score_with_confidence(
    label: str,
    score: float,
    maximum: int,
    confidence: float,
) -> str:
    return f"{label}: {score:.0f} / {maximum} (confidence {confidence:.2f})"


def format_review_scores(row: Mapping[str, float]) -> list[str]:
    return [
        format_score_with_confidence(
            "Sentiment strength",
            row["jev_sentiment_strength"],
            4,
            row["jev_sentiment_strength_confidence"],
        ),
        format_score_with_confidence(
            "Actionability",
            row["jev_actionability"],
            3,
            row["jev_actionability_confidence"],
        ),
        format_score_with_confidence(
            "Urgency",
            row["jev_urgency"],
            3,
            row["jev_urgency_confidence"],
        ),
    ]


def review_score_progress_options(label: str) -> dict[str, object]:
    return {
        "label": label,
        "min_value": 0,
        "max_value": 3,
        "format": "%d",
    }


def applied_date_range(
    selection: tuple[date, ...] | None,
    default: tuple[date, date],
    state: MutableMapping,
) -> tuple[date, date]:
    """Keep filtering by the previous range while the picker is incomplete."""
    if selection and len(selection) == 2:
        state["applied_dates"] = selection
    return state.get("applied_dates", default)
