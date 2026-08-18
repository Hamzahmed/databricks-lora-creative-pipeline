from __future__ import annotations

import json
import re
from collections.abc import Iterable
from typing import Any

from .models import CandidateScore


def _score(value: Any, name: str) -> int:
    try:
        score = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be an integer") from exc
    if not 1 <= score <= 5:
        raise ValueError(f"{name} must be between 1 and 5")
    return score


def parse_score_response(raw: str, *, image_path: str) -> CandidateScore:
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.IGNORECASE)
    value = json.loads(cleaned)
    if not isinstance(value, dict):
        raise ValueError("quality response must be a JSON object")
    return CandidateScore(
        image_path=image_path,
        resembles_target=_score(value.get("resembles_target"), "resembles_target"),
        visual_quality=_score(value.get("visual_quality"), "visual_quality"),
        style_fit=_score(value.get("style_fit"), "style_fit"),
        notes=str(value.get("notes") or ""),
    )


def rank_candidates(
    scores: Iterable[CandidateScore], *, threshold: int = 3
) -> list[CandidateScore]:
    if not 3 <= threshold <= 15:
        raise ValueError("threshold must be between 3 and 15")
    return sorted(
        (score for score in scores if score.overall >= threshold),
        key=lambda score: (-score.overall, score.image_path),
    )
