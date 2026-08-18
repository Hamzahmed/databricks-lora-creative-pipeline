from __future__ import annotations

import hashlib
import itertools
import json
from pathlib import Path
from typing import Any

from .models import PromptSpec


def load_dimensions(path: str | Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8"))
    required = {"asset_token", "themes", "treatments", "states", "framing", "negative_prompt"}
    missing = sorted(required - set(value))
    if missing:
        raise ValueError(f"prompt dimensions missing: {', '.join(missing)}")
    return value


def stable_prompt_id(*parts: str) -> str:
    raw = "".join(parts).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:20]


def build_prompt_library(dimensions: dict[str, Any]) -> list[PromptSpec]:
    prompts: list[PromptSpec] = []
    for theme, treatment, state in itertools.product(
        dimensions["themes"], dimensions["treatments"], dimensions["states"]
    ):
        name = str(treatment["name"])
        description = str(treatment["description"])
        prompt = ", ".join(
            [
                str(dimensions["asset_token"]),
                str(theme),
                description,
                str(state),
                str(dimensions["framing"]),
                "stylized 3D game asset, clean silhouette, no logo",
            ]
        )
        prompts.append(
            PromptSpec(
                prompt_id=stable_prompt_id(str(theme), name, str(state), prompt),
                theme=str(theme),
                treatment=name,
                state=str(state),
                prompt=prompt,
                negative_prompt=str(dimensions["negative_prompt"]),
            )
        )
    return prompts
