from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class PromptSpec:
    prompt_id: str
    theme: str
    treatment: str
    state: str
    prompt: str
    negative_prompt: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CandidateScore:
    image_path: str
    resembles_target: int
    visual_quality: int
    style_fit: int
    notes: str = ""

    def __post_init__(self) -> None:
        for name in ("resembles_target", "visual_quality", "style_fit"):
            value = getattr(self, name)
            if not 1 <= value <= 5:
                raise ValueError(f"{name} must be between 1 and 5")

    @property
    def overall(self) -> int:
        return self.resembles_target + self.visual_quality + self.style_fit

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "overall": self.overall}
