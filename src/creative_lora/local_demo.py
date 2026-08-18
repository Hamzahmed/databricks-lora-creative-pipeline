from __future__ import annotations

from importlib.resources import files
import json
from pathlib import Path

from .handoff import export_design_handoff
from .models import CandidateScore
from .prompts import build_prompt_library
from .quality import rank_candidates
from .sample_assets import create_placeholder_assets


def main() -> None:
    output = Path.cwd() / "local-output"
    output.mkdir(exist_ok=True)
    dimensions_path = files("creative_lora").joinpath("sample_data/prompt_dimensions.json")
    dimensions = json.loads(dimensions_path.read_text(encoding="utf-8"))
    prompts = build_prompt_library(dimensions)
    assets = create_placeholder_assets(output / "candidates", count=6)
    scores = [
        CandidateScore(str(path), 4 + (index % 2), 3 + (index % 3 > 0), 4, "synthetic demo")
        for index, path in enumerate(assets)
    ]
    ranked = rank_candidates(scores, threshold=11)
    records = []
    for index, score in enumerate(ranked):
        prompt = prompts[index % len(prompts)]
        records.append({
            **score.to_dict(),
            "prompt_id": prompt.prompt_id,
            "theme": prompt.theme,
            "treatment": prompt.treatment,
            "state": prompt.state,
        })
    handoff = export_design_handoff(records, output_dir=output / "design_handoff")
    (output / "prompt_library.json").write_text(
        json.dumps([prompt.to_dict() for prompt in prompts], indent=2), encoding="utf-8"
    )
    print(json.dumps({"prompts": len(prompts), "approved": handoff["count"]}, indent=2))


if __name__ == "__main__":
    main()
