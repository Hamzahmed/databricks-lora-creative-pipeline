import json
from importlib.resources import files
from pathlib import Path

from creative_lora.prompts import build_prompt_library


def test_prompt_library_is_cartesian_and_stable() -> None:
    path = files("creative_lora").joinpath("sample_data/prompt_dimensions.json")
    dimensions = json.loads(path.read_text())
    first = build_prompt_library(dimensions)
    second = build_prompt_library(dimensions)
    assert len(first) == 4 * 3 * 3
    assert [value.prompt_id for value in first] == [value.prompt_id for value in second]
    assert len({value.prompt_id for value in first}) == len(first)


def test_packaged_dimensions_match_root_copy() -> None:
    packaged = files("creative_lora").joinpath("sample_data/prompt_dimensions.json")
    root = Path(__file__).resolve().parents[1] / "sample_data" / "prompt_dimensions.json"
    assert packaged.read_text() == root.read_text()
