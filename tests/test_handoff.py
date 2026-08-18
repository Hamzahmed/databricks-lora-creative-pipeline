import json
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image

from creative_lora.handoff import (
    create_contact_sheet,
    create_line_art_preview,
    export_design_handoff,
)
from creative_lora.sample_assets import create_placeholder_assets


def test_line_art_and_contact_sheet(tmp_path: Path) -> None:
    assets = create_placeholder_assets(tmp_path / "assets", count=2)
    line = create_line_art_preview(assets[0], tmp_path / "line.png")
    sheet = create_contact_sheet(assets, tmp_path / "sheet.png", columns=2, cell_size=128)
    assert Image.open(line).mode == "L"
    assert Image.open(sheet).size == (256, 128)


def test_design_handoff_writes_manifests(tmp_path: Path) -> None:
    assets = create_placeholder_assets(tmp_path / "assets", count=2)
    result = export_design_handoff(
        [
            {"image_path": str(path), "overall": 12, "prompt_id": f"p{index}"}
            for index, path in enumerate(assets)
        ],
        output_dir=tmp_path / "handoff",
    )
    assert result["count"] == 2
    manifest = json.loads((tmp_path / "handoff/manifest.json").read_text())
    assert len(manifest) == 2
    assert (tmp_path / "handoff/contact_sheet.png").exists()


def test_design_handoff_serializes_runtime_metadata(tmp_path: Path) -> None:
    asset = create_placeholder_assets(tmp_path / "assets", count=1)[0]
    export_design_handoff(
        [
            {
                "image_path": str(asset),
                "generated_at": datetime(2026, 8, 18, tzinfo=timezone.utc),
                "seed": 42,
            }
        ],
        output_dir=tmp_path / "handoff",
    )
    manifest = json.loads((tmp_path / "handoff/manifest.json").read_text())
    assert manifest[0]["generated_at"] == "2026-08-18T00:00:00+00:00"
