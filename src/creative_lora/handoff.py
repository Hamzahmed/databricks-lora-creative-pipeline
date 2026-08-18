from __future__ import annotations

import csv
import json
import shutil
from datetime import date, datetime
from pathlib import Path
from typing import Any, Iterable

from PIL import Image, ImageDraw, ImageFilter, ImageOps


def _manifest_value(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "item"):
        try:
            return _manifest_value(value.item())
        except (TypeError, ValueError):
            pass
    if isinstance(value, dict):
        return {str(key): _manifest_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_manifest_value(item) for item in value]
    return str(value)


def create_line_art_preview(source: str | Path, target: str | Path) -> Path:
    """Create a simple edge preview for design handoff; this is not vector artwork."""
    source_path = Path(source)
    target_path = Path(target)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(source_path) as image:
        gray = ImageOps.grayscale(image.convert("RGB"))
        edges = gray.filter(ImageFilter.FIND_EDGES)
        edges = ImageOps.autocontrast(edges)
        line_art = ImageOps.invert(edges)
        line_art.save(target_path)
    return target_path


def create_contact_sheet(
    image_paths: Iterable[str | Path],
    target: str | Path,
    *,
    columns: int = 4,
    cell_size: int = 256,
) -> Path:
    paths = [Path(path) for path in image_paths]
    if not paths:
        raise ValueError("at least one image is required")
    if columns < 1 or cell_size < 32:
        raise ValueError("invalid contact-sheet dimensions")
    rows = (len(paths) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * cell_size, rows * cell_size), "white")
    draw = ImageDraw.Draw(sheet)
    for index, path in enumerate(paths):
        with Image.open(path) as image:
            thumb = ImageOps.contain(image.convert("RGB"), (cell_size - 20, cell_size - 40))
            x = (index % columns) * cell_size + (cell_size - thumb.width) // 2
            y = (index // columns) * cell_size + 10
            sheet.paste(thumb, (x, y))
            draw.text(
                (
                    (index % columns) * cell_size + 8,
                    (index // columns + 1) * cell_size - 24,
                ),
                path.stem[:28],
                fill="black",
            )
    target_path = Path(target)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(target_path)
    return target_path


def export_design_handoff(
    approved: Iterable[dict[str, Any]], *, output_dir: str | Path
) -> dict[str, Any]:
    root = Path(output_dir)
    assets_dir = root / "approved_assets"
    lines_dir = root / "line_art_previews"
    assets_dir.mkdir(parents=True, exist_ok=True)
    lines_dir.mkdir(parents=True, exist_ok=True)

    manifest: list[dict[str, Any]] = []
    copied: list[Path] = []
    for index, record in enumerate(approved):
        source = Path(str(record["image_path"]))
        if not source.exists():
            raise FileNotFoundError(source)
        asset_name = f"{index:03d}_{source.name}"
        copied_path = assets_dir / asset_name
        shutil.copy2(source, copied_path)
        line_path = lines_dir / f"{Path(asset_name).stem}_lines.png"
        create_line_art_preview(copied_path, line_path)
        copied.append(copied_path)
        manifest.append(
            _manifest_value(
                {
                    **record,
                    "handoff_asset": str(copied_path.relative_to(root)),
                    "line_art_preview": str(line_path.relative_to(root)),
                }
            )
        )

    (root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    fieldnames = sorted({key for row in manifest for key in row}) if manifest else []
    with (root / "manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(manifest)
    if copied:
        create_contact_sheet(copied, root / "contact_sheet.png")
    return {"count": len(manifest), "output_dir": str(root), "manifest": manifest}
