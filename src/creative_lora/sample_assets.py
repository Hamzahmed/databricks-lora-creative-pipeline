from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw


def create_placeholder_assets(output_dir: str | Path, *, count: int = 6) -> list[Path]:
    if count < 1:
        raise ValueError("count must be positive")
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    palette = [
        (180, 70, 45), (70, 120, 190), (110, 70, 170),
        (60, 145, 90), (210, 145, 45), (35, 155, 165),
    ]
    paths: list[Path] = []
    for index in range(count):
        image = Image.new("RGB", (512, 512), (242, 242, 242))
        draw = ImageDraw.Draw(image)
        color = palette[index % len(palette)]
        shadow = tuple(max(0, value - 55) for value in color)
        draw.rounded_rectangle(
            (105, 190, 407, 390),
            radius=25,
            fill=color,
            outline=shadow,
            width=10,
        )
        draw.arc((105, 90, 407, 300), 180, 360, fill=shadow, width=28)
        draw.rectangle((235, 245, 277, 305), fill=(235, 205, 90), outline=(95, 75, 20), width=5)
        draw.ellipse((248, 260, 264, 276), fill=(95, 75, 20))
        path = root / f"reference_{index + 1:02d}.png"
        image.save(path)
        paths.append(path)
    return paths
