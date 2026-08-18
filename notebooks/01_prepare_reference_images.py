# Databricks notebook source
# Discovers reference images in a UC Volume and creates editable BLIP captions.

# COMMAND ----------

# MAGIC %pip install -U transformers Pillow

# COMMAND ----------

import json
import os
from pathlib import Path

import torch
from PIL import Image
from transformers import BlipForConditionalGeneration, BlipProcessor

CATALOG = os.environ.get("CATALOG", "portfolio")
SCHEMA = os.environ.get("SCHEMA", "creative_ai")
VOLUME = os.environ.get("VOLUME", "game_assets")
INSTANCE_PROMPT = os.environ.get("INSTANCE_PROMPT", "a demo reward chest")
VOLUME_ROOT = f"/Volumes/{CATALOG}/{SCHEMA}/{VOLUME}"
TRAIN_IMG_DIR = Path(VOLUME_ROOT) / "training_images"

spark.sql(f"CREATE SCHEMA IF NOT EXISTS `{CATALOG}`.`{SCHEMA}`")
spark.sql(f"CREATE VOLUME IF NOT EXISTS `{CATALOG}`.`{SCHEMA}`.`{VOLUME}`")
TRAIN_IMG_DIR.mkdir(parents=True, exist_ok=True)

paths = sorted(
    path for path in TRAIN_IMG_DIR.iterdir()
    if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp"}
)
if not paths:
    raise RuntimeError(f"upload reference images to {TRAIN_IMG_DIR}")

for path in paths:
    with Image.open(path) as image:
        print(path.name, image.size, image.mode)

# COMMAND ----------

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
model = BlipForConditionalGeneration.from_pretrained(
    "Salesforce/blip-image-captioning-base"
).to(device)

records = []
for path in paths:
    with Image.open(path) as image:
        inputs = processor(image.convert("RGB"), return_tensors="pt").to(device)
    output = model.generate(**inputs, max_length=40)
    caption = processor.decode(output[0], skip_special_tokens=True)
    records.append({"file_name": path.name, "text": f"{INSTANCE_PROMPT}, {caption}"})

metadata = TRAIN_IMG_DIR / "metadata.jsonl"
with metadata.open("w", encoding="utf-8") as handle:
    for record in records:
        handle.write(json.dumps(record) + "\n")
print(f"wrote editable captions to {metadata}")
