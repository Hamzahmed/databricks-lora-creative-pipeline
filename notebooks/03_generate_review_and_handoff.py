# Databricks notebook source
# Generates candidates, records provenance, scores quality, and creates a design handoff.

# COMMAND ----------

# MAGIC %pip install -U diffusers openai pandas Pillow

# COMMAND ----------

import base64
import json
import os
import re
from datetime import datetime, timezone
from importlib.resources import files
from pathlib import Path

import pandas as pd
import torch
from diffusers import StableDiffusionXLPipeline
from openai import OpenAI
from pyspark.sql import functions as F

from creative_lora.handoff import export_design_handoff
from creative_lora.prompts import build_prompt_library, load_dimensions
from creative_lora.quality import parse_score_response

CATALOG = os.environ.get("CATALOG", "portfolio")
SCHEMA = os.environ.get("SCHEMA", "creative_ai")
VOLUME = os.environ.get("VOLUME", "game_assets")
BASE_MODEL = os.environ.get("BASE_MODEL", "stabilityai/stable-diffusion-xl-base-1.0")
ADAPTER_PATH = os.environ["LORA_ADAPTER_PATH"]
VISION_MODEL = os.environ.get("VISION_MODEL", "your-vision-endpoint")
N_TO_GENERATE = int(os.environ.get("N_TO_GENERATE", "50"))
LORA_SCALE = float(os.environ.get("GEN_LORA_SCALE", "0.8"))
QUALITY_THRESHOLD = int(os.environ.get("QUALITY_THRESHOLD", "11"))
SEED = int(os.environ.get("SEED", "42"))

ROOT = Path(f"/Volumes/{CATALOG}/{SCHEMA}/{VOLUME}")
GENERATED_DIR = ROOT / "generated" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
HANDOFF_DIR = ROOT / "design_handoffs" / GENERATED_DIR.name
PROMPTS_TABLE = f"{CATALOG}.{SCHEMA}.asset_prompts"
GENERATIONS_TABLE = f"{CATALOG}.{SCHEMA}.asset_generations"
DIMENSIONS_PATH = Path(
    os.environ.get(
        "PROMPT_DIMENSIONS_PATH",
        str(Path.cwd() / "sample_data" / "prompt_dimensions.json"),
    )
)

GENERATED_DIR.mkdir(parents=True, exist_ok=True)

# COMMAND ----------

dimensions_resource = files("creative_lora").joinpath("sample_data/prompt_dimensions.json")
if DIMENSIONS_PATH.exists():
    dimensions = load_dimensions(DIMENSIONS_PATH)
else:
    dimensions = json.loads(dimensions_resource.read_text(encoding="utf-8"))
prompts = build_prompt_library(dimensions)
(
    spark.createDataFrame([prompt.to_dict() for prompt in prompts])
    .write.mode("overwrite")
    .format("delta")
    .saveAsTable(PROMPTS_TABLE)
)
selected = prompts[:N_TO_GENERATE]

pipe = StableDiffusionXLPipeline.from_pretrained(
    BASE_MODEL, torch_dtype=torch.float16, variant="fp16", use_safetensors=True
).to("cuda")
pipe.enable_vae_slicing()
try:
    pipe.enable_xformers_memory_efficient_attention()
except Exception as exc:
    print(f"xFormers optimization unavailable: {exc}")
pipe.load_lora_weights(ADAPTER_PATH)

records = []
for index, prompt in enumerate(selected):
    seed = SEED + index
    image = pipe(
        prompt.prompt,
        negative_prompt=prompt.negative_prompt,
        num_inference_steps=30,
        guidance_scale=7.5,
        cross_attention_kwargs={"scale": LORA_SCALE},
        generator=torch.Generator(device="cuda").manual_seed(seed),
    ).images[0]
    path = GENERATED_DIR / f"{index:04d}_{prompt.prompt_id}.png"
    image.save(path)
    records.append({
        **prompt.to_dict(),
        "image_path": str(path),
        "seed": seed,
        "lora_scale": LORA_SCALE,
        "adapter_path": ADAPTER_PATH,
        "generated_at": datetime.now(timezone.utc),
    })

generation_df = spark.createDataFrame(pd.DataFrame(records))
generation_df = (
    generation_df
    .withColumn("resembles_target", F.lit(None).cast("integer"))
    .withColumn("visual_quality", F.lit(None).cast("integer"))
    .withColumn("style_fit", F.lit(None).cast("integer"))
    .withColumn("notes", F.lit(None).cast("string"))
    .withColumn("overall", F.lit(None).cast("integer"))
)
generation_df.write.mode("append").format("delta").saveAsTable(GENERATIONS_TABLE)

# COMMAND ----------

context = dbutils.notebook.entry_point.getDbutils().notebook().getContext()
client = OpenAI(
    api_key=context.apiToken().get(),
    base_url=f"{context.apiUrl().get()}/serving-endpoints",
)
quality_prompt = """
Rate this generated game asset from 1 to 5 on each field:
- resembles_target: clearly reads as one coherent reward-chest asset
- visual_quality: clean silhouette, no duplicate parts, malformed edges, text, or watermark
- style_fit: polished stylized 3D asset suitable for designer review
Return only JSON: {"resembles_target":1,"visual_quality":1,"style_fit":1,"notes":"short note"}
"""

scores = []
for record in records:
    encoded = base64.b64encode(Path(record["image_path"]).read_bytes()).decode("ascii")
    try:
        response = client.chat.completions.create(
            model=VISION_MODEL,
            messages=[{
                "role": "user",
                "content": [
                    {"type": "text", "text": quality_prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{encoded}"},
                    },
                ],
            }],
            max_tokens=200,
        )
        content = response.choices[0].message.content
        if isinstance(content, list):
            content = "\n".join(
                block.get("text", "") if isinstance(block, dict) else str(block)
                for block in content
            )
        score = parse_score_response(str(content), image_path=record["image_path"])
    except Exception as exc:
        from creative_lora.models import CandidateScore

        score = CandidateScore(
            record["image_path"], 1, 1, 1, f"score_error: {exc}"
        )
    scores.append(score.to_dict())

scores_df = spark.createDataFrame(pd.DataFrame(scores))
scores_df.createOrReplaceTempView("candidate_scores_tmp")
spark.sql(f"""
MERGE INTO {GENERATIONS_TABLE} AS target
USING candidate_scores_tmp AS source
ON target.image_path = source.image_path
WHEN MATCHED THEN UPDATE SET
  target.resembles_target = source.resembles_target,
  target.visual_quality = source.visual_quality,
  target.style_fit = source.style_fit,
  target.notes = source.notes,
  target.overall = source.overall
""")

# COMMAND ----------

approved = (
    spark.table(GENERATIONS_TABLE)
    .filter(F.col("overall") >= QUALITY_THRESHOLD)
    .filter(F.col("image_path").startswith(str(GENERATED_DIR)))
    .orderBy(F.desc("overall"), F.asc("image_path"))
    .toPandas()
    .to_dict("records")
)
result = export_design_handoff(approved, output_dir=HANDOFF_DIR)
print({"generated": len(records), "approved": result["count"], "handoff": str(HANDOFF_DIR)})
