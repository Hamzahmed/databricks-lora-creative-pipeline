# Databricks notebook source
# Source-derived SDXL LoRA training reference with MLflow tracking.
# Run a tiny smoke configuration first and revalidate against the target runtime.

# COMMAND ----------

# MAGIC %pip install -U diffusers transformers peft accelerate bitsandbytes safetensors mlflow Pillow

# COMMAND ----------

import json
import os
import time
from pathlib import Path

import bitsandbytes as bnb
import mlflow
import torch
from accelerate import Accelerator
from diffusers import AutoencoderKL, DDPMScheduler, StableDiffusionXLPipeline, UNet2DConditionModel
from diffusers.utils import convert_state_dict_to_diffusers
from peft import LoraConfig
from peft.utils import get_peft_model_state_dict
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from transformers import AutoTokenizer, PretrainedConfig

CATALOG = os.environ.get("CATALOG", "portfolio")
SCHEMA = os.environ.get("SCHEMA", "creative_ai")
VOLUME = os.environ.get("VOLUME", "game_assets")
EXPERIMENT_NAME = os.environ.get("EXPERIMENT_NAME", "/Shared/game_asset_lora")
BASE_MODEL = os.environ.get("BASE_MODEL", "stabilityai/stable-diffusion-xl-base-1.0")
RESOLUTION = int(os.environ.get("TRAIN_RESOLUTION", "1024"))
BATCH_SIZE = int(os.environ.get("TRAIN_BATCH_SIZE", "1"))
GRADIENT_ACCUMULATION = int(os.environ.get("GRADIENT_ACCUM", "4"))
LORA_RANK = int(os.environ.get("LORA_RANK", "16"))
LEARNING_RATE = float(os.environ.get("LEARNING_RATE", "0.0001"))
MAX_STEPS = int(os.environ.get("MAX_TRAIN_STEPS", "800"))
SEED = int(os.environ.get("SEED", "42"))

VOLUME_ROOT = Path(f"/Volumes/{CATALOG}/{SCHEMA}/{VOLUME}")
TRAIN_IMG_DIR = VOLUME_ROOT / "training_images"
OUTPUT_ROOT = VOLUME_ROOT / "lora_output"
METADATA_PATH = TRAIN_IMG_DIR / "metadata.jsonl"

if not torch.cuda.is_available():
    raise RuntimeError("attach a GPU cluster before running training")

# COMMAND ----------

captions = {
    record["file_name"]: record["text"]
    for record in (json.loads(line) for line in METADATA_PATH.read_text().splitlines())
}
image_paths = [TRAIN_IMG_DIR / name for name in captions]


class ReferenceDataset(Dataset):
    def __init__(self):
        self.transform = transforms.Compose([
            transforms.Resize(RESOLUTION, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.CenterCrop(RESOLUTION),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ])

    def __len__(self):
        return len(image_paths) * 100

    def __getitem__(self, index):
        path = image_paths[index % len(image_paths)]
        with Image.open(path) as image:
            pixels = self.transform(image.convert("RGB"))
        return {"pixel_values": pixels, "caption": captions[path.name]}


def text_encoder_class(model_id: str, subfolder: str):
    architecture = PretrainedConfig.from_pretrained(model_id, subfolder=subfolder).architectures[0]
    if architecture == "CLIPTextModel":
        from transformers import CLIPTextModel
        return CLIPTextModel
    if architecture == "CLIPTextModelWithProjection":
        from transformers import CLIPTextModelWithProjection
        return CLIPTextModelWithProjection
    raise ValueError(f"unsupported text encoder: {architecture}")


def encode_prompts(encoders, tokenizers, prompts, device):
    embeddings = []
    pooled = None
    for tokenizer, encoder in zip(tokenizers, encoders):
        ids = tokenizer(
            prompts,
            padding="max_length",
            max_length=tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        ).input_ids.to(device)
        output = encoder(ids, output_hidden_states=True, return_dict=True)
        embeddings.append(output.hidden_states[-2])
        if hasattr(output, "text_embeds") and output.text_embeds is not None:
            pooled = output.text_embeds
    if pooled is None:
        raise RuntimeError("the second SDXL text encoder did not return pooled text embeddings")
    return torch.cat(embeddings, dim=-1), pooled

# COMMAND ----------

accelerator = Accelerator(
    gradient_accumulation_steps=GRADIENT_ACCUMULATION,
    mixed_precision="fp16",
)
torch.manual_seed(SEED)

tokenizer_1 = AutoTokenizer.from_pretrained(BASE_MODEL, subfolder="tokenizer", use_fast=False)
tokenizer_2 = AutoTokenizer.from_pretrained(BASE_MODEL, subfolder="tokenizer_2", use_fast=False)
encoder_1 = text_encoder_class(BASE_MODEL, "text_encoder").from_pretrained(
    BASE_MODEL, subfolder="text_encoder", torch_dtype=torch.float16
)
encoder_2 = text_encoder_class(BASE_MODEL, "text_encoder_2").from_pretrained(
    BASE_MODEL, subfolder="text_encoder_2", torch_dtype=torch.float16
)
vae = AutoencoderKL.from_pretrained(BASE_MODEL, subfolder="vae", torch_dtype=torch.float16)
unet = UNet2DConditionModel.from_pretrained(BASE_MODEL, subfolder="unet")
scheduler = DDPMScheduler.from_pretrained(BASE_MODEL, subfolder="scheduler")

for module in [vae, encoder_1, encoder_2]:
    module.requires_grad_(False)
unet.requires_grad_(False)
unet.add_adapter(LoraConfig(
    r=LORA_RANK,
    lora_alpha=LORA_RANK,
    init_lora_weights="gaussian",
    target_modules=["to_k", "to_q", "to_v", "to_out.0"],
))

vae.to(accelerator.device)
encoder_1.to(accelerator.device)
encoder_2.to(accelerator.device)
trainable = [parameter for parameter in unet.parameters() if parameter.requires_grad]
optimizer = bnb.optim.AdamW8bit(trainable, lr=LEARNING_RATE)
dataloader = DataLoader(ReferenceDataset(), batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
unet, optimizer, dataloader = accelerator.prepare(unet, optimizer, dataloader)

# COMMAND ----------

mlflow.set_experiment(EXPERIMENT_NAME)
with mlflow.start_run() as run:
    mlflow.log_params({
        "base_model": BASE_MODEL,
        "resolution": RESOLUTION,
        "batch_size": BATCH_SIZE,
        "gradient_accumulation": GRADIENT_ACCUMULATION,
        "lora_rank": LORA_RANK,
        "learning_rate": LEARNING_RATE,
        "max_steps": MAX_STEPS,
        "reference_images": len(image_paths),
    })
    mlflow.log_artifact(str(METADATA_PATH), artifact_path="training_data")

    step = 0
    started = time.time()
    unet.train()
    while step < MAX_STEPS:
        for batch in dataloader:
            with accelerator.accumulate(unet):
                with torch.no_grad(), accelerator.autocast():
                    pixels = batch["pixel_values"].to(accelerator.device, dtype=torch.float16)
                    prompt_embeddings, pooled = encode_prompts(
                        [encoder_1, encoder_2],
                        [tokenizer_1, tokenizer_2],
                        batch["caption"],
                        accelerator.device,
                    )
                    latents = vae.encode(pixels).latent_dist.sample() * vae.config.scaling_factor
                    noise = torch.randn_like(latents)
                    timesteps = torch.randint(
                        0, scheduler.config.num_train_timesteps,
                        (latents.shape[0],), device=accelerator.device,
                    ).long()
                    noisy = scheduler.add_noise(latents, noise, timesteps)
                    time_ids = torch.tensor(
                        [RESOLUTION, RESOLUTION, 0, 0, RESOLUTION, RESOLUTION],
                        device=accelerator.device,
                        dtype=torch.float16,
                    ).repeat(latents.shape[0], 1)

                with accelerator.autocast():
                    prediction = unet(
                        noisy,
                        timesteps,
                        encoder_hidden_states=prompt_embeddings,
                        added_cond_kwargs={"text_embeds": pooled, "time_ids": time_ids},
                    ).sample
                    loss = torch.nn.functional.mse_loss(prediction.float(), noise.float())
                accelerator.backward(loss)
                optimizer.step()
                optimizer.zero_grad()

            if accelerator.sync_gradients:
                step += 1
                if step % 10 == 0:
                    mlflow.log_metric("train_loss", float(loss.detach().cpu()), step=step)
                    print(f"step={step}/{MAX_STEPS} loss={float(loss):.5f}")
                if step >= MAX_STEPS:
                    break

    output = OUTPUT_ROOT / run.info.run_id
    output.mkdir(parents=True, exist_ok=True)
    unwrapped = accelerator.unwrap_model(unet)
    lora_state = convert_state_dict_to_diffusers(get_peft_model_state_dict(unwrapped))
    StableDiffusionXLPipeline.save_lora_weights(
        save_directory=str(output),
        unet_lora_layers=lora_state,
    )
    mlflow.log_metric("train_minutes", (time.time() - started) / 60)
    mlflow.log_artifacts(str(output), artifact_path="lora_adapter")
    print({"run_id": run.info.run_id, "adapter_path": str(output)})
