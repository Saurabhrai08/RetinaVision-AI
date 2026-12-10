from base64 import b64encode
from contextlib import asynccontextmanager
from io import BytesIO
import json
import math
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.staticfiles import StaticFiles
import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError
import torch

from vascular_features import measure_mask
from vessel_model import RVSAttentionUNet

ROOT = Path(__file__).resolve().parent
MAX_BYTES = 15 * 1024 * 1024
MAX_PIXELS = 24_000_000
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}
THRESHOLD = json.loads((ROOT / "models/vessel_glaucoma_screening_config.json").read_text())["threshold"]


def load_model():
    checkpoint = torch.load(ROOT / "models/attention_unet_best.pth", map_location="cpu", weights_only=True)
    model = RVSAttentionUNet(in_channels=1, base_channels=16)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    return model.eval()


def encode_map(array):
    buffer = BytesIO()
    Image.fromarray(array).save(buffer, format="PNG")
    return "data:image/png;base64," + b64encode(buffer.getvalue()).decode("ascii")


@torch.inference_mode()
def screen_image(model, image, include_maps=False):
    rgb = image.convert("RGB").resize((256, 256), Image.Resampling.BILINEAR)
    green = (np.asarray(rgb, dtype=np.float32) / 255.0)[:, :, 1]
    tensor = torch.from_numpy(green)[None, None]
    vessel_probability = torch.sigmoid(model(tensor))[0, 0].numpy()
    mask = vessel_probability >= 0.5
    density = float(mask.mean())
    # Exact fitted scaler and logistic regression parameters verified on the saved batch.
    standardized = (density - 0.07341583251953125) / 0.013300518481071853
    logit = -0.12048984784564999 - 0.4950795075369358 * standardized
    score = 1 / (1 + math.exp(-logit))
    result = {"vessel_density": density, "score": score, "threshold": THRESHOLD,
              "above_threshold": score >= THRESHOLD}
    if include_maps:
        skeleton, measurements = measure_mask(mask)
        green_bytes = np.rint(green * 255).astype(np.uint8)
        contrast = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(green_bytes)
        result["measurements"] = measurements
        result["maps"] = {
            "green": encode_map(green_bytes),
            "contrast": encode_map(contrast),
            "probability": encode_map(np.rint(vessel_probability * 255).astype(np.uint8)),
            "mask": encode_map(mask.astype(np.uint8) * 255),
            "skeleton": encode_map(skeleton.astype(np.uint8) * 255),
        }
    return result


def analyze_bytes(model, content):
    try:
        with Image.open(BytesIO(content)) as image:
            if image.format not in ALLOWED_FORMATS:
                raise HTTPException(415, "Choose a JPEG, PNG, or WebP image.")
            if image.width * image.height > MAX_PIXELS:
                raise HTTPException(413, "Choose an image under 24 megapixels.")
            return screen_image(model, image, include_maps=True)
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise HTTPException(422, "The image could not be decoded.") from exc


@asynccontextmanager
async def lifespan(app):
    torch.set_num_threads(2)
    app.state.model = load_model()
    yield


app = FastAPI(lifespan=lifespan)


@app.post("/api/screen")
async def screen(request: Request):
    content = bytearray()
    async for chunk in request.stream():
        if len(content) + len(chunk) > MAX_BYTES:
            raise HTTPException(413, "Choose an image under 15 MB.")
        content.extend(chunk)
    return await run_in_threadpool(analyze_bytes, request.app.state.model, content)


app.mount("/", StaticFiles(directory=ROOT / "static", html=True), name="website")
