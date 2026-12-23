#!/usr/bin/env python3
"""H3 Image at 1024 through the app path (preset -> FlatBuffer -> server)."""

import json
import sys
import time

import numpy as np

sys.path.insert(0, "dev/DTgRPCconnector")
import app  # noqa: E402
import model_catalog  # noqa: E402
import settings_manager  # noqa: E402
from drawthings_client import DrawThingsClient  # noqa: E402
from model_metadata import ModelMetadata  # noqa: E402

MODEL_NAME = "MiniMax H3 Image (4-bit S)"
PRESET = "MiniMax H3 Image — 1024 safe"
PROMPT = "a red ball on a white table"

client = DrawThingsClient("192.168.2.150:7859", insecure=False, verify_ssl=False,
                          ssl_cert_path="dev/DTgRPCconnector/root_ca.crt")
print("echo:", client.echo("t").message, flush=True)
raw = json.loads(client.echo("list_files").override.models)

app.settings.update_config(grpc_server="192.168.2.150:7859")
app.state.grpc_client = client
app.state.model_catalog = model_catalog.build_catalog(
    raw, settings_manager.settings.load_model_presets()
)
app.state.model_name_to_file = {
    e["name"]: e["file"] for e in app.state.model_catalog
}
app.state.grpc_metadata = ModelMetadata("192.168.2.150:7859")
app.state.grpc_metadata._models_cache = raw
app.state.current_model_base_resolution = 1024

values = app.on_preset_selected(PRESET)
steps, cfg, sampler, shift, clip_skip = values[0], values[1], values[3], values[4], values[12]
print(f"preset: steps={steps} cfg={cfg} sampler={sampler} shift={shift} "
      f"clip_skip={clip_skip} tiling={app.state.preset_tiling}", flush=True)

started = time.time()
last = None
for item in app.generate_image(
    PROMPT, MODEL_NAME, "None", 0.6, "None", 0.6,
    steps, cfg, sampler, "1:1 (Square)", "1x", 11, "", shift, False, 2, False,
    False, 0, 0, 0.7, clip_skip, False, 0.3,
):
    last = item
elapsed = time.time() - started

image, status = last
print(f"\n{elapsed:.1f}s -> {'image' if image is not None else 'FAILED'}", flush=True)
if image is not None:
    out = "outputs/h3_image_1024_test.png"
    image.save(out)
    arr = np.asarray(image.convert("RGB"), dtype=np.float32)
    print(f"saved {out} | std={arr.std():.1f} mean={arr.mean():.1f}")
else:
    print(status[:600])
