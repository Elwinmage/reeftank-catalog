#!/bin/bash
# Install what svi_long.py needs on the ComfyUI server:
#   - custom nodes ComfyUI-GGUF (GGUF loader) and ComfyUI-KJNodes
#     (WanImageToVideoSVIPro),
#   - Wan 2.2 I2V A14B (high and low noise, GGUF), its lightx2v 4-step LoRAs,
#     the SVI 2.0 Pro LoRAs, the umt5 text encoder and the Wan 2.1 VAE.
# Run it inside the "comfy" distrobox. It can be run again: finished files are
# skipped, interrupted downloads are resumed.
#
# Usage: install_svi.sh [--update-comfy]
#   QUANT=Q3_K_M install_svi.sh     # smaller models (default Q4_K_M)
#   COMFY_DIR=/path/to/ComfyUI install_svi.sh
set -euo pipefail

COMFY="${COMFY_DIR:-$HOME/ComfyUI}"
QUANT="${QUANT:-Q4_K_M}"
HF="https://huggingface.co"
WAN21="$HF/Comfy-Org/Wan_2.1_ComfyUI_repackaged/resolve/main/split_files"
WAN22="$HF/Comfy-Org/Wan_2.2_ComfyUI_Repackaged/resolve/main/split_files"
GGUF="$HF/QuantStack/Wan2.2-I2V-A14B-GGUF/resolve/main"
SVI="$HF/Kijai/WanVideo_comfy/resolve/main/LoRAs/Stable-Video-Infinity/v2.0"

if [ ! -f "$COMFY/main.py" ]; then
  echo "No ComfyUI in $COMFY (set COMFY_DIR)" >&2
  exit 1
fi
for tool in git curl; do
  command -v "$tool" >/dev/null || { echo "$tool is missing: sudo apt install -y $tool" >&2; exit 1; }
done

# fetch <url> <directory>: resumable download, skipped if the file is there
fetch() {
  local url="$1" dir="$2" name
  name="$(basename "$url")"
  mkdir -p "$dir"
  if [ -s "$dir/$name" ]; then
    echo "== $name: already there"
    return
  fi
  echo "== $name"
  curl -fL -C - --retry 5 --retry-delay 5 -o "$dir/$name.part" "$url"
  mv "$dir/$name.part" "$dir/$name"
}

# node <git url>: clone or update a custom node, then its requirements
node() {
  local url="$1" dir
  dir="$COMFY/custom_nodes/$(basename "$url" .git)"
  if [ -d "$dir/.git" ]; then
    echo "== update $(basename "$dir")"
    git -C "$dir" pull --ff-only
  else
    git clone "$url" "$dir"
  fi
  if [ -f "$dir/requirements.txt" ]; then
    pip install -r "$dir/requirements.txt"
  fi
}

echo "Free space for the models (about 25 GB needed with Q4_K_M):"
df -h "$COMFY/models" | tail -1

source "$COMFY/venv/bin/activate"

# WanImageToVideoSVIPro needs a recent ComfyUI and KJNodes
if [ "${1:-}" = "--update-comfy" ]; then
  echo "== update ComfyUI"
  git -C "$COMFY" pull --ff-only
  pip install -r "$COMFY/requirements.txt"
fi
node https://github.com/city96/ComfyUI-GGUF
pip install --upgrade gguf
node https://github.com/kijai/ComfyUI-KJNodes

# Wan 2.2 I2V A14B: two models, high noise (first steps) and low noise (last)
fetch "$GGUF/HighNoise/Wan2.2-I2V-A14B-HighNoise-$QUANT.gguf" "$COMFY/models/unet"
fetch "$GGUF/LowNoise/Wan2.2-I2V-A14B-LowNoise-$QUANT.gguf" "$COMFY/models/unet"
# Text encoder and VAE (the same as Wan 2.1: already there if installed before)
fetch "$WAN21/text_encoders/umt5_xxl_fp8_e4m3fn_scaled.safetensors" "$COMFY/models/text_encoders"
fetch "$WAN21/vae/wan_2.1_vae.safetensors" "$COMFY/models/vae"
# 4-step LoRAs (lightx2v) and the SVI 2.0 Pro LoRAs, high and low noise
fetch "$WAN22/loras/wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors" "$COMFY/models/loras"
fetch "$WAN22/loras/wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors" "$COMFY/models/loras"
fetch "$SVI/SVI_v2_PRO_Wan2.2-I2V-A14B_HIGH_lora_rank_128_fp16.safetensors" "$COMFY/models/loras"
fetch "$SVI/SVI_v2_PRO_Wan2.2-I2V-A14B_LOW_lora_rank_128_fp16.safetensors" "$COMFY/models/loras"

if [ "$QUANT" != "Q4_K_M" ]; then
  echo
  echo "QUANT=$QUANT: set \"high\" and \"low\" in svi_long.json to"
  echo "  Wan2.2-I2V-A14B-HighNoise-$QUANT.gguf / Wan2.2-I2V-A14B-LowNoise-$QUANT.gguf"
fi
echo
echo "Done. Restart ComfyUI (systemctl --user restart comfyui), then from the"
echo "other machine: python svi_long.py check --comfy http://<server>:8188"
