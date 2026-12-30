#!/bin/bash
# Prepare the client machine: a Python venv with numpy and Pillow, next to
# this script. ffmpeg must be installed by the system package manager.
set -euo pipefail
cd "$(dirname "$0")"

command -v python3 >/dev/null || { echo "python3 is missing" >&2; exit 1; }
python3 -c 'import sys; sys.exit(sys.version_info < (3, 10))' \
  || { echo "Python 3.10 or newer is needed" >&2; exit 1; }
if ! command -v ffmpeg >/dev/null; then
  echo "ffmpeg is missing: install it (apt install ffmpeg, dnf install ffmpeg," >&2
  echo "brew install ffmpeg, or in a toolbox/distrobox on an immutable system)" >&2
  exit 1
fi

[ -d venv ] || python3 -m venv venv
venv/bin/pip install --upgrade pip >/dev/null
venv/bin/pip install -r requirements.txt
chmod +x svi-long wan-clip
echo "Ready. Example:"
echo "  COMFY_URL=http://192.168.0.66:8188 ./svi-long check"
