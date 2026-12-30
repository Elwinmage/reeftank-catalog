#!/usr/bin/env python3
"""A long video (15-30 s) grown from one picture by Wan 2.2 + SVI 2.0 Pro (ComfyUI).

Wan makes about 5 s at a time. Stable Video Infinity (SVI 2.0 Pro, two LoRAs
of Wan 2.2 I2V A14B) is trained to chain such clips without drifting: every
segment is conditioned on the start picture (the anchor) and on the last
latent of the segment before. There is no loop and no last picture: the video
only follows its prompt. The prompt of a scene is a description with one
`beat` per segment (what happens in it); the last beat is used again when
there are more segments than beats.

Each segment is one ComfyUI job: it saves its frames (PNG) and its latent,
which the script sends back to ComfyUI for the next segment. The script runs
on any machine that reaches ComfyUI (`--comfy http://server:8188`, or the
COMFY_URL variable); the models and the nodes are on the server
(`install_svi.sh`). It needs only Python 3.10+, numpy, Pillow and ffmpeg.

    python svi_long.py check --comfy http://192.168.0.66:8188
    python svi_long.py --image photo.jpg --prompt "A man walking. [BEAT]" \\
        --beat "He walks along the road, a red car passes." \\
        --beat "He arrives in a little town." --comfy http://192.168.0.66:8188
    python svi_long.py assemble photo --interpolate 32

Any photo is used whole (no crop): it is only scaled to about 832x480 pixels
in its own ratio (`--resolution 720` for 1280x720). There is one segment of
5 s per `--beat`; `--seconds` gives a length instead.

The work goes to `videos/<name>/` (next to this script, or `--work`): the
start picture, one folder per segment (its frames and `latent.latent`),
`long.json` (settings, seeds, prompts) and `<name>.mp4`. `run` goes on where
it stopped: the segments already made are kept (`--redo N` makes segment N
and the next ones again). The workflow is built here, with the models of
`svi_long.json`.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent
PROMPT_FILE = HERE / "svi_long.json"
DEFAULT_COMFY = os.environ.get("COMFY_URL", "http://127.0.0.1:8188")
#: Time a single request to ComfyUI may take (s)
REQUEST_TIMEOUT = 60
DEFAULT_SCENE = "fish_in_coral"
STATE = "long.json"
START = "start.png"
LATENT = "latent.latent"
#: Colour correction of a segment (optional): the gains are kept in this range
GAIN_RANGE = (0.8, 1.25)
TIMEOUT = 3600.0
#: Nodes the workflow needs besides the model loaders
NODES = (
    "WanImageToVideoSVIPro",
    "KSamplerAdvanced",
    "SaveLatent",
    "LoadLatent",
    "SaveImage",
)


# ---------------------------------------------------------------------------
# ComfyUI client
# ---------------------------------------------------------------------------


class ComfyError(Exception):
    """A job ComfyUI did not do; `fatal` when the next ones cannot work either."""

    def __init__(self, message: str, *, fatal: bool = False) -> None:
        super().__init__(message)
        self.fatal = fatal


def _call(
    url: str, data: bytes | None = None, headers: dict[str, str] | None = None
) -> bytes:
    """One request to ComfyUI; a fatal error when it cannot be reached."""
    request = urllib.request.Request(url, data=data, headers=headers or {})
    try:
        with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT) as response:
            return response.read()
    except urllib.error.HTTPError as err:
        detail = err.read().decode("utf-8", "replace")[:500]
        raise ComfyError(f"HTTP {err.code} {detail}".strip()) from err
    except (urllib.error.URLError, TimeoutError, ConnectionError) as err:
        raise ComfyError(f"ComfyUI not reachable: {err}", fatal=True) from err


def _json(blob: bytes) -> dict[str, Any]:
    try:
        data = json.loads(blob)
    except ValueError as err:
        raise ComfyError("ComfyUI did not answer JSON") from err
    if not isinstance(data, dict):
        raise ComfyError("ComfyUI did not answer a JSON object")
    return data


def upload(base: str, path: Path, name: str) -> str:
    """Send a file to the input folder of ComfyUI; the name to load it by."""
    boundary = uuid.uuid4().hex
    body = b"".join(
        [
            f'--{boundary}\r\nContent-Disposition: form-data; name="image"; '
            f'filename="{name}"\r\nContent-Type: application/octet-stream'
            "\r\n\r\n".encode(),
            path.read_bytes(),
            f'\r\n--{boundary}\r\nContent-Disposition: form-data; name="overwrite"'
            f"\r\n\r\ntrue\r\n--{boundary}--\r\n".encode(),
        ]
    )
    answer = _json(
        _call(
            f"{base}/upload/image",
            body,
            {"Content-Type": f"multipart/form-data; boundary={boundary}"},
        )
    )
    folder = answer.get("subfolder") or ""
    return f"{folder}/{answer['name']}" if folder else str(answer["name"])


def queue(base: str, workflow: dict[str, Any]) -> str:
    """Queue a workflow; its prompt id."""
    body = json.dumps({"prompt": workflow, "client_id": uuid.uuid4().hex}).encode()
    answer = _json(_call(f"{base}/prompt", body, {"Content-Type": "application/json"}))
    if not answer.get("prompt_id"):
        raise ComfyError(f"workflow refused: {answer.get('error') or answer}")
    return str(answer["prompt_id"])


def _failure(status: dict[str, Any]) -> str:
    """The error of a failed workflow, without the inputs ComfyUI dumps with it."""
    for message in status.get("messages") or []:
        if (
            isinstance(message, list)
            and len(message) == 2
            and message[0] == "execution_error"
            and isinstance(message[1], dict)
        ):
            error = message[1]
            text = " ".join(
                str(error.get(key, "")).strip()
                for key in ("node_type", "exception_type", "exception_message")
            )
            return " ".join(text.split())[:500]
    return "no error message"


def wait(
    base: str,
    prompt_id: str,
    timeout: float,
    poll: float = 5.0,
    sleep: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """The outputs of a queued workflow, once it is done."""
    waited = 0.0
    while True:
        history = _json(_call(f"{base}/history/{prompt_id}"))
        entry = history.get(prompt_id)
        if isinstance(entry, dict):
            status = entry.get("status") or {}
            if status.get("status_str") == "error":
                raise ComfyError(f"the workflow failed: {_failure(status)}")
            if status.get("completed", True):
                return entry.get("outputs") or {}
        if waited >= timeout:
            raise ComfyError(f"nothing after {timeout:g} s")
        sleep(poll)
        waited += poll


def fetch(base: str, item: dict[str, Any]) -> bytes:
    """The bytes of a file ComfyUI wrote."""
    query = urllib.parse.urlencode(
        {
            "filename": item["filename"],
            "subfolder": item.get("subfolder", ""),
            "type": item.get("type", "output"),
        }
    )
    return _call(f"{base}/view?{query}")


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", "utf-8")


def _read_json(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


# ---------------------------------------------------------------------------
# Settings and plan
# ---------------------------------------------------------------------------


def load_spec(path: Path = PROMPT_FILE) -> dict[str, Any]:
    """The settings: models, sampling, size, frames per segment, scenes."""
    spec = json.loads(path.read_text(encoding="utf-8"))
    frames, overlap = int(spec["frames"]), int(spec["overlap"])
    if (frames - 1) % 4:
        raise SystemExit(f"{path}: frames must be 4n + 1 (Wan), not {frames}")
    if not 0 <= overlap < frames:
        raise SystemExit(f"{path}: overlap must be between 0 and frames - 1")
    sampling = spec["sampling"]
    if not 0 < int(sampling["switch"]) < int(sampling["steps"]):
        raise SystemExit(f"{path}: the switch step must be inside the steps")
    return spec


def segment_count(seconds: float, fps: int, frames: int, overlap: int) -> int:
    """How many segments make at least `seconds` of video."""
    wanted = round(seconds * fps) + 1
    if wanted <= frames:
        return 1
    return 1 + math.ceil((wanted - frames) / (frames - overlap))


def total_frames(count: int, frames: int, overlap: int) -> int:
    """The frames of a video of `count` segments."""
    return frames + (count - 1) * (frames - overlap)


def segment_prompts(
    spec: dict[str, Any],
    count: int,
    scene: str | None = None,
    prompt: str | None = None,
    beats: list[str] | None = None,
) -> list[str]:
    """The prompt of every segment: the scene (or `prompt`) and its beats."""
    if prompt is None:
        scenes = spec.get("scenes") or {}
        name = scene or DEFAULT_SCENE
        if name not in scenes:
            raise SystemExit(f"no scene {name!r} (scenes: {', '.join(scenes)})")
        prompt = str(scenes[name]["prompt"])
        beats = beats or [str(b) for b in scenes[name].get("beats") or []]
    beats = beats or [""]
    out = []
    for index in range(count):
        beat = beats[min(index, len(beats) - 1)]
        if "[BEAT]" in prompt:
            text = prompt.replace("[BEAT]", beat)
        else:
            text = f"{prompt} {beat}"
        out.append(" ".join(text.split()))
    return out


# ---------------------------------------------------------------------------
# Workflow
# ---------------------------------------------------------------------------


def _model_chain(
    nodes: dict[str, Any],
    name: str,
    loader: str,
    unet: str,
    loras: list[list[Any]],
    shift: float,
) -> list[Any]:
    """Loader, LoRAs, sampling shift of one of the two models; its output."""
    inputs: dict[str, Any] = {"unet_name": unet}
    if loader == "UNETLoader":
        inputs["weight_dtype"] = "default"
    nodes[f"{name}_unet"] = {"class_type": loader, "inputs": inputs}
    model: list[Any] = [f"{name}_unet", 0]
    for index, (lora, strength) in enumerate(loras):
        if not lora or float(strength) == 0:
            continue
        key = f"{name}_lora{index}"
        nodes[key] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {
                "lora_name": lora,
                "strength_model": float(strength),
                "model": model,
            },
        }
        model = [key, 0]
    nodes[f"{name}_model"] = {
        "class_type": "ModelSamplingSD3",
        "inputs": {"shift": shift, "model": model},
    }
    return [f"{name}_model", 0]


def build_workflow(
    spec: dict[str, Any],
    *,
    start: str,
    previous: str | None,
    prompt: str,
    seed: int,
    prefix: str,
) -> dict[str, Any]:
    """The API workflow of one segment.

    `start` is the uploaded start picture (the anchor of every segment),
    `previous` the uploaded latent of the segment before (none for the first).
    The high noise model makes the first steps, the low noise one the rest.
    """
    models, sampling = spec["models"], spec["sampling"]
    loader = str(models.get("unet_loader", "UnetLoaderGGUF"))
    shift = float(sampling.get("shift", 5.0))
    nodes: dict[str, Any] = {
        "clip": {
            "class_type": "CLIPLoader",
            "inputs": {"clip_name": models["clip"], "type": "wan", "device": "default"},
        },
        "vae": {"class_type": "VAELoader", "inputs": {"vae_name": models["vae"]}},
        "positive": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": prompt, "clip": ["clip", 0]},
        },
        "negative": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": str(spec.get("negative", "")), "clip": ["clip", 0]},
        },
        "start": {"class_type": "LoadImage", "inputs": {"image": start}},
        "anchor": {
            "class_type": "VAEEncode",
            "inputs": {"pixels": ["start", 0], "vae": ["vae", 0]},
        },
    }
    high = _model_chain(
        nodes, "high", loader, models["high"], models.get("loras_high") or [], shift
    )
    low = _model_chain(
        nodes, "low", loader, models["low"], models.get("loras_low") or [], shift
    )
    svi: dict[str, Any] = {
        "positive": ["positive", 0],
        "negative": ["negative", 0],
        "length": int(spec["frames"]),
        "anchor_samples": ["anchor", 0],
        "motion_latent_count": int(spec.get("motion_latents", 1)),
    }
    if previous is not None:
        nodes["previous"] = {"class_type": "LoadLatent", "inputs": {"latent": previous}}
        svi["prev_samples"] = ["previous", 0]
    nodes["svi"] = {"class_type": "WanImageToVideoSVIPro", "inputs": svi}
    steps, switch = int(sampling["steps"]), int(sampling["switch"])
    common = {
        "noise_seed": seed,
        "steps": steps,
        "cfg": float(sampling.get("cfg", 1.0)),
        "sampler_name": str(sampling.get("sampler", "euler")),
        "scheduler": str(sampling.get("scheduler", "simple")),
        "positive": ["svi", 0],
        "negative": ["svi", 1],
    }
    nodes["sample_high"] = {
        "class_type": "KSamplerAdvanced",
        "inputs": {
            **common,
            "model": high,
            "add_noise": "enable",
            "latent_image": ["svi", 2],
            "start_at_step": 0,
            "end_at_step": switch,
            "return_with_leftover_noise": "enable",
        },
    }
    nodes["sample_low"] = {
        "class_type": "KSamplerAdvanced",
        "inputs": {
            **common,
            "model": low,
            "add_noise": "disable",
            "latent_image": ["sample_high", 0],
            "start_at_step": switch,
            "end_at_step": 10000,
            "return_with_leftover_noise": "disable",
        },
    }
    nodes["save_latent"] = {
        "class_type": "SaveLatent",
        "inputs": {
            "samples": ["sample_low", 0],
            "filename_prefix": f"latents/{prefix}",
        },
    }
    nodes["decode"] = {
        "class_type": "VAEDecode",
        "inputs": {"samples": ["sample_low", 0], "vae": ["vae", 0]},
    }
    nodes["save"] = {
        "class_type": "SaveImage",
        "inputs": {"images": ["decode", 0], "filename_prefix": prefix},
    }
    return nodes


def files_of(outputs: dict[str, Any], kind: str) -> list[dict[str, Any]]:
    """The files a workflow saved of a kind (`images`, `latents`), in order."""
    found = []
    for node in outputs.values():
        for item in (node or {}).get(kind) or []:
            if isinstance(item, dict) and item.get("filename"):
                found.append(item)
    if not found:
        raise ComfyError(f"the workflow saved no {kind}")
    return sorted(found, key=lambda i: (i.get("subfolder", ""), i["filename"]))


def model_checks(spec: dict[str, Any]) -> list[tuple[str, str, str]]:
    """(node, input, file) of every model the workflow loads."""
    models = spec["models"]
    loader = str(models.get("unet_loader", "UnetLoaderGGUF"))
    checks = [
        (loader, "unet_name", str(models["high"])),
        (loader, "unet_name", str(models["low"])),
        ("CLIPLoader", "clip_name", str(models["clip"])),
        ("VAELoader", "vae_name", str(models["vae"])),
    ]
    for lora, strength in [
        *(models.get("loras_high") or []),
        *(models.get("loras_low") or []),
    ]:
        if lora and float(strength):
            checks.append(("LoraLoaderModelOnly", "lora_name", str(lora)))
    return checks


def choices_of(info: dict[str, Any], node: str, name: str) -> list[str] | None:
    """The values ComfyUI offers for a combo input (old and new object_info)."""
    inputs = (info.get(node) or {}).get("input") or {}
    for group in ("required", "optional"):
        spec = (inputs.get(group) or {}).get(name)
        if not spec:
            continue
        if isinstance(spec[0], list):
            return [str(v) for v in spec[0]]
        if len(spec) > 1 and isinstance(spec[1], dict):
            return [str(v) for v in spec[1].get("options") or []]
    return None


# ---------------------------------------------------------------------------
# Frames
# ---------------------------------------------------------------------------


#: Pixels of a video frame by resolution (Wan 2.2: 480p, the size SVI is
#: trained on, or 720p, about twice slower)
RESOLUTIONS = {"480": 832 * 480, "720": 1280 * 720}


def video_size(
    width: int, height: int, area: int, multiple: int = 16
) -> tuple[int, int]:
    """The video size of a picture: its own ratio, about `area` pixels, sides
    rounded to `multiple` (what Wan needs). Nothing is cut off."""
    scale = math.sqrt(area / (width * height))
    return (
        max(multiple, round(width * scale / multiple) * multiple),
        max(multiple, round(height * scale / multiple) * multiple),
    )


def load_picture(path: Path) -> Image.Image:
    """A photo as it is shown: turned as its EXIF says, in sRGB, RGB."""
    image = ImageOps.exif_transpose(Image.open(path))
    profile = image.info.get("icc_profile")
    if profile:
        try:
            from PIL import ImageCms

            source = ImageCms.ImageCmsProfile(io.BytesIO(profile))
            target = ImageCms.createProfile("sRGB")
            image = ImageCms.profileToProfile(image.convert("RGB"), source, target)
        except Exception:
            pass
    return image.convert("RGB")


def start_picture(path: Path, area: int) -> Image.Image:
    """The start picture of a video: the whole photo, scaled to the video size."""
    image = load_picture(path)
    size = video_size(image.width, image.height, area)
    if image.size == size:
        return image
    return image.resize(size, Image.Resampling.LANCZOS)


def match_colours(
    frames: list[np.ndarray], ours: list[np.ndarray], theirs: list[np.ndarray]
) -> list[np.ndarray]:
    """`frames` set back to the colours of `theirs`, measured on `ours`.

    `ours` and `theirs` are the same moment in the new segment and in the one
    before: per channel, the mean and the spread of `ours` are brought to
    those of `theirs`. Small, safe steps only.
    """
    a = np.stack(ours).astype(np.float32).reshape(-1, 3)
    b = np.stack(theirs).astype(np.float32).reshape(-1, 3)
    gain = np.clip(b.std(axis=0) / np.maximum(a.std(axis=0), 1.0), *GAIN_RANGE)
    offset = b.mean(axis=0) - a.mean(axis=0) * gain
    return [
        np.clip(f.astype(np.float32) * gain + offset + 0.5, 0, 255).astype(np.uint8)
        for f in frames
    ]


def latent_is_broken(blob: bytes) -> bool:
    """Does a saved latent (safetensors) hold NaN or infinite values?"""
    import struct

    try:
        size = struct.unpack("<Q", blob[:8])[0]
        header = json.loads(blob[8 : 8 + size])
        info = header["latent_tensor"]
        start, end = info["data_offsets"]
        raw = blob[8 + size + start : 8 + size + end]
        kind = info["dtype"]
    except (struct.error, ValueError, KeyError, TypeError):
        return False  # not a latent we can read: let ComfyUI judge
    if kind == "BF16":
        data = (np.frombuffer(raw, np.uint16).astype(np.uint32) << 16).view(np.float32)
    elif kind in ("F16", "F32"):
        data = np.frombuffer(raw, np.float16 if kind == "F16" else np.float32)
    else:
        return False
    return not bool(np.isfinite(data).all())


def frames_are_black(frames: list[np.ndarray]) -> bool:
    """Is a segment black (what ComfyUI writes when the sampling gave NaN)?"""
    picks = frames[:: max(1, len(frames) // 8)]
    return bool(picks) and max(float(f.mean()) for f in picks) < 2.0


def segment_dir(work: Path, index: int) -> Path:
    return work / f"seg{index:02d}"


def read_segment(folder: Path) -> list[np.ndarray]:
    return [
        np.asarray(Image.open(p).convert("RGB")) for p in sorted(folder.glob("*.png"))
    ]


def write_frames(folder: Path, frames: list[np.ndarray]) -> None:
    for old in folder.glob("*.png"):
        old.unlink()
    folder.mkdir(parents=True, exist_ok=True)
    for index, frame in enumerate(frames):
        Image.fromarray(frame).save(folder / f"{index:04d}.png")


def _small(frame: np.ndarray) -> np.ndarray:
    """A reduced float copy of a frame, for quick comparisons."""
    step = max(1, min(frame.shape[0], frame.shape[1]) // 120)
    return frame[::step, ::step].astype(np.float32)


def difference(
    a: np.ndarray, b: np.ndarray, weights: np.ndarray | None = None
) -> float:
    """Gap between two frames (0-255): mean, or weighted towards `weights`."""
    gap = np.abs(_small(a) - _small(b)).mean(axis=-1)
    if weights is None:
        return float(gap.mean())
    return float((gap * weights).sum())


def motion_weights(frames: list[np.ndarray]) -> np.ndarray | None:
    """Where the last frames move (the fish), as weights summing to 1.

    The water and the still corals make most of a frame: compared as a whole,
    two moments of the fish look alike. The moving part tells them apart.
    """
    if len(frames) < 2:
        return None
    moved = np.abs(_small(frames[-1]) - _small(frames[max(0, len(frames) - 5)])).mean(
        axis=-1
    )
    moved = np.where(moved > np.percentile(moved, 90), moved, 0.0)
    total = float(moved.sum())
    return moved / total if total > 0 else None


def join_point(
    before: list[np.ndarray], after: list[np.ndarray], window: int, span: int = 3
) -> tuple[int, float]:
    """The frame of `after` that is the last frame of `before`, and its gap.

    A next SVI segment starts on the anchor (frame 0), then plays again about
    the end of the segment before (the latent it was given): the last `span`
    frames of `before` are looked for in `after`, mostly where things move.
    """
    weights = motion_weights(before)
    tail = before[-span:]
    best: tuple[float, int] | None = None
    for k in range(1, min(window, len(after) - 1) + 1):
        pairs = [(tail[-1 - j], after[k - j]) for j in range(len(tail)) if k - j >= 1]
        gap = sum(difference(a, b, weights) for a, b in pairs) / len(pairs)
        if best is None or gap < best[0]:
            best = (gap, k)
    assert best is not None
    return best[1], best[0]


def join_sheet(
    before: list[np.ndarray], after: list[np.ndarray], index: int
) -> Image.Image:
    """A picture of a join: the last 8 frames of the segment before (top row),
    the first 12 of the next one (bottom row, the chosen frame framed in red)."""
    top, bottom = before[-8:], after[:12]
    width, height = top[-1].shape[1] // 4, top[-1].shape[0] // 4
    sheet = Image.new("RGB", (width * 12, height * 2 + 4), (40, 40, 40))
    for row, frames in enumerate((top, bottom)):
        for col, frame in enumerate(frames):
            thumb = Image.fromarray(frame).resize((width, height))
            x = (12 - len(frames)) * width + col * width if row == 0 else col * width
            sheet.paste(thumb, (x, row * (height + 4)))
    x = index * width
    for t in range(3):
        for y in range(height + 4, 2 * height + 4):
            for dx in (t, width - 1 - t):
                sheet.putpixel((x + dx, y), (255, 0, 0))
        for dx in range(width):
            sheet.putpixel((x + dx, height + 4 + t), (255, 0, 0))
            sheet.putpixel((x + dx, 2 * height + 3 - t), (255, 0, 0))
    return sheet


def joined(
    segments: list[list[np.ndarray]],
    overlap: int,
    align: bool = True,
    window: int = 12,
    blend: int = 3,
) -> tuple[list[np.ndarray], list[tuple[int, float]]]:
    """The frames of the video and, for every join, the frame it goes on after.

    With `align`, every next segment goes on after its frame closest to the
    end of the segment before (searched in its first `window` frames);
    otherwise its first `overlap` frames are left out. The `blend` frames
    that both segments show are cross-faded from the old one to the new one.
    """
    out = list(segments[0]) if segments else []
    joins: list[tuple[int, float]] = []
    for frames in segments[1:]:
        if align and len(frames) > 2:
            index, gap = join_point(out, frames, window)
        else:
            index = overlap - 1
            gap = difference(out[-1], frames[index]) if index >= 0 else 0.0
        joins.append((index, gap))
        shared = min(blend, index, len(out))  # never the anchor (frame 0)
        for j in range(shared):
            weight = (j + 1) / (shared + 1)
            old = out[len(out) - shared + j].astype(np.float32)
            new = frames[index - shared + 1 + j].astype(np.float32)
            out[len(out) - shared + j] = (
                old * (1 - weight) + new * weight + 0.5
            ).astype(np.uint8)
        out += frames[index + 1 :]
    return out, joins


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------


def story_prompts(
    spec: dict[str, Any], args: argparse.Namespace, state: dict[str, Any]
) -> list[str]:
    """The prompt of every segment, one segment (5 s) per beat.

    With `--seconds`, as many segments as needed (the last beat repeated).
    Without any text, the prompts of the video being made are kept.
    """
    told = args.prompt or args.beat or args.scene or args.seconds
    if not told and state.get("prompts"):
        return [str(p) for p in state["prompts"]]
    if args.seconds:
        fps, frames = int(spec["fps"]), int(spec["frames"])
        count = segment_count(args.seconds, fps, frames, int(spec["overlap"]))
    elif args.beat:
        count = len(args.beat)
    elif args.prompt:
        count = 1
    else:
        scene = (spec.get("scenes") or {}).get(args.scene or DEFAULT_SCENE) or {}
        count = max(1, len(scene.get("beats") or []))
    return segment_prompts(spec, count, args.scene, args.prompt, args.beat)


def safe_name(text: str) -> str:
    """A video name from a file name: letters, digits, `-` and `_` only."""
    name = "".join(c if c.isalnum() or c in "-_" else "_" for c in text).strip("_")
    return name or "video"


def plan(args: argparse.Namespace) -> int:
    spec = load_spec(args.prompts)
    fps, frames, overlap = int(spec["fps"]), int(spec["frames"]), int(spec["overlap"])
    prompts = story_prompts(spec, args, {})
    length = total_frames(len(prompts), frames, overlap)
    size = ""
    if args.image is not None:
        width, height = start_picture(args.image, RESOLUTIONS[args.resolution]).size
        size = f", {width}x{height}"
    print(
        f"{len(prompts)} segments of {frames} frames{size}: about "
        f"{(length - 1) / fps:.0f} s at {fps} fps"
    )
    for index, text in enumerate(prompts):
        print(f"[{index}] {text}")
    return 0


def check(args: argparse.Namespace) -> int:
    """Are the nodes and the models of the workflow known to ComfyUI?"""
    spec = load_spec(args.prompts)
    missing = 0
    for node in NODES:
        info = _json(_call(f"{args.comfy}/object_info/{node}"))
        if node not in info:
            print(f"missing node: {node}")
            missing += 1
    for node, name, value in model_checks(spec):
        info = _json(_call(f"{args.comfy}/object_info/{node}"))
        options = choices_of(info, node, name)
        if options is None:
            print(f"missing node: {node} (custom node not installed?)")
            missing += 1
        elif value not in options:
            print(f"missing model: {value} ({node}.{name})")
            missing += 1
        else:
            print(f"ok: {value}")
    print("ready" if not missing else f"{missing} missing")
    return 1 if missing else 0


def run(args: argparse.Namespace) -> int:
    spec = load_spec(args.prompts)
    if not args.name:
        if args.image is None:
            raise SystemExit("give --image (and/or a name to go on with a video)")
        args.name = safe_name(args.image.stem)
    work = args.work / args.name
    work.mkdir(parents=True, exist_ok=True)
    fps, frames, overlap = int(spec["fps"]), int(spec["frames"]), int(spec["overlap"])

    state = _read_json(work / STATE)
    if args.redo_all:
        state = {}
    if args.image is not None:
        start = start_picture(args.image, RESOLUTIONS[args.resolution])
        if (work / START).exists() and state.get("segments"):
            old = np.asarray(Image.open(work / START).convert("RGB"))
            if not np.array_equal(old, np.asarray(start)):
                raise SystemExit(
                    f"{work}: made from another picture (--redo-all to start again)"
                )
        start.save(work / START)
    if not (work / START).exists():
        raise SystemExit(f"{work}: no start picture yet (--image)")
    size = Image.open(work / START).size
    prompts = story_prompts(spec, args, state)
    count = len(prompts)
    base_seed = state.get("seed") if args.seed is None else args.seed
    if base_seed is None:
        base_seed = random.randrange(1 << 48)
    done: list[dict[str, Any]] = list(state.get("segments") or [])
    first = len(done) if args.redo is None else min(args.redo, len(done))
    first = min(first, count)
    done = done[:first]
    state.update(
        {
            "model": spec["model"],
            "seed": base_seed,
            "fps": fps,
            "frames": frames,
            "overlap": overlap,
            "size": list(size),
            "seconds": args.seconds,
            "prompts": prompts,
            "segments": done,
        }
    )

    start_name = upload(args.comfy, work / START, f"{args.name}_start.png")
    for index in range(first, count):
        previous = None
        if index > 0:
            latent = segment_dir(work, index - 1) / LATENT
            if not latent.is_file():
                raise SystemExit(f"{latent}: missing (--redo {index - 1})")
            previous = upload(
                args.comfy, latent, f"{args.name}_s{index - 1:02d}.latent"
            )
        seed = (base_seed + index) % (1 << 48)
        workflow = build_workflow(
            spec,
            start=start_name,
            previous=previous,
            prompt=prompts[index],
            seed=seed,
            prefix=f"reeftank_long/{args.name}_s{index:02d}",
        )
        print(f"segment {index + 1}/{count} ({size[0]}x{size[1]})...", flush=True)
        prompt_id = queue(args.comfy, workflow)
        outputs = wait(args.comfy, prompt_id, args.timeout, args.poll)
        made = [
            np.asarray(Image.open(io.BytesIO(fetch(args.comfy, item))).convert("RGB"))
            for item in files_of(outputs, "images")
        ]
        if index > 0 and overlap and spec.get("color_match"):
            # frames 1.. of a next segment play again the end of the one before
            before = read_segment(segment_dir(work, index - 1))[-overlap:]
            made = match_colours(made, made[1 : overlap + 1], before)
        latent = fetch(args.comfy, files_of(outputs, "latents")[-1])
        if frames_are_black(made) or latent_is_broken(latent):
            # Kept out: the next segment would start on it and be black too
            print(
                f"segment {index + 1}/{count} is black (NaN in the sampling): "
                "not kept. Run again with another seed, e.g.\n"
                f"  svi-long {args.name} --seed {random.randrange(1 << 31)}\n"
                "If it happens again, start ComfyUI with --bf16-unet "
                "--force-upcast-attention (or --force-fp32)."
            )
            _write_json(work / STATE, state)
            return 3
        folder = segment_dir(work, index)
        write_frames(folder, made)
        (folder / LATENT).write_bytes(latent)
        done.append(
            {
                "seed": seed,
                "prompt": prompts[index],
                "frames": len(made),
                "date": datetime.now(UTC).isoformat(timespec="seconds"),
            }
        )
        _write_json(work / STATE, state)
        print(f"segment {index + 1}/{count}: {len(made)} frames", flush=True)
    for extra in range(count, 100):  # segments of a longer earlier run
        if segment_dir(work, extra).exists():
            shutil.rmtree(segment_dir(work, extra))
    _write_json(work / STATE, state)
    return assemble(args)


def assemble(args: argparse.Namespace) -> int:
    """Put the segments together and encode the video (ffmpeg)."""
    work = args.work / args.name
    state = _read_json(work / STATE)
    segments = []
    for index in range(len(state.get("segments") or [])):
        frames = read_segment(segment_dir(work, index))
        if not frames:
            raise SystemExit(f"{segment_dir(work, index)}: no frames")
        segments.append(frames)
    if not segments:
        raise SystemExit(f"{work}: no segment made yet (run)")
    overlap = int(state["overlap"]) if args.overlap is None else args.overlap
    video, joins = joined(
        segments, overlap, align=args.overlap is None, blend=args.blend
    )
    for number, (index, gap) in enumerate(joins, start=1):
        print(
            f"join {number}: goes on after frame {index} of segment {number} (gap {gap:.1f})"
        )
        if args.sheets:
            sheet = join_sheet(segments[number - 1], segments[number], index)
            sheet.save(work / f"join{number}.png")
    if args.sheets and joins:
        print(f"join pictures: {work}/join*.png")
    fps = int(state["fps"])
    if state.get("seconds"):  # whole segments: cut to the length asked for
        video = video[: round(float(state["seconds"]) * fps) + 1]
    folder = work / "frames"
    write_frames(folder, video)
    out = args.out or work / f"{args.name}.mp4"
    filters = []
    if args.interpolate and args.interpolate > fps:
        filters.append(f"minterpolate=fps={args.interpolate}:mi_mode=mci:mc_mode=aobmc")
    command = [
        args.ffmpeg,
        "-y",
        "-loglevel",
        "error",
        "-framerate",
        str(fps),
        "-i",
        str(folder / "%04d.png"),
        *(["-vf", ",".join(filters)] if filters else []),
        "-c:v",
        "libx264",
        "-crf",
        str(args.crf),
        "-pix_fmt",
        "yuv420p",
        str(out),
    ]
    subprocess.run(command, check=True)
    print(f"{out}: {len(video)} frames, {(len(video) - 1) / fps:.1f} s")
    return 0


COMMANDS = ("plan", "check", "run", "assemble")


def global_options(argv: list[str]) -> int:
    """Where the options common to every command (`--work`, `--prompts`) end."""
    index = 0
    while index < len(argv) and argv[index] in ("--work", "--prompts"):
        index += 2
    return index


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--work", type=Path, help="default: videos/ next to this script"
    )
    parser.add_argument("--prompts", type=Path, default=PROMPT_FILE)
    commands = parser.add_subparsers(dest="command", required=True)

    def story(sub: argparse.ArgumentParser) -> None:
        sub.add_argument("--image", type=Path, help="the start picture (any photo)")
        sub.add_argument(
            "--resolution",
            choices=sorted(RESOLUTIONS),
            default="480",
            help="480 (default, about 832x480 in the photo's ratio) or 720",
        )
        sub.add_argument("--prompt", help="the text of the video ([BEAT]: the beat)")
        sub.add_argument(
            "--beat", action="append", help="what happens in a 5 s segment (repeat)"
        )
        sub.add_argument("--scene", help=f"a scene of svi_long.json ({DEFAULT_SCENE})")
        sub.add_argument(
            "--seconds", type=float, help="length instead of one segment a beat"
        )

    def encoding(sub: argparse.ArgumentParser) -> None:
        sub.add_argument("--out", type=Path, help="default: <work>/<name>/<name>.mp4")
        sub.add_argument("--interpolate", type=int, help="frames a second (ffmpeg)")
        sub.add_argument("--crf", type=int, default=18)
        sub.add_argument("--ffmpeg", default="ffmpeg")
        sub.add_argument(
            "--sheets",
            action="store_true",
            help="save a picture of every join (join<N>.png)",
        )
        sub.add_argument(
            "--blend",
            type=int,
            default=3,
            help="frames cross-faded at every join (0: none)",
        )
        sub.add_argument(
            "--overlap",
            type=int,
            help="frames left out at the start of every next segment "
            "(default: found at each join)",
        )

    sub = commands.add_parser("plan", help="print the segments and their prompts")
    story(sub)
    sub = commands.add_parser("check", help="are the nodes and the models there?")
    sub.add_argument("--comfy", default=DEFAULT_COMFY)
    sub = commands.add_parser("run", help="make (or go on making) a video")
    sub.add_argument("name", nargs="?", help="default: the name of the picture")
    story(sub)
    sub.add_argument("--comfy", default=DEFAULT_COMFY)
    sub.add_argument("--seed", type=int, help="seed of the first segment (+1 each)")
    sub.add_argument("--redo", type=int, help="make segment N (from 0) and the next")
    sub.add_argument("--redo-all", action="store_true", help="start again")
    sub.add_argument("--timeout", type=float, default=TIMEOUT, help="per segment (s)")
    sub.add_argument("--poll", type=float, default=5.0)
    encoding(sub)
    sub = commands.add_parser("assemble", help="encode the video again")
    sub.add_argument("name")
    encoding(sub)

    argv = list(sys.argv[1:] if argv is None else argv)
    if not any(a in COMMANDS for a in argv) and not {"-h", "--help"} & set(argv):
        argv.insert(global_options(argv), "run")  # `svi-long --image ...` is `run`
    args = parser.parse_args(argv)
    args.work = args.work or HERE / "videos"
    args.comfy = getattr(args, "comfy", "").rstrip("/")
    try:
        if args.command == "plan":
            return plan(args)
        if args.command == "check":
            return check(args)
        if args.command == "run":
            return run(args)
        return assemble(args)
    except ComfyError as err:
        print(f"ComfyUI: {err}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
