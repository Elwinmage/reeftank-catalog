#!/usr/bin/env python3
"""A 5 s video clip from a picture and a prompt, by Wan 2.2 I2V A14B (ComfyUI).

The plain image-to-video of Wan 2.2 (no SVI, no chaining): the picture is the
first frame, the prompt says what happens. It runs on any machine that
reaches ComfyUI (`--comfy http://server:8188`, or the COMFY_URL variable),
with the models `install_svi.sh` put on the server.

    python wan_clip.py check
    python wan_clip.py --image photo.jpg --prompt "The man walks along the road."
    python wan_clip.py --image photo.jpg --prompt "..." --quality quality --resolution 720

Any photo is used whole (no crop): it is only scaled to about 832x480 pixels
in its own ratio (`--resolution 720` for about 1280x720). Every run is a new
draw (`--seed` to make one again): the clips go to `videos/<name>/`, named
after the picture and the seed, with the start picture and `clip.json`.
"""

from __future__ import annotations

import argparse
import io
import json
import random
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import svi_long as base  # the ComfyUI client and the pictures

HERE = base.HERE
SETTINGS = HERE / "wan_clip.json"
NODES = ("WanImageToVideo", "KSamplerAdvanced", "SaveImage")


def load_settings(path: Path = SETTINGS) -> dict[str, Any]:
    settings = json.loads(path.read_text(encoding="utf-8"))
    for name, preset in settings["presets"].items():
        if not 0 < int(preset["switch"]) < int(preset["steps"]):
            raise SystemExit(
                f"{path}: {name}: the switch step must be inside the steps"
            )
    return settings


def frame_count(seconds: float, fps: int) -> int:
    """Frames of a clip of about `seconds`: 4n + 1, as Wan needs."""
    wanted = max(5, round(seconds * fps) + 1)
    return (wanted - 1 + 2) // 4 * 4 + 1


def build_workflow(
    settings: dict[str, Any],
    preset: str,
    *,
    start: str,
    size: tuple[int, int],
    frames: int,
    prompt: str,
    negative: str,
    seed: int,
    prefix: str,
) -> dict[str, Any]:
    """The API workflow of a clip: the high noise model makes the first steps,
    the low noise one the rest (the Wan 2.2 template of ComfyUI)."""
    models, sampling = settings["models"], settings["presets"][preset]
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
            "inputs": {"text": negative, "clip": ["clip", 0]},
        },
        "start": {"class_type": "LoadImage", "inputs": {"image": start}},
        "i2v": {
            "class_type": "WanImageToVideo",
            "inputs": {
                "positive": ["positive", 0],
                "negative": ["negative", 0],
                "vae": ["vae", 0],
                "width": size[0],
                "height": size[1],
                "length": frames,
                "batch_size": 1,
                "start_image": ["start", 0],
            },
        },
    }
    high = base._model_chain(
        nodes, "high", loader, models["high"], sampling.get("loras_high") or [], shift
    )
    low = base._model_chain(
        nodes, "low", loader, models["low"], sampling.get("loras_low") or [], shift
    )
    steps, switch = int(sampling["steps"]), int(sampling["switch"])
    common = {
        "noise_seed": seed,
        "steps": steps,
        "cfg": float(sampling.get("cfg", 1.0)),
        "sampler_name": str(sampling.get("sampler", "euler")),
        "scheduler": str(sampling.get("scheduler", "simple")),
        "positive": ["i2v", 0],
        "negative": ["i2v", 1],
    }
    nodes["sample_high"] = {
        "class_type": "KSamplerAdvanced",
        "inputs": {
            **common,
            "model": high,
            "add_noise": "enable",
            "latent_image": ["i2v", 2],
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
    nodes["decode"] = {
        "class_type": "VAEDecode",
        "inputs": {"samples": ["sample_low", 0], "vae": ["vae", 0]},
    }
    nodes["save"] = {
        "class_type": "SaveImage",
        "inputs": {"images": ["decode", 0], "filename_prefix": prefix},
    }
    return nodes


def model_checks(settings: dict[str, Any]) -> list[tuple[str, str, str]]:
    models = settings["models"]
    loader = str(models.get("unet_loader", "UnetLoaderGGUF"))
    checks = [
        (loader, "unet_name", str(models["high"])),
        (loader, "unet_name", str(models["low"])),
        ("CLIPLoader", "clip_name", str(models["clip"])),
        ("VAELoader", "vae_name", str(models["vae"])),
    ]
    for preset in settings["presets"].values():
        for lora, strength in [
            *preset.get("loras_high", []),
            *preset.get("loras_low", []),
        ]:
            item = ("LoraLoaderModelOnly", "lora_name", str(lora))
            if lora and float(strength) and item not in checks:
                checks.append(item)
    return checks


def encode(
    folder: Path, fps: int, out: Path, interpolate: int | None, ffmpeg: str
) -> None:
    filters = []
    if interpolate and interpolate > fps:
        filters = ["-vf", f"minterpolate=fps={interpolate}:mi_mode=mci:mc_mode=aobmc"]
    command = [
        ffmpeg, "-y", "-loglevel", "error", "-framerate", str(fps),
        "-i", str(folder / "%04d.png"), *filters,
        "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", str(out),
    ]  # fmt: skip
    subprocess.run(command, check=True)


def check(args: argparse.Namespace) -> int:
    settings = load_settings(args.settings)
    missing = 0
    for node in NODES:
        if node not in base._json(base._call(f"{args.comfy}/object_info/{node}")):
            print(f"missing node: {node}")
            missing += 1
    for node, name, value in model_checks(settings):
        info = base._json(base._call(f"{args.comfy}/object_info/{node}"))
        options = base.choices_of(info, node, name)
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


def make(args: argparse.Namespace) -> int:
    settings = load_settings(args.settings)
    if args.quality not in settings["presets"]:
        raise SystemExit(f"no preset {args.quality} in {args.settings}")
    name = args.name or base.safe_name(args.image.stem)
    work = args.work / name
    work.mkdir(parents=True, exist_ok=True)
    start = base.start_picture(args.image, base.RESOLUTIONS[args.resolution])
    start.save(work / "start.png")
    fps = int(settings["fps"])
    frames = frame_count(args.seconds, fps)
    seed = random.randrange(1 << 31) if args.seed is None else args.seed
    negative = args.negative or str(settings.get("negative", ""))

    uploaded = base.upload(args.comfy, work / "start.png", f"{name}_clip_start.png")
    workflow = build_workflow(
        settings,
        args.quality,
        start=uploaded,
        size=start.size,
        frames=frames,
        prompt=args.prompt,
        negative=negative,
        seed=seed,
        prefix=f"wan_clip/{name}_{seed}",
    )
    print(
        f"{name}: {start.size[0]}x{start.size[1]}, {frames} frames "
        f"({(frames - 1) / fps:.1f} s), {args.quality}, seed {seed}...",
        flush=True,
    )
    outputs = base.wait(
        args.comfy, base.queue(args.comfy, workflow), args.timeout, args.poll
    )
    made = [
        np.asarray(Image.open(io.BytesIO(base.fetch(args.comfy, item))).convert("RGB"))
        for item in base.files_of(outputs, "images")
    ]
    if base.frames_are_black(made):
        print(
            "the clip is black (NaN in the sampling): start ComfyUI with "
            "--bf16-unet --force-upcast-attention (or --force-fp32), then run again"
        )
        return 3
    folder = work / f"frames-{seed}"
    base.write_frames(folder, made)
    out = args.out or work / f"{name}-{seed}.mp4"
    encode(folder, fps, out, args.interpolate, args.ffmpeg)
    record = {
        "image": str(args.image),
        "prompt": args.prompt,
        "negative": negative,
        "seed": seed,
        "quality": args.quality,
        "size": list(start.size),
        "frames": len(made),
        "video": out.name,
        "date": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    history = base._read_json(work / "clip.json").get("clips", [])
    base._write_json(work / "clip.json", {"clips": [*history, record]})
    print(f"{out}: {len(made)} frames, {(len(made) - 1) / fps:.1f} s")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--work", type=Path, help="default: videos/ next to this script"
    )
    parser.add_argument("--settings", type=Path, default=SETTINGS)
    commands = parser.add_subparsers(dest="command", required=True)
    sub = commands.add_parser("check", help="are the nodes and the models there?")
    sub.add_argument("--comfy", default=base.DEFAULT_COMFY)
    sub = commands.add_parser("make", help="make a clip (the default command)")
    sub.add_argument("--comfy", default=base.DEFAULT_COMFY)
    sub.add_argument("name", nargs="?", help="default: the name of the picture")
    sub.add_argument("--image", type=Path, required=True, help="the first frame")
    sub.add_argument("--prompt", required=True, help="what happens in the clip")
    sub.add_argument("--negative", help="what to avoid (default: wan_clip.json)")
    sub.add_argument(
        "--quality",
        default="fast",
        help="fast (4 steps, about 4 min) or quality (20 steps, about 5x longer)",
    )
    sub.add_argument("--resolution", choices=sorted(base.RESOLUTIONS), default="480")
    sub.add_argument(
        "--seconds", type=float, default=5.0, help="5 s is what Wan is made for"
    )
    sub.add_argument("--seed", type=int, help="make a clip again (see clip.json)")
    sub.add_argument(
        "--out", type=Path, help="default: videos/<name>/<name>-<seed>.mp4"
    )
    sub.add_argument("--interpolate", type=int, help="frames a second (ffmpeg)")
    sub.add_argument("--ffmpeg", default="ffmpeg")
    sub.add_argument("--timeout", type=float, default=base.TIMEOUT)
    sub.add_argument("--poll", type=float, default=5.0)

    argv = list(sys.argv[1:] if argv is None else argv)
    if not any(a in ("check", "make") for a in argv) and not {"-h", "--help"} & set(
        argv
    ):
        index = 0
        while index < len(argv) and argv[index] in ("--work", "--settings"):
            index += 2
        argv.insert(index, "make")  # `wan-clip --image ...` is `make`
    args = parser.parse_args(argv)
    args.work = args.work or HERE / "videos"
    args.comfy = args.comfy.rstrip("/")
    try:
        return check(args) if args.command == "check" else make(args)
    except base.ComfyError as err:
        print(f"ComfyUI: {err}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
