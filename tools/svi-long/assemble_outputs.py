#!/usr/bin/env python3
"""Make an mp4 from the frames ComfyUI saved for a long video (on the server).

svi_long.py saves the frames of segment N of video NAME in the ComfyUI output
folder as `reeftank_long/NAME_sNN_00001_.png`, `_00002_`... This puts them
back together when the client's copy is lost:

    python assemble_outputs.py manta                 # ~/ComfyUI/output/reeftank_long
    python assemble_outputs.py manta --dir /path/to/output/reeftank_long --fps 16

- a segment made several times (`--redo`) keeps its last `--frames` frames
  (the highest counters);
- the first frames of every next segment (the start picture, then the end of
  the segment before played again) are left out (`--skip`, 5 by default);
- a black segment (NaN in the sampling) and all the next ones are left out.
Needs numpy, Pillow and ffmpeg (the ComfyUI venv has numpy and Pillow).
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image


def segments_of(folder: Path, name: str) -> dict[int, list[Path]]:
    """Frames of every segment of `name`, in the order ComfyUI saved them."""
    pattern = re.compile(rf"^{re.escape(name)}_s(\d+)_(\d+)_\.png$")
    found: dict[int, list[tuple[int, Path]]] = {}
    for path in folder.iterdir():
        match = pattern.match(path.name)
        if match:
            found.setdefault(int(match[1]), []).append((int(match[2]), path))
    return {seg: [p for _, p in sorted(items)] for seg, items in sorted(found.items())}


def is_black(paths: list[Path]) -> bool:
    picks = paths[:: max(1, len(paths) // 8)]
    return max(float(np.asarray(Image.open(p)).mean()) for p in picks) < 2.0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("name", help="name of the video (manta, poisson1...)")
    parser.add_argument(
        "--dir",
        type=Path,
        default=Path.home() / "ComfyUI" / "output" / "reeftank_long",
        help="folder of the frames (default: ~/ComfyUI/output/reeftank_long)",
    )
    parser.add_argument("--frames", type=int, default=81, help="frames a segment")
    parser.add_argument(
        "--skip", type=int, default=5, help="frames left out of next segments"
    )
    parser.add_argument("--fps", type=int, default=16)
    parser.add_argument("--seconds", type=float, help="cut to this length")
    parser.add_argument("--interpolate", type=int, help="frames a second (ffmpeg)")
    parser.add_argument("--out", type=Path, help="default: NAME.mp4 here")
    args = parser.parse_args(argv)

    segments = segments_of(args.dir, args.name)
    if not segments:
        print(f"no {args.name}_sNN_*.png in {args.dir}")
        return 1
    frames: list[Path] = []
    for number, (seg, paths) in enumerate(segments.items()):
        if seg != number:
            print(f"segment {number} missing: stopped at {number} segments")
            break
        paths = paths[-args.frames :]
        if is_black(paths):
            print(f"segment {seg} is black: stopped at {seg} segments")
            break
        frames += paths if seg == 0 else paths[args.skip :]
        print(f"segment {seg}: {len(paths)} frames")
    if not frames:
        print("nothing to put together")
        return 1
    if args.seconds:
        frames = frames[: round(args.seconds * args.fps) + 1]

    out = args.out or Path(f"{args.name}.mp4")
    with tempfile.TemporaryDirectory() as tmp:
        for index, path in enumerate(frames):  # links: no copy of the frames
            (Path(tmp) / f"{index:05d}.png").symlink_to(path.resolve())
        filters = []
        if args.interpolate and args.interpolate > args.fps:
            filters = [
                "-vf",
                f"minterpolate=fps={args.interpolate}:mi_mode=mci:mc_mode=aobmc",
            ]
        command = [
            "ffmpeg", "-y", "-loglevel", "error", "-framerate", str(args.fps),
            "-i", f"{tmp}/%05d.png", *filters,
            "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", str(out),
        ]  # fmt: skip
        subprocess.run(command, check=True)
    print(f"{out}: {len(frames)} frames, {(len(frames) - 1) / args.fps:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
