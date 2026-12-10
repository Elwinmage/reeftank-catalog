#!/usr/bin/env python3
"""Build a coral catalog entry from natural colour clips on a key colour.

build_atlas.py expects coral clips painted in pure R/G/B zones. This script
starts from photo-like clips (natural colours, flat magenta background):

1. cut out with build_atlas.chroma_key (key found on the borders), or by chroma
   (reeftank_catalog_still.key_out) when the background is washed out;
2. colour drift corrected: per channel gain bringing the skeleton base
   (bottom rows, always skeleton) back to its colour on the first day frame;
3. zones, soft weights: 1 = tentacles, 2 = tentacle tips (bright green),
   3 = skeleton. The skeleton has the colour of some tentacles, so it is
   found by its shape and its stillness: the cool solid part connected to
   the bottom on the last close frame (polyps closed), kept in every frame
   only where the picture does not move (tentacles sway, the skeleton never);
4. shade = brightness, weights and shade resized separately (premultiplied by
   alpha), so that zone borders are not darkened;
5. frames laid out with build_atlas.build_atlas, saved as the repo does
   (<id>.shade.webp, <id>.mask.png, thumb.webp, species.json).

    coral_natural.py euphyllia_glabrescens \
        --day ~/clips/euphyllia_glabrescens/day.mp4 \
        --close ~/clips/euphyllia_glabrescens/close.mp4 \
        --meta ~/clips/euphyllia_glabrescens/meta.json --out corals

The meta file gives names, scientific, size_cm and the palette (fluo flags);
a palette colour without "default" gets the one measured on the clips.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "client"))
from build_atlas import (
    Clip,
    build_atlas,
    chroma_key,
    detect_key,
    parse_key,
    read_frames,
    save_webp,
    thumbnail,
)
from reeftank_catalog_still import key_out

#: Rows at the bottom of the clip holding only skeleton (colour reference)
BASE_ROWS = 70
#: Below this share of the coral, a zone is taken as absent from the species
MIN_ZONE_SHARE = 0.0005
#: A zone colour darker than this (brightest channel) is noise, not a colour
MIN_ZONE_VALUE = 40
#: Frame width of the 1x atlas, pixels
FRAME_WIDTH = 256


def smoothstep(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """0 below lo, 1 above hi, smooth between."""
    t = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def blur(a: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian blur of a 2D map (scipy when available)."""
    try:
        from scipy import ndimage
    except ImportError:  # pragma: no cover - optional
        return a
    return ndimage.gaussian_filter(a, sigma)


def foot_row(alpha: np.ndarray) -> int:
    """Number of rows down to the foot of the coral (alpha 0..1).

    A generated coral often stands above the bottom of the picture, on key
    colour: the foot is the last row holding a real run of coral, so that
    stray pixels below it are ignored.
    """
    rows = np.nonzero((alpha > 0.5).sum(axis=1) >= max(8, alpha.shape[1] // 20))[0]
    return int(rows[-1]) + 1 if rows.size else alpha.shape[0]


def base_colour(rgba: np.ndarray) -> np.ndarray:
    """Mean colour of the opaque skeleton base (bottom rows)."""
    part = rgba[-BASE_ROWS:]
    # A washed-out background is cut out by chroma, which leaves the coral a
    # little translucent: the most opaque pixels of the base, however opaque
    best = float(part[..., 3].max())
    solid = part[..., 3] >= max(128.0, min(250.0, best - 5.0))
    if best < 128.0 or not solid.any():
        raise SystemExit("no opaque coral at the bottom of the clip (foot not found)")
    return part[..., :3][solid].mean(axis=0)


def warmth(rgb: np.ndarray) -> np.ndarray:
    """Red over blue, relative to brightness, smoothed (dark pixels are noisy)."""
    value = rgb.max(axis=-1)
    return blur((rgb[..., 0] - rgb[..., 2]) / np.maximum(value, 20.0), 1.5)


def skeleton_shape(rgb: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Skeleton on a frame where the polyps are closed: the cool solid part
    connected to the bottom of the clip, as a soft map."""
    from scipy import ndimage

    cool = (warmth(rgb) < 0.1) & (alpha > 0.5)
    # The skeleton goes on below the clip: rows repeated downwards, so that
    # the morphology (empty outside the picture) does not eat its foot
    pad = 12
    cool = np.pad(cool, ((0, pad), (0, 0)), mode="edge")
    cool = ndimage.binary_opening(cool, iterations=4)
    labels, _ = ndimage.label(cool)
    bottom = set(np.unique(labels[-3:])) - {0}
    solid = np.isin(labels, list(bottom))
    solid = ndimage.binary_closing(solid, iterations=6)
    solid = ndimage.binary_fill_holes(solid)
    return blur(solid.astype(np.float32), 2.0)[:-pad]


def analyse(
    rgb: np.ndarray,
    alpha: np.ndarray,
    skeleton: np.ndarray,
    references: list[np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Brightness (0..1) and zone weights (H, W, 3) of a corrected frame.

    skeleton: where the skeleton can be (it never moves);
    references: pictures of the still parts; a pixel close to one of them
    does not move, so it is skeleton when in the skeleton shape.
    """
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    value = rgb.max(axis=-1)
    # Tips: bright, green over red and blue
    green = g - np.maximum(r, b)
    tips = blur(smoothstep(green, 8, 28) * smoothstep(value, 110, 160), 0.8)
    # Skeleton: in its shape, not warm, and still (moving parts are tentacles)
    diff = np.min([np.abs(rgb - ref).max(axis=-1) for ref in references], axis=0)
    still = blur(1 - smoothstep(diff, 12, 40), 1.5)
    bone = skeleton * still * (1 - smoothstep(warmth(rgb), 0.12, 0.25))
    w3 = (1 - tips) * bone
    w1 = (1 - tips) * (1 - bone)
    return value / 255.0, np.dstack([w1, tips, w3])


def resize_premul(
    planes: np.ndarray, alpha: np.ndarray, box: tuple[int, int, int, int], size
) -> tuple[np.ndarray, np.ndarray]:
    """Crop to box, resize planes premultiplied by alpha, then unpremultiply."""
    x0, y0, x1, y1 = box

    def rs(a: np.ndarray) -> np.ndarray:
        img = Image.fromarray(a[y0:y1, x0:x1].astype(np.float32), "F")
        return np.asarray(img.resize(size, Image.Resampling.LANCZOS))

    a = np.clip(rs(alpha), 0, 1)
    out = np.dstack([rs(planes[..., k] * alpha) for k in range(planes.shape[-1])])
    out = out / np.maximum(a, 1e-3)[..., None]
    return np.clip(out, 0, 1), a


#: A key whose strong and weak channels differ by less than this is a washed-out
#: background (a pastel green): the coral is then no farther from it, in colour
#: distance, than its own pale tones, so it is cut out by chroma instead
VIVID_KEY = 150
#: Alpha under which a pixel cut out by chroma is taken as background
ALPHA_FLOOR = 0.35


def cut_out(frame: Image.Image, key: tuple[int, int, int]) -> Image.Image:
    """A frame cut out of its flat background (RGBA).

    A vivid key is removed by colour distance (`chroma_key`). A washed-out one
    (Gemini answers with a dusty pink or a sage green) by chroma: how much
    greener (or pinker) than the rest a pixel is, whatever its brightness.
    """
    if max(key) - min(key) >= VIVID_KEY:
        return chroma_key(frame, key)
    name = "green" if key[1] > max(key[0], key[2]) else "magenta"
    cut = np.asarray(key_out(frame, name)).astype(np.float32)
    # The background of a generated clip shimmers: some frames leave a faint
    # veil of it around the colony (alpha 0.05-0.3), a halo that flickers.
    # Below the floor a pixel is background, above it the alpha is stretched
    alpha = cut[..., 3] / 255.0
    cut[..., 3] = np.clip((alpha - ALPHA_FLOOR) / (1 - ALPHA_FLOOR), 0, 1) * 255
    return Image.fromarray((cut + 0.5).astype(np.uint8), "RGBA")


#: Smallest spread of the channels of a border taken as a key colour (not grey)
MIN_KEY_CHROMA = 30

#: How far (colour distance) the borders of a frame may be from the key given
#: for it to be taken as the background of that frame
KEY_FALLBACK_DISTANCE = 90.0


def border_colour(frame: Image.Image) -> np.ndarray:
    """Median colour of the borders of a frame."""
    rgb = np.asarray(frame.convert("RGB")).astype(np.float32)
    border = np.concatenate(
        [
            rgb[:4].reshape(-1, 3),
            rgb[-4:].reshape(-1, 3),
            rgb[:, :4].reshape(-1, 3),
            rgb[:, -4:].reshape(-1, 3),
        ]
    )
    return np.median(border, axis=0)


def border_near(frame: Image.Image, key: tuple[int, int, int]) -> bool:
    """True when the borders of a frame are about the colour `key`."""
    distance = np.linalg.norm(border_colour(frame) - np.asarray(key))
    return float(distance) <= KEY_FALLBACK_DISTANCE


def clip_key(
    frame: Image.Image, fallback: tuple[int, int, int] | None
) -> tuple[int, int, int] | None:
    """The key colour of a clip, read on its first frame.

    A flat vivid border first (`detect_key`), then the key given when the
    borders are about it, then the borders themselves when they are of the
    same family (both greener, or both pinker, than the rest): a coral moving
    widely in a generated clip reaches the edges, and the background drifts
    away from the picture it started from. None when nothing fits.
    """
    key = detect_key(frame)
    if key is not None or fallback is None:
        return key
    if border_near(frame, fallback):
        return fallback
    colour = border_colour(frame)
    green = int(np.argmax(colour)) == 1
    if colour.max() - colour.min() < MIN_KEY_CHROMA or green != (
        fallback[1] > max(fallback[0], fallback[2])
    ):
        return None
    found = (int(colour[0]), int(colour[1]), int(colour[2]))
    print(f"borders {found} taken as the background (key given {fallback})")
    return found


def main(argv: list[str] | None = None) -> int:
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("id")
    parser.add_argument("--day", type=Path, required=True)
    parser.add_argument("--close", type=Path, required=True)
    parser.add_argument("--day-range", default="0-119:2", help="from-to:step")
    parser.add_argument("--close-range", default="0-203:4", help="from-to:step")
    parser.add_argument("--fps", type=int, default=12)
    parser.add_argument("--meta", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--key",
        help="#rrggbb background used when none is found on the borders of a frame",
    )
    parser.add_argument("--columns", type=int, default=None)
    args = parser.parse_args(argv)

    def rng(text: str) -> tuple[tuple[int, int], int]:
        span, _, step = text.partition(":")
        first, last = (int(v) for v in span.split("-"))
        return (first, last), int(step or 1)

    meta = json.loads(args.meta.read_text(encoding="utf-8"))
    sources = {
        "day": (args.day, *rng(args.day_range)),
        "close": (args.close, *rng(args.close_range)),
    }

    # 1: cut out every frame on its key colour
    fallback = parse_key(args.key) if args.key else None
    if isinstance(fallback, str):  # "auto"
        fallback = None
    keyed: dict[str, list[np.ndarray]] = {}
    for name, (source, span, step) in sources.items():
        frames = read_frames(source, span, step)
        key = clip_key(frames[0], fallback)
        if key is None:
            colour = tuple(int(v) for v in border_colour(frames[0]))
            raise SystemExit(f"{source}: no key colour on the borders {colour}")
        # The generated background drifts a little from frame to frame:
        # each frame is keyed on its own borders, on the first key if unclear
        keyed[name] = [
            np.asarray(cut_out(f, detect_key(f) or key)).astype(np.float32)
            for f in frames
        ]
        print(f"{name}: {len(frames)} frames, key {key}")

    # The skeleton base and the skeleton shape are read at the bottom of the
    # frames: cut them at the foot of the coral (lowest of all the frames)
    foot = max(
        foot_row(rgba[..., 3] / 255.0) for items in keyed.values() for rgba in items
    )
    print(f"foot at row {foot}")

    # 2: colour drift corrected (kept as 8 bit, full resolution)
    cut: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}
    reference = None
    last: np.ndarray | None = None
    for name, rgbas in keyed.items():
        items = []
        for rgba in rgbas:
            rgba = rgba[:foot]
            try:
                colour = base_colour(rgba)
            except SystemExit:
                # no solid base on this frame (a translucent cut-out): the
                # gain of the frame before, none before the first good one
                colour = last if last is not None else reference
            if reference is None:
                reference = colour
            last = colour
            gain = (
                np.ones(3)
                if colour is None or reference is None
                else reference / np.maximum(colour, 1.0)
            )
            rgb = np.clip(rgba[..., :3] * gain + 0.5, 0, 255).astype(np.uint8)
            items.append((rgb, rgba[..., 3] / 255.0))
        cut[name] = items
    del keyed

    # 3: zones. Skeleton shape from the last close frame (polyps closed);
    # still parts: the median day picture and the closed picture
    closed_rgb, closed_alpha = cut["close"][-1]
    skeleton = skeleton_shape(closed_rgb.astype(np.float32), closed_alpha)
    day_median = np.median(np.stack([f[0] for f in cut["day"][::3]]), axis=0).astype(
        np.float32
    )
    refs = [day_median, closed_rgb.astype(np.float32)]
    analysed: dict[str, list[tuple[np.ndarray, ...]]] = {}
    for name, items in cut.items():
        analysed[name] = []
        for rgb8, alpha in items:
            rgb = rgb8.astype(np.float32)
            value, weights = analyse(rgb, alpha, skeleton, refs)
            analysed[name].append((rgb, value, weights, alpha))
    del cut

    # Default palette: mean chromaticity of each zone, at full brightness
    top = np.percentile(
        np.concatenate([v[a > 0.9].ravel() for _, v, _, a in analysed["day"][:4]]),
        99,
    )
    palette: list[np.ndarray] = []
    area = sum(float((a > 0.9).sum()) for _, _, _, a in analysed["day"][:8])
    for zone in range(3):
        acc, total = np.zeros(3), 0.0
        for rgb, value, weights, alpha in analysed["day"][:8]:
            w = weights[..., zone] * (alpha > 0.9) * (value > 0.08)
            chroma = rgb / np.maximum(value[..., None] * 255.0, 1.0) * top * 255
            acc += (chroma * w[..., None]).reshape(-1, 3).sum(axis=0)
            total += w.sum()
        mean = acc / max(total, 1.0)
        if zone and (total < MIN_ZONE_SHARE * area or mean.max() < MIN_ZONE_VALUE):
            # a zone the coral does not show (no fluo tips, no bare skeleton):
            # the colour of the tentacles rather than black in the editor
            palette.append(palette[0])
            continue
        palette.append(np.clip(acc / max(total, 1.0), 0, 255))
    hexes = ["#" + "".join(f"{round(float(c)):02x}" for c in p) for p in palette]
    print("default palette:", hexes)
    for item, hx in zip(meta["palette"], hexes, strict=False):
        item.setdefault("default", hx)
    # Brightness relative to the brightest coral pixels
    scale = 1.0 / max(top, 1e-3)

    # 4: common box (union of every frame), foot at the bottom
    union = None
    for items in analysed.values():
        for *_, alpha in items:
            ys, xs = np.nonzero(alpha > 0.5)
            box = (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)
            union = (
                box
                if union is None
                else (
                    min(union[0], box[0]),
                    min(union[1], box[1]),
                    max(union[2], box[2]),
                    max(union[3], box[3]),
                )
            )
    x0, y0, x1, y1 = union
    width = FRAME_WIDTH
    height = int(math.ceil(width * (y1 - y0) / (x1 - x0) / 4) * 4)
    # Box enlarged upwards to the frame ratio, the foot stays on the bottom
    y0 = max(0, round(float(y1 - (x1 - x0) * height / width)))
    print(f"box {union} -> frame {width}x{height}")

    shade_clips, mask_clips = [], []
    for name, items in analysed.items():
        shades, masks = [], []
        for rgb, value, weights, alpha in items:
            planes = np.dstack([np.clip(value * scale, 0, 1), weights])
            small, a = resize_premul(planes, alpha, (x0, y0, x1, y1), (width, height))
            v = small[..., 0]
            w = np.round(small[..., 1:] * 32) / 32
            shades.append(
                Image.fromarray(
                    (np.dstack([v, v, v, a]) * 255 + 0.5).astype(np.uint8), "RGBA"
                )
            )
            masks.append(
                Image.fromarray(
                    (np.dstack([w, (a > 0.02)]) * 255 + 0.5).astype(np.uint8), "RGBA"
                )
            )
        loop = name == "day"
        shade_clips.append(Clip(name, shades, args.fps, loop=loop, pingpong=loop))
        mask_clips.append(Clip(name, masks, args.fps, loop=loop, pingpong=loop))

    # 5: atlases, descriptor, thumbnail
    shade_atlas = build_atlas(shade_clips, (width, height), args.columns)
    mask_atlas = build_atlas(mask_clips, (width, height), shade_atlas.columns)
    folder = args.out / args.id
    folder.mkdir(parents=True, exist_ok=True)
    save_webp(shade_atlas.sheet, folder / f"{args.id}.shade.webp")
    mask_atlas.sheet.save(folder / f"{args.id}.mask.png", optimize=True)

    # Thumbnail: first day frame in the default colours
    v = np.asarray(shade_clips[0].frames[0]).astype(np.float32) / 255
    w = np.asarray(mask_clips[0].frames[0]).astype(np.float32)[..., :3] / 255
    cols = np.asarray(palette + [np.array([128.0] * 3)]) / 255
    rest = np.clip(1 - w.sum(-1, keepdims=True), 0, 1)
    rgb = (w @ cols[:3] + rest * cols[3]) * v[..., :1]
    first = Image.fromarray(
        (np.dstack([rgb, v[..., 3]]).clip(0, 1) * 255 + 0.5).astype(np.uint8), "RGBA"
    )
    thumbnail(first).save(folder / "thumb.webp", format="WEBP", quality=85, method=6)

    descriptor = {
        "kind": "coral",
        "frame": [width, height],
        "columns": shade_atlas.columns,
        "clips": shade_atlas.clips,
        "atlas": {"shade": f"{args.id}.shade.webp", "mask": f"{args.id}.mask.png"},
        "thumbnail": "thumb.webp",
        **meta,
    }
    (folder / "species.json").write_text(
        json.dumps(descriptor, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"written {folder}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
