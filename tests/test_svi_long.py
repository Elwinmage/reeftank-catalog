"""tools/svi-long: long videos of Wan 2.2 + SVI 2.0 Pro (plan, workflow, segments)."""

from __future__ import annotations

import importlib
import io
import itertools
import json
import shutil
import subprocess
import sys
import urllib.parse
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent.parent / "tools" / "svi-long"))
long = importlib.import_module("svi_long")

SIZE = (64, 48)
#: Small segments: 9 frames, the first one the end of the segment before
SPEC: dict[str, Any] = {
    "version": 2,
    "model": "wan-test",
    "fps": 8,
    "size": list(SIZE),
    "frames": 9,
    "overlap": 4,
    "motion_latents": 1,
    "color_match": False,
    "models": {
        "unet_loader": "UnetLoaderGGUF",
        "high": "high.gguf",
        "low": "low.gguf",
        "clip": "umt5.safetensors",
        "vae": "vae.safetensors",
        "loras_high": [["fast_high.safetensors", 0.5], ["svi_high.safetensors", 1.0]],
        "loras_low": [["fast_low.safetensors", 1.0], ["svi_low.safetensors", 0]],
    },
    "sampling": {"steps": 4, "switch": 2, "cfg": 1.0, "shift": 5.0},
    "negative": "blurry",
    "scenes": {
        "test": {
            "prompt": "A fish. [BEAT] Fixed camera.",
            "beats": ["Swims.", "Turns."],
        }
    },
}


def png(frame: np.ndarray) -> bytes:
    out = io.BytesIO()
    Image.fromarray(frame).save(out, "PNG")
    return out.getvalue()


def scene(step: int) -> np.ndarray:
    """A frame of the fake video: a bright square moving right on blue."""
    frame = np.zeros((SIZE[1], SIZE[0], 3), np.uint8)
    frame[...] = (20, 60, 120)
    x = (step * 2) % (SIZE[0] - 10)
    frame[20:30, x : x + 10] = (250, 200, 0)
    return frame


class FakeComfy:
    """ComfyUI: keeps the uploads, makes a segment that goes on from the
    latent it is given (the fake latent holds the step it ended on)."""

    def __init__(self, cast: tuple[float, float, float] = (1.0, 1.0, 1.0)) -> None:
        self.files: dict[str, bytes] = {}
        self.queued: list[dict[str, Any]] = []
        self.made: dict[str, bytes] = {}
        self.cast = np.asarray(cast, np.float32)
        self.info: dict[str, Any] = {}

    def __call__(
        self, url: str, data: bytes | None = None, headers: dict | None = None
    ) -> bytes:
        parsed = urllib.parse.urlparse(url)
        if parsed.path == "/upload/image":
            assert data is not None
            name = data.split(b'filename="')[1].split(b'"')[0].decode()
            body = data.split(b"\r\n\r\n", 1)[1]
            self.files[name] = body.rsplit(b"\r\n--", 2)[0]
            return json.dumps({"name": name, "subfolder": ""}).encode()
        if parsed.path == "/prompt":
            assert data is not None
            self.queued.append(json.loads(data)["prompt"])
            return json.dumps({"prompt_id": str(len(self.queued))}).encode()
        if parsed.path.startswith("/history/"):
            prompt_id = parsed.path.rsplit("/", 1)[1]
            entry = self.history(self.queued[int(prompt_id) - 1])
            return json.dumps({prompt_id: entry}).encode()
        if parsed.path == "/view":
            name = urllib.parse.parse_qs(parsed.query)["filename"][0]
            return self.made[name]
        if parsed.path.startswith("/object_info/"):
            node = parsed.path.rsplit("/", 1)[1]
            known = {node: self.info[node]} if node in self.info else {}
            return json.dumps(known).encode()
        raise AssertionError(url)

    def history(self, workflow: dict[str, Any]) -> dict[str, Any]:
        # As SVI: frame 0 is the anchor (the start picture); a next segment
        # then plays again the last 4 frames of the one before and goes on.
        length = workflow["svi"]["inputs"]["length"]
        steps = list(range(length))
        if "previous" in workflow:
            latent = self.files[workflow["previous"]["inputs"]["latent"]]
            last = json.loads(latent)["step"]
            steps = [0] + [last - 3 + i for i in range(4)]
            steps += [last + 1 + i for i in range(length - len(steps))]
        prefix = workflow["save"]["inputs"]["filename_prefix"].replace("/", "_")
        images = []
        for index, step in enumerate(steps):
            frame = scene(step)
            frame = np.clip(frame * self.cast, 0, 255).astype(np.uint8)
            name = f"{prefix}_{index:05d}_.png"
            self.made[name] = png(frame)
            images.append({"filename": name, "subfolder": "", "type": "output"})
        latent = f"{prefix}_00001_.latent"
        self.made[latent] = json.dumps({"step": steps[-1]}).encode()  # its last step
        return {
            "status": {"status_str": "success", "completed": True},
            "outputs": {
                "save": {"images": images},
                "save_latent": {
                    "latents": [
                        {"filename": latent, "subfolder": "latents", "type": "output"}
                    ]
                },
            },
        }


@pytest.fixture
def setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    spec = tmp_path / "long.json"
    spec.write_text(json.dumps(SPEC), encoding="utf-8")
    image = tmp_path / "start.png"
    Image.fromarray(scene(0)).resize((128, 96), Image.Resampling.NEAREST).save(image)
    fake = FakeComfy()
    monkeypatch.setattr(long, "_call", fake)
    # the test videos are tiny: a 4:3 picture becomes 64 x 48
    monkeypatch.setitem(long.RESOLUTIONS, "480", SIZE[0] * SIZE[1])
    return {"spec": spec, "image": image, "work": tmp_path / "work", "comfy": fake}


def run(setup: dict[str, Any], *argv: str) -> int:
    return long.main(
        ["--work", str(setup["work"]), "--prompts", str(setup["spec"]), *argv]
    )


# ---------------------------------------------------------------------------
# Plan and prompts
# ---------------------------------------------------------------------------


def test_segments_cover_the_length_asked_for() -> None:
    assert long.segment_count(3, 16, 81, 4) == 1
    assert long.segment_count(20, 16, 81, 4) == 5
    assert long.total_frames(5, 81, 4) == 389
    for seconds in (15, 20, 25, 30):
        count = long.segment_count(seconds, 16, 81, 4)
        assert long.total_frames(count, 81, 4) >= seconds * 16 + 1
        assert long.total_frames(count - 1, 81, 4) < seconds * 16 + 1


def test_prompts_of_the_segments() -> None:
    assert long.segment_prompts(SPEC, 3, "test") == [
        "A fish. Swims. Fixed camera.",
        "A fish. Turns. Fixed camera.",
        "A fish. Turns. Fixed camera.",
    ]
    assert long.segment_prompts(SPEC, 2, prompt="Own [BEAT] end", beats=["a"]) == [
        "Own a end",
        "Own a end",
    ]
    assert long.segment_prompts(SPEC, 1, prompt="No beat") == ["No beat"]
    with pytest.raises(SystemExit):
        long.segment_prompts(SPEC, 1, "nope")


def test_the_shipped_settings() -> None:
    spec = long.load_spec()
    assert (spec["frames"] - 1) % 4 == 0
    assert long.RESOLUTIONS["480"] == 832 * 480  # SVI is trained on 832 x 480
    prompts = long.segment_prompts(spec, 7)
    assert all("[" not in p for p in prompts)
    assert len(set(prompts)) == 7  # one beat per segment, up to 30 s
    # every model the workflow loads is downloaded by install_svi.sh
    script = (long.HERE / "install_svi.sh").read_text(encoding="utf-8")
    for _, _, name in long.model_checks(spec):
        assert name.replace("Q4_K_M", "$QUANT") in script


def test_bad_settings_are_refused(tmp_path: Path) -> None:
    for change in (
        {"frames": 80},
        {"overlap": 81},
        {"sampling": {"steps": 4, "switch": 4}},
    ):
        path = tmp_path / "s.json"
        path.write_text(json.dumps({**SPEC, "frames": 81, **change}))
        with pytest.raises(SystemExit):
            long.load_spec(path)


# ---------------------------------------------------------------------------
# Workflow
# ---------------------------------------------------------------------------


def links_are_closed(workflow: dict[str, Any]) -> None:
    for node in workflow.values():
        for value in node["inputs"].values():
            if (
                isinstance(value, list)
                and len(value) == 2
                and isinstance(value[0], str)
            ):
                assert value[0] in workflow


def test_workflow_of_the_first_segment() -> None:
    w = long.build_workflow(
        SPEC, start="s.png", previous=None, prompt="p", seed=7, prefix="x/y"
    )
    links_are_closed(w)
    assert "previous" not in w and "prev_samples" not in w["svi"]["inputs"]
    svi = w["svi"]["inputs"]
    assert svi["anchor_samples"] == ["anchor", 0]
    assert svi["length"] == 9 and svi["motion_latent_count"] == 1
    assert w["anchor"]["inputs"]["pixels"] == ["start", 0]
    high, low = w["sample_high"]["inputs"], w["sample_low"]["inputs"]
    assert high["model"] == ["high_model", 0] and low["model"] == ["low_model", 0]
    assert (high["start_at_step"], high["end_at_step"]) == (0, 2)
    assert (
        high["add_noise"] == "enable" and high["return_with_leftover_noise"] == "enable"
    )
    assert low["start_at_step"] == 2 and low["add_noise"] == "disable"
    assert low["latent_image"] == ["sample_high", 0]
    assert high["noise_seed"] == low["noise_seed"] == 7
    # LoRAs chained on each model, a strength of 0 left out
    assert w["high_lora0"]["inputs"]["strength_model"] == 0.5
    assert w["high_lora1"]["inputs"]["model"] == ["high_lora0", 0]
    assert w["high_model"]["inputs"]["model"] == ["high_lora1", 0]
    assert "low_lora1" not in w
    assert w["low_model"]["inputs"]["model"] == ["low_lora0", 0]
    assert w["save_latent"]["inputs"]["filename_prefix"] == "latents/x/y"
    assert w["save_latent"]["inputs"]["samples"] == ["sample_low", 0]


def test_workflow_of_a_next_segment() -> None:
    spec = {**SPEC, "models": {**SPEC["models"], "unet_loader": "UNETLoader"}}
    w = long.build_workflow(
        spec, start="s.png", previous="p.latent", prompt="p", seed=1, prefix="x"
    )
    links_are_closed(w)
    assert w["previous"] == {
        "class_type": "LoadLatent",
        "inputs": {"latent": "p.latent"},
    }
    assert w["svi"]["inputs"]["prev_samples"] == ["previous", 0]
    assert w["high_unet"]["inputs"]["weight_dtype"] == "default"


# ---------------------------------------------------------------------------
# Frames
# ---------------------------------------------------------------------------


def test_colours_are_set_back() -> None:
    frames = [scene(i) for i in range(4)]
    cast = [
        np.clip(f * np.asarray([1.15, 1.0, 0.9]), 0, 255).astype(np.uint8)
        for f in frames
    ]
    back = long.match_colours(cast, cast[:2], frames[:2])
    error = np.abs(np.stack(back).astype(int) - np.stack(frames)).mean()
    assert error < np.abs(np.stack(cast).astype(int) - np.stack(frames)).mean() / 3


def test_segments_are_joined_where_they_meet() -> None:
    # a next segment: the anchor, the end of the one before again, then new
    a = [scene(i) for i in range(9)]
    b = [scene(0), scene(5), scene(6), scene(7), scene(8), scene(9), scene(10)]
    out, joins = long.joined([a, b], 4)
    assert joins == [(4, 0.0)]
    assert len(out) == 11
    assert all(np.array_equal(f, scene(i)) for i, f in enumerate(out))
    # a fixed number of frames left out instead
    out, joins = long.joined([a, b], 2, align=False, blend=0)
    assert len(out) == 9 + 5 and joins[0][0] == 1


def test_the_join_follows_the_fish_not_the_water() -> None:
    """Noisy water hides the fish to a plain comparison: not to the join."""
    rng = np.random.default_rng(1)

    def noisy(step: int) -> np.ndarray:
        noise = rng.integers(-25, 26, (SIZE[1], SIZE[0], 3))
        return np.clip(scene(step).astype(int) + noise, 0, 255).astype(np.uint8)

    a = [noisy(i) for i in range(9)]
    b = [noisy(0)] + [noisy(i) for i in range(6, 15)]  # replay: 6 7 8, then new
    out, joins = long.joined([a, b], 4, blend=0)
    assert joins[0][0] == 3  # frame 3 of b is step 8, the end of a
    xs = [int(np.nonzero(f[25, :, 0] > 225)[0].mean()) for f in out]
    assert all(b2 > a2 for a2, b2 in itertools.pairwise(xs))


def test_the_join_is_cross_faded() -> None:
    a = [np.full((4, 4, 3), 10 * i, np.uint8) for i in range(9)]
    b = [np.zeros((4, 4, 3), np.uint8)] + [
        np.full((4, 4, 3), 10 * i + 4, np.uint8) for i in range(5, 12)
    ]
    out, joins = long.joined([a, b], 4, align=False, blend=3)
    assert joins[0][0] == 3 and len(out) == 9 + 4
    # the last 3 frames of a lean more and more towards their twins in b
    values = [int(f[0, 0, 0]) for f in out]
    assert values[:6] == [0, 10, 20, 30, 40, 50]
    assert values[6:9] == [59, 67, 76]
    assert values[9:] == [84, 94, 104, 114]


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="no ffmpeg")
def test_a_long_video_from_a_picture(setup: dict[str, Any]) -> None:
    fake = setup["comfy"]
    argv = ["run", "demo", "--scene", "test", "--seconds", "2"]
    assert run(setup, *argv, "--image", str(setup["image"]), "--seed", "10") == 0
    work = setup["work"] / "demo"
    # 2 s at 8 fps = 17 frames: 9 + 5 + 5 (4 frames played again), three segments
    assert len(fake.queued) == 3
    seeds = [w["sample_high"]["inputs"]["noise_seed"] for w in fake.queued]
    assert seeds == [10, 11, 12]
    assert [w["positive"]["inputs"]["text"] for w in fake.queued] == [
        "A fish. Swims. Fixed camera.",
        "A fish. Turns. Fixed camera.",
        "A fish. Turns. Fixed camera.",
    ]
    # the start picture (scaled, not cut) is the anchor of every segment
    start = np.asarray(Image.open(work / "start.png"))
    assert start.shape == (SIZE[1], SIZE[0], 3)
    assert {w["start"]["inputs"]["image"] for w in fake.queued} == {"demo_start.png"}
    # the latent of a segment is sent back for the next one
    assert "previous" not in fake.queued[0]
    sent = fake.queued[1]["previous"]["inputs"]["latent"]
    assert sent == "demo_s00.latent"
    assert fake.files[sent] == (work / "seg00" / "latent.latent").read_bytes()
    state = json.loads((work / "long.json").read_text())
    assert len(state["segments"]) == 3 and state["seed"] == 10
    video = work / "demo.mp4"
    count = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-count_frames",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=nb_read_frames",
            "-of",
            "csv=p=0",
            str(video),
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert int(count) == 17
    # the fish keeps moving on: no anchor, no frame twice, no jump back at the joins
    frames = long.read_segment(work / "frames")
    assert len(frames) == 17
    xs = [int(np.nonzero(f[25, :, 0] > 200)[0][0]) for f in frames]
    assert all(b - a == 2 for a, b in itertools.pairwise(xs))

    # again: nothing made; --redo 2 makes the last segment only
    assert run(setup, *argv) == 0
    assert len(fake.queued) == 3
    assert run(setup, *argv, "--redo", "2") == 0
    assert len(fake.queued) == 4
    assert fake.queued[-1]["sample_high"]["inputs"]["noise_seed"] == 12
    # longer (25 frames): goes on from the last segment, two more
    assert run(setup, "run", "demo", "--scene", "test", "--seconds", "3") == 0
    assert len(fake.queued) == 6
    out = work / "x.mp4"
    assert run(setup, "assemble", "demo", "--out", str(out), "--interpolate", "16") == 0
    assert out.exists()
    # a fixed number of frames left out: the anchor and the replay come back
    assert run(setup, "assemble", "demo", "--sheets") == 0
    sheet = Image.open(work / "join1.png")
    assert sheet.size == (SIZE[0] // 4 * 12, SIZE[1] // 4 * 2 + 4)
    assert run(setup, "assemble", "demo", "--overlap", "1", "--blend", "0") == 0
    frames = long.read_segment(work / "frames")
    xs = [int(np.nonzero(f[25, :, 0] > 200)[0][0]) for f in frames]
    assert any(b < a for a, b in itertools.pairwise(xs))


def test_another_picture_is_refused(setup: dict[str, Any]) -> None:
    work = setup["work"] / "demo"
    work.mkdir(parents=True)
    Image.fromarray(scene(5)).save(work / "start.png")
    (work / "long.json").write_text(json.dumps({"segments": [{}]}))
    with pytest.raises(SystemExit):
        run(setup, "run", "demo", "--image", str(setup["image"]), "--scene", "test")
    with pytest.raises(SystemExit):
        run(setup, "run", "other", "--scene", "test")  # no picture at all


def test_check_tells_what_is_missing(
    setup: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    fake = setup["comfy"]
    for node in long.NODES:
        fake.info[node] = {"input": {}}
    fake.info["UnetLoaderGGUF"] = {
        "input": {"required": {"unet_name": [["high.gguf", "low.gguf"]]}}
    }
    fake.info["CLIPLoader"] = {
        "input": {
            "required": {"clip_name": ["COMBO", {"options": ["umt5.safetensors"]}]}
        }
    }
    fake.info["VAELoader"] = {"input": {"required": {"vae_name": [["other"]]}}}
    del fake.info["WanImageToVideoSVIPro"]
    assert run(setup, "check") == 1
    out = capsys.readouterr().out
    assert "ok: high.gguf" in out and "ok: low.gguf" in out
    assert "ok: umt5.safetensors" in out
    assert "missing node: WanImageToVideoSVIPro" in out
    assert "missing model: vae.safetensors" in out
    assert "missing node: LoraLoaderModelOnly" in out


def test_comfy_unreachable(
    setup: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def down(*args: Any, **kwargs: Any) -> bytes:
        raise long.ComfyError("ComfyUI not reachable", fatal=True)

    monkeypatch.setattr(long, "_call", down)
    image = str(setup["image"])
    assert run(setup, "run", "demo", "--image", image, "--scene", "test") == 2
    assert "not reachable" in capsys.readouterr().out


def test_the_folder_stands_alone() -> None:
    """The client imports nothing of the repository: it can be copied anywhere."""
    source = (long.HERE / "svi_long.py").read_text(encoding="utf-8")
    for module in ("wan_clips", "build_atlas", "generate_stills"):
        assert module not in source
    names = {p.name for p in long.HERE.iterdir()}
    assert {"README.md", "requirements.txt", "setup.sh", "svi-long"} <= names
    assert {"install_svi.sh", "svi_long.json"} <= names


def test_the_server_comes_from_the_environment(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("COMFY_URL", "http://server:8188/")
    fresh = importlib.reload(long)
    try:
        assert fresh.DEFAULT_COMFY == "http://server:8188/"
        seen: list[str] = []

        def call(url: str, *args: Any, **kwargs: Any) -> bytes:
            seen.append(url)
            raise fresh.ComfyError("down", fatal=True)

        monkeypatch.setattr(fresh, "_call", call)
        assert fresh.main(["--work", str(tmp_path), "check"]) == 2
        assert seen[0].startswith("http://server:8188/object_info/")
    finally:
        monkeypatch.delenv("COMFY_URL")
        importlib.reload(long)


def test_a_black_segment_is_not_kept(setup: dict[str, Any]) -> None:
    """NaN in the sampling: ComfyUI writes black frames and a NaN latent."""
    fake = setup["comfy"]
    history = fake.history

    def broken(workflow: dict[str, Any]) -> dict[str, Any]:
        entry = history(workflow)
        if (
            "previous" in workflow
            and workflow["sample_high"]["inputs"]["noise_seed"] == 11
        ):
            for item in entry["outputs"]["save"]["images"]:
                fake.made[item["filename"]] = png(
                    np.zeros((SIZE[1], SIZE[0], 3), np.uint8)
                )
        return entry

    fake.history = broken
    argv = ["run", "demo", "--scene", "test", "--seconds", "2"]
    assert run(setup, *argv, "--image", str(setup["image"]), "--seed", "10") == 3
    work = setup["work"] / "demo"
    assert len(fake.queued) == 2  # stopped: segment 2 never made from a black one
    assert not (work / "seg01").exists()
    state = json.loads((work / "long.json").read_text())
    assert len(state["segments"]) == 1
    # again with another seed: goes on from segment 1
    assert run(setup, *argv, "--seed", "50") == 0
    seeds = [w["sample_high"]["inputs"]["noise_seed"] for w in fake.queued]
    assert seeds == [10, 11, 51, 52]


def test_a_nan_latent_is_seen() -> None:
    import struct

    def latent(values: np.ndarray, kind: str) -> bytes:
        raw = values.tobytes()
        header = json.dumps(
            {
                "latent_tensor": {
                    "dtype": kind,
                    "shape": [values.size],
                    "data_offsets": [0, len(raw)],
                }
            }
        ).encode()
        return struct.pack("<Q", len(header)) + header + raw

    good = np.asarray([0.5, -2.0, 7.0], np.float32)
    assert not long.latent_is_broken(latent(good, "F32"))
    assert long.latent_is_broken(latent(np.asarray([1.0, np.nan], np.float32), "F32"))
    assert long.latent_is_broken(latent(np.asarray([np.inf], np.float16), "F16"))
    bf16 = (np.asarray([np.nan, 1.0], np.float32).view(np.uint32) >> 16).astype(
        np.uint16
    )
    assert long.latent_is_broken(latent(bf16, "BF16"))
    assert not long.latent_is_broken(b"not a latent")


# ---------------------------------------------------------------------------
# Any photo, one segment a beat
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("width", "height"),
    [(1344, 756), (4000, 3000), (3000, 4000), (1080, 1920), (800, 800), (6000, 2000)],
)
def test_any_photo_keeps_its_ratio(width: int, height: int) -> None:
    area = long.RESOLUTIONS["480"]
    w, h = long.video_size(width, height, area)
    assert w % 16 == 0 and h % 16 == 0
    assert abs(w / h - width / height) / (width / height) < 0.05
    assert 0.85 < w * h / area < 1.15
    assert long.video_size(1344, 756, area) == (848, 480)


def test_the_photo_is_not_cut(tmp_path: Path) -> None:
    # a portrait photo stored sideways (EXIF orientation 6): turned, then scaled
    photo = Image.new("RGB", (400, 300), (0, 0, 255))
    photo.paste((255, 0, 0), (0, 0, 40, 300))  # a red band on the left edge
    exif = Image.Exif()
    exif[0x0112] = 6
    path = tmp_path / "p.jpg"
    photo.save(path, exif=exif.tobytes())
    start = long.start_picture(path, long.RESOLUTIONS["480"])
    assert start.width < start.height  # turned upright
    assert start.size == long.video_size(300, 400, long.RESOLUTIONS["480"])
    top = np.asarray(start)[:5].reshape(-1, 3).mean(axis=0)
    assert top[0] > 200 and top[2] < 60  # the band, now on top, is still there


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="no ffmpeg")
def test_one_segment_a_beat_without_command(setup: dict[str, Any]) -> None:
    fake = setup["comfy"]
    photo = setup["image"].with_name("my photo.png")
    shutil.copy(setup["image"], photo)
    argv = [
        "--image", str(photo),
        "--prompt", "A walking man. [BEAT]",
        "--beat", "The man walks on the road, a red car passes.",
        "--beat", "The man arrives in a little town.",
    ]  # fmt: skip
    assert run(setup, *argv) == 0
    assert [w["positive"]["inputs"]["text"] for w in fake.queued] == [
        "A walking man. The man walks on the road, a red car passes.",
        "A walking man. The man arrives in a little town.",
    ]
    work = setup["work"] / "my_photo"  # named after the picture
    assert (work / "my_photo.mp4").exists()
    state = json.loads((work / "long.json").read_text())
    assert len(state["prompts"]) == 2 and state["seconds"] is None
    # again by its name only: the same story, nothing to make
    assert run(setup, "my_photo") == 0
    assert len(fake.queued) == 2
    # one more beat: the story goes on with a third segment
    more = [*argv, "--beat", "He sits on a bench."]
    assert run(setup, *more) == 0
    assert len(fake.queued) == 3
    assert fake.queued[-1]["positive"]["inputs"]["text"].endswith("bench.")


def test_plan_tells_the_size(
    setup: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    image = str(setup["image"])
    assert (
        run(
            setup,
            "plan",
            "--image",
            image,
            "--prompt",
            "x [BEAT]",
            "--beat",
            "a",
            "--beat",
            "b",
        )
        == 0
    )
    first = capsys.readouterr().out.splitlines()[0]
    assert first.startswith("2 segments of 9 frames, 64x48")


def test_no_picture_no_name(setup: dict[str, Any]) -> None:
    with pytest.raises(SystemExit):
        run(setup, "--prompt", "x")
