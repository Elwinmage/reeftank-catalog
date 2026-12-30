"""tools/svi-long/wan_clip.py: a 5 s Wan 2.2 clip from a picture and a prompt."""

from __future__ import annotations

import importlib
import io
import json
import shutil
import sys
import urllib.parse
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent.parent / "tools" / "svi-long"))
clip = importlib.import_module("wan_clip")
base = importlib.import_module("svi_long")


class FakeComfy:
    """ComfyUI: keeps the uploads, answers a clip of `length` frames."""

    def __init__(self) -> None:
        self.files: dict[str, bytes] = {}
        self.queued: list[dict[str, Any]] = []
        self.made: dict[str, bytes] = {}
        self.black = False
        self.info: dict[str, Any] = {}

    def __call__(
        self, url: str, data: bytes | None = None, headers: dict | None = None
    ) -> bytes:
        parsed = urllib.parse.urlparse(url)
        if parsed.path == "/upload/image":
            assert data is not None
            name = data.split(b'filename="')[1].split(b'"')[0].decode()
            self.files[name] = data.split(b"\r\n\r\n", 1)[1].rsplit(b"\r\n--", 2)[0]
            return json.dumps({"name": name, "subfolder": ""}).encode()
        if parsed.path == "/prompt":
            assert data is not None
            self.queued.append(json.loads(data)["prompt"])
            return json.dumps({"prompt_id": str(len(self.queued))}).encode()
        if parsed.path.startswith("/history/"):
            prompt_id = parsed.path.rsplit("/", 1)[1]
            return json.dumps(
                {prompt_id: self.history(self.queued[int(prompt_id) - 1])}
            ).encode()
        if parsed.path == "/view":
            return self.made[urllib.parse.parse_qs(parsed.query)["filename"][0]]
        if parsed.path.startswith("/object_info/"):
            node = parsed.path.rsplit("/", 1)[1]
            return json.dumps(
                {node: self.info[node]} if node in self.info else {}
            ).encode()
        raise AssertionError(url)

    def history(self, workflow: dict[str, Any]) -> dict[str, Any]:
        i2v = workflow["i2v"]["inputs"]
        start = Image.open(io.BytesIO(self.files[workflow["start"]["inputs"]["image"]]))
        assert start.size == (i2v["width"], i2v["height"])
        images = []
        for index in range(i2v["length"]):
            frame = np.asarray(start.convert("RGB")).copy()
            if self.black:
                frame[...] = 0
            out = io.BytesIO()
            Image.fromarray(frame).save(out, "PNG")
            name = f"clip_{index:05d}_.png"
            self.made[name] = out.getvalue()
            images.append({"filename": name, "subfolder": "", "type": "output"})
        return {
            "status": {"status_str": "success", "completed": True},
            "outputs": {"save": {"images": images}},
        }


@pytest.fixture
def setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    fake = FakeComfy()
    monkeypatch.setattr(base, "_call", fake)
    monkeypatch.setitem(base.RESOLUTIONS, "480", 64 * 48)
    image = tmp_path / "Walking man.jpg"
    Image.new("RGB", (400, 300), (90, 120, 160)).save(image)
    return {"comfy": fake, "image": image, "work": tmp_path / "videos"}


def run(setup: dict[str, Any], *argv: str) -> int:
    return clip.main(["--work", str(setup["work"]), *argv])


def test_frames_of_a_clip() -> None:
    assert clip.frame_count(5, 16) == 81
    for seconds in (1, 2.5, 5, 7):
        frames = clip.frame_count(seconds, 16)
        assert (frames - 1) % 4 == 0 and abs(frames - 1 - seconds * 16) <= 2


def test_the_shipped_settings() -> None:
    settings = clip.load_settings()
    assert set(settings["presets"]) == {"fast", "quality"}
    # the models are those install_svi.sh downloads
    script = (base.HERE / "install_svi.sh").read_text(encoding="utf-8")
    for _, _, name in clip.model_checks(settings):
        assert name.replace("Q4_K_M", "$QUANT") in script
    # no SVI here: a plain Wan 2.2 clip
    assert not any("SVI" in name for _, _, name in clip.model_checks(settings))


@pytest.mark.parametrize("preset", ["fast", "quality"])
def test_workflow(preset: str) -> None:
    settings = clip.load_settings()
    w = clip.build_workflow(
        settings, preset, start="s.png", size=(848, 480), frames=81,
        prompt="p", negative="n", seed=5, prefix="x",
    )  # fmt: skip
    for node in w.values():
        for value in node["inputs"].values():
            if (
                isinstance(value, list)
                and len(value) == 2
                and isinstance(value[0], str)
            ):
                assert value[0] in w
    i2v = w["i2v"]["inputs"]
    assert i2v["start_image"] == ["start", 0]
    assert (i2v["width"], i2v["height"], i2v["length"]) == (848, 480, 81)
    sampling = settings["presets"][preset]
    high, low = w["sample_high"]["inputs"], w["sample_low"]["inputs"]
    assert high["end_at_step"] == low["start_at_step"] == sampling["switch"]
    assert high["cfg"] == sampling["cfg"]
    assert ("high_lora0" in w) == (preset == "fast")
    if preset == "fast":
        assert w["high_lora0"]["inputs"]["strength_model"] == 1.0


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="no ffmpeg")
def test_a_clip_from_a_picture(setup: dict[str, Any]) -> None:
    fake = setup["comfy"]
    argv = [
        "--image",
        str(setup["image"]),
        "--prompt",
        "The man walks.",
        "--seconds",
        "0.5",
    ]
    assert run(setup, *argv, "--seed", "7") == 0
    work = setup["work"] / "Walking_man"
    assert (work / "Walking_man-7.mp4").exists()
    assert Image.open(work / "start.png").size == (64, 48)  # whole, 4:3 kept
    w = fake.queued[0]
    assert w["positive"]["inputs"]["text"] == "The man walks."
    assert w["sample_high"]["inputs"]["noise_seed"] == 7
    assert w["i2v"]["inputs"]["length"] == 9
    # a second draw: another seed, another file, both in clip.json
    assert run(setup, *argv, "--quality", "quality") == 0
    clips = json.loads((work / "clip.json").read_text())["clips"]
    assert len(clips) == 2 and clips[1]["quality"] == "quality"
    assert (work / clips[1]["video"]).exists()


def test_a_black_clip_is_told(
    setup: dict[str, Any], capsys: pytest.CaptureFixture[str]
) -> None:
    setup["comfy"].black = True
    argv = ["--image", str(setup["image"]), "--prompt", "x", "--seconds", "0.5"]
    assert run(setup, *argv) == 3
    assert "--bf16-unet" in capsys.readouterr().out


def test_check(setup: dict[str, Any], capsys: pytest.CaptureFixture[str]) -> None:
    fake = setup["comfy"]
    fake.info["KSamplerAdvanced"] = fake.info["SaveImage"] = {"input": {}}
    assert run(setup, "check") == 1
    out = capsys.readouterr().out
    assert "missing node: WanImageToVideo" in out
    assert "missing node: UnetLoaderGGUF" in out


def test_options_in_any_order(
    setup: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[str] = []

    def down(url: str, *args: Any, **kwargs: Any) -> bytes:
        seen.append(url)
        raise base.ComfyError("down", fatal=True)

    monkeypatch.setattr(base, "_call", down)
    argv = [
        "--image",
        str(setup["image"]),
        "--prompt",
        "x",
        "--comfy",
        "http://srv:8188/",
    ]
    assert run(setup, *argv) == 2
    assert seen[0].startswith("http://srv:8188/upload/image")
