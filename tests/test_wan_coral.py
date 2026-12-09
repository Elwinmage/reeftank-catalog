"""Corals made of Wan clips: wording, species files, generation, staging, accept."""

from __future__ import annotations

import argparse
import importlib
import io
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

import pytest
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
sys.path.insert(0, str(Path(__file__).parent))
wan = importlib.import_module("wan_clips")
validate = importlib.import_module("validate")
base = importlib.import_module("test_wan_clips")
natural = importlib.import_module("test_coral_natural")

ROOT = Path(__file__).parent.parent
SEEDS = sorted((ROOT / "prompts" / "corals").glob("*.meta.json"))

#: The wording of the tests: short clips, one species
SPEC = {
    "version": 2,
    "model": "wan-test",
    "fps": 16,
    "size": [200, 100],
    "atlas_fps": 12,
    "clips": {
        "day": {
            "frames": 6,
            "last": "same",
            "range": "0-5:1",
            "prompt": "day [SPECIE] on [BACKGROUND]. [MOTION]",
        },
        "close": {
            "frames": 5,
            "last": "closed",
            "range": "0-4:1",
            "prompt": "close [SPECIE]. [MOTION]",
        },
    },
    "stills": {
        "open": "open [SPECIE] on [BACKGROUND]",
        "closed": "closed [SPECIE] on [BACKGROUND]",
    },
    "species_motions": {
        "xenia": {"day": "The crowns pulse.", "close": "The crowns shut."},
        "zoanthus": {"day": "The discs sway.", "close": "The discs shut."},
    },
    "negative": "blurry",
}


class CoralComfy(base.FakeComfy):
    """ComfyUI making the day and the close clips of a synthetic coral."""

    def __call__(
        self, url: str, data: bytes | None = None, headers: dict | None = None
    ) -> bytes:
        if "/view?" in url:
            if self.clip is not None:  # one clip whatever is asked
                return self.clip
            return CLOSE if "_close" in url else DAY
        return super().__call__(url, data, headers)


DAY = base.gif([natural.coral_frame(40, s) for s in (0, 3, 6, 3, 0, -3)])
CLOSE = base.gif(
    [
        natural.coral_frame(40 - 9 * n, 0, (1 - 0.05 * n, 1, 1 + 0.15 * n))
        for n in range(5)
    ]
)


def seed_of(scientific: str) -> dict[str, Any]:
    """A seed file: names in every language, size, palette (fluo flags only)."""
    return {
        "names": {lang: f"Coral {lang}" for lang in validate.LANGUAGES},
        "scientific": scientific,
        "water_types": ["marine"],
        "size_cm": [10, 30],
        "palette": [{"fluo": False}, {"fluo": True}, {"fluo": False}],
    }


@pytest.fixture
def catalog(tmp_path: Path) -> Path:
    """A catalog with two corals to make, their pictures (xenia only), a coral done."""
    root = tmp_path / "catalog"
    seeds = root / "prompts" / "corals"
    seeds.mkdir(parents=True)
    for entry_id, name in (
        ("xenia", "Xenia sp."),
        ("zoanthus", "Zoanthus sp."),
        ("done", "Goniopora lobata"),
    ):
        (seeds / f"{entry_id}.meta.json").write_text(
            json.dumps(seed_of(name)), encoding="utf-8"
        )
    folder = root / "corals" / "done"
    folder.mkdir(parents=True)
    (folder / "species.json").write_text(
        json.dumps({"kind": "coral", "atlas": {"shade": "a", "mask": "b"}}),
        encoding="utf-8",
    )
    photos = root / "photos"
    photos.mkdir()
    natural.coral_frame(40, 0).save(photos / "xenia-1.png")
    natural.coral_frame(0, 0).save(photos / "xenia-closed.png")
    (root / "prompts.json").write_text(json.dumps(SPEC), encoding="utf-8")
    return root


def run(root: Path, *argv: str) -> int:
    return wan.main(
        [
            "--root",
            str(root),
            "--section",
            "corals",
            "--prompts",
            str(root / "prompts.json"),
            *argv,
        ]
    )


@pytest.fixture
def comfy(monkeypatch: pytest.MonkeyPatch) -> CoralComfy:
    fake = CoralComfy()
    monkeypatch.setattr(wan, "_call", fake)
    return fake


def workflow(root: Path) -> Path:
    export = root / "export.json"
    export.write_text(json.dumps(base.EXPORT), encoding="utf-8")
    assert run(root, "template", str(export)) == 0
    return root / "clips" / "wan_workflow.json"


# ---------------------------------------------------------------------------
# What the repository ships
# ---------------------------------------------------------------------------


def test_the_real_wording() -> None:
    spec = wan.load_spec(wan.PROMPT_FILES["corals"])
    assert set(spec["clips"]) == set(wan.CORAL_CLIPS)
    assert spec["clips"]["day"]["last"] == "same"
    assert spec["clips"]["close"]["last"] == "closed"
    for clip in wan.CORAL_CLIPS:
        frames = spec["clips"][clip]["frames"]
        assert (frames - 1) % 4 == 0  # Wan: 4n + 1 frames
        assert wan.clip_range(spec, clip) == f"0-{frames - 1}:1"
    for kind in ("open", "closed"):
        assert "[SPECIE]" in spec["stills"][kind]
    assert spec["atlas_fps"] == 12


def test_there_are_seven_species_to_start() -> None:
    assert [p.name.removesuffix(".meta.json") for p in SEEDS] == [
        "catalaphyllia_jardinei",
        "fimbriaphyllia_ancora",
        "goniopora_lobata",
        "heliofungia_actiniformis",
        "sarcophyton_glaucum",
        "xenia",
        "zoanthus",
    ]


@pytest.mark.parametrize("seed", SEEDS, ids=lambda p: p.name.split(".")[0])
def test_every_species_is_described_and_worded(seed: Path) -> None:
    entry_id = seed.name.removesuffix(".meta.json")
    meta = json.loads(seed.read_text(encoding="utf-8"))
    # The default colours are measured on the clips: given here, the entry is valid
    described = {
        **meta,
        "palette": [{"default": "#808080", **c} for c in meta["palette"]],
    }
    assert validate.check_description(described, "corals") == []
    assert validate.missing_fields(described, "corals") == []
    assert set(meta["names"]) == set(validate.LANGUAGES)
    assert all(c["fluo"] in (True, False) for c in meta["palette"])
    # The zones the clips are split in are three: tentacles, tips, skeleton
    assert len(meta["palette"]) == 3
    spec = wan.load_spec(wan.PROMPT_FILES["corals"])
    name = wan.coral_name(ROOT, entry_id)
    assert not name.endswith("sp.")
    for clip in wan.CORAL_CLIPS:
        prompt = wan.clip_prompt(spec, clip, name, "magenta", None, entry_id)
        assert name in prompt and "[" not in prompt
        assert spec["species_motions"][entry_id][clip] in prompt


def test_the_ids_are_not_in_the_catalog_twice() -> None:
    in_catalog = {p.name for p in (ROOT / "corals").iterdir() if p.is_dir()}
    spec = wan.load_spec(wan.PROMPT_FILES["corals"])
    assert set(spec["species_motions"]) == {
        p.name.removesuffix(".meta.json") for p in SEEDS
    }
    # a species of the wording already in the catalog is one made of its clips
    # (accepted): `generate` leaves it alone
    for entry_id in in_catalog & set(spec["species_motions"]):
        descriptor = wan.read_descriptor(ROOT / "corals" / entry_id)
        assert wan.is_real_animation(descriptor), entry_id
        assert entry_id not in {p.name for p in wan.coral_targets(ROOT)}


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------


def test_the_corals_to_make(catalog: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert [p.name for p in wan.targets(catalog, section="corals")] == [
        "xenia",
        "zoanthus",
    ]
    assert [p.name for p in wan.targets(catalog, ["zoanthus"], "corals")] == [
        "zoanthus"
    ]
    assert run(catalog, "todo") == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].split() == ["xenia", "ready"]
    assert lines[1].split() == ["zoanthus", "no", "photo"]
    assert lines[2] == "2 corals without a real animation"


def test_prompt_and_still_commands(
    catalog: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert run(catalog, "prompt", "xenia", "close") == 0
    assert capsys.readouterr().out.strip() == "close Xenia. The crowns shut."
    assert run(catalog, "still", "zoanthus", "open", "--background", "green") == 0
    assert capsys.readouterr().out.strip() == "open Zoanthus on green"
    assert run(catalog, "still", "xenia", "closed") == 0
    assert capsys.readouterr().out.strip() == "closed Xenia on magenta"
    with pytest.raises(SystemExit):  # a fish clip is not a coral clip
        run(catalog, "prompt", "xenia", "swim")


def test_the_clips_belong_to_the_section(catalog: Path) -> None:
    with pytest.raises(SystemExit):
        run(catalog, "generate", "--clips", "swim")
    with pytest.raises(SystemExit):
        base.run(catalog, "generate", "--clips", "day")  # a fish has no day clip


def dome(
    box: tuple[int, int, int, int],
    key: tuple[int, int, int] = (247, 46, 236),
    fill: tuple[int, int, int] = (110, 90, 60),
) -> bytes:
    """A picture of a colony (a brown dome) on a flat key colour, as PNG bytes."""
    image = Image.new("RGB", (640, 360), key)
    ImageDraw.Draw(image).ellipse(box, fill=fill)
    out = io.BytesIO()
    image.save(out, "PNG")
    return out.getvalue()


GREEN = (0, 255, 0)
OPEN = (90, 40, 550, 330)
CLOSED = (120, 80, 520, 330)  # smaller, same centre, same foot


def test_gemini_needs_its_key(
    catalog: Path,
    comfy: CoralComfy,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    workflow(catalog)
    monkeypatch.delenv(wan.stills.KEY_ENV, raising=False)
    assert run(catalog, "generate", "--gemini") == 2
    assert "GEMINI_API_KEY" in capsys.readouterr().out
    assert comfy.queued == []


def test_gemini_makes_the_two_pictures(
    catalog: Path,
    comfy: CoralComfy,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    workflow(catalog)
    monkeypatch.setenv(wan.stills.KEY_ENV, "key")
    monkeypatch.setattr(wan.time, "sleep", lambda _: None)
    blank = dome((0, 0, 0, 0))  # no colony: refused
    answers: list[Any] = [
        blank,  # open, magenta: refused
        dome(OPEN, GREEN),  # open, green: kept
        dome(OPEN, GREEN),  # closed, as big as the open one: refused
        dome(CLOSED, GREEN),  # closed: kept
    ]
    asked: list[tuple[str, bytes | None]] = []

    def gemini(
        prompt: str, model: str, key: str, aspect: str, image: bytes | None = None
    ) -> bytes:
        assert aspect == wan.CORAL_ASPECT
        asked.append((prompt, image))
        return answers.pop(0)

    monkeypatch.setattr(wan.stills, "generate", gemini)
    assert run(catalog, "generate", "--only", "zoanthus", "--gemini") == 0
    printed = capsys.readouterr().out
    assert "open picture refused (no coral found" in printed
    assert "closed picture refused (the coral is not smaller" in printed
    assert "zoanthus: staged" in printed
    # open: magenta then green, no picture sent; closed: retouches the open one
    assert "open Zoanthus on magenta" in asked[0][0] and asked[0][1] is None
    assert "open Zoanthus on green" in asked[1][0]
    assert asked[2][0].startswith("Retouch the attached picture.")
    assert "closed Zoanthus on green" in asked[2][0] and asked[2][1] is not None
    assert asked[3][1] == asked[2][1]
    names = sorted(p.name for p in (catalog / "photos").glob("zoanthus-*"))
    assert names == [
        "zoanthus-1-refused.png",
        "zoanthus-2.png",
        "zoanthus-closed-refused.png",  # the first closed one, kept for a look
        "zoanthus-closed.png",
    ]
    # the references and clips come from them; nothing is asked again
    assert (catalog / "clips" / "zoanthus" / "reference_closed.png").exists()
    assert len(comfy.queued) == 2
    assert run(catalog, "generate", "--only", "zoanthus", "--gemini") == 0
    assert len(asked) == 4


def test_memory_is_freed_around_every_clip(catalog: Path, comfy: CoralComfy) -> None:
    workflow(catalog)
    natural.coral_frame(40, 0).save(catalog / "photos" / "zoanthus-1.png")
    natural.coral_frame(0, 0).save(catalog / "photos" / "zoanthus-closed.png")
    run(catalog, "generate", "--only", "zoanthus")
    assert len(comfy.queued) == 2
    assert comfy.freed == 4  # before and after each of the two clips
    comfy.fail = "out of memory"
    comfy.freed = 0
    run(catalog, "generate", "--only", "zoanthus", "--redo")
    assert comfy.freed >= 2  # freed after a failure too


def test_gemini_background_forced(
    catalog: Path,
    comfy: CoralComfy,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`--background green`: the open picture is never asked on magenta."""
    workflow(catalog)
    monkeypatch.setenv(wan.stills.KEY_ENV, "key")
    monkeypatch.setattr(wan.time, "sleep", lambda _: None)
    blank = dome((0, 0, 0, 0))
    answers: list[Any] = [blank, dome(OPEN, GREEN), dome(CLOSED, GREEN)]
    prompts: list[str] = []

    def gemini(
        prompt: str, model: str, key: str, aspect: str, image: bytes | None = None
    ) -> bytes:
        prompts.append(prompt)
        return answers.pop(0)

    monkeypatch.setattr(wan.stills, "generate", gemini)
    args = ("generate", "--only", "zoanthus", "--gemini", "--background", "green")
    assert run(catalog, *args) == 0
    assert all("magenta" not in p for p in prompts)
    assert "open Zoanthus on green" in prompts[0]
    assert "open Zoanthus on green" in prompts[1]  # the retry stays on green


def test_gemini_pale_coral_goes_to_green(
    catalog: Path,
    comfy: CoralComfy,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A coral the magenta eats into is asked again, and its closed one, on green."""
    workflow(catalog)
    monkeypatch.setenv(wan.stills.KEY_ENV, "key")
    monkeypatch.setattr(wan.time, "sleep", lambda _: None)
    salmon = (230, 130, 130)
    answers: list[Any] = [
        dome(OPEN, (217, 73, 156), salmon),  # magenta: the coral is translucent
        dome(OPEN, GREEN, salmon),  # green: kept
        dome(CLOSED, GREEN, salmon),
    ]
    prompts: list[str] = []

    def gemini(
        prompt: str, model: str, key: str, aspect: str, image: bytes | None = None
    ) -> bytes:
        prompts.append(prompt)
        return answers.pop(0)

    monkeypatch.setattr(wan.stills, "generate", gemini)
    assert run(catalog, "generate", "--only", "zoanthus", "--gemini") == 0
    assert "the coral is lost on magenta" in capsys.readouterr().out
    assert "on magenta" in prompts[0] and "on green" in prompts[1]
    assert "closed Zoanthus on green" in prompts[2]
    # a contrasted coral is kept on magenta
    assert wan.keyed_opacity(Image.open(io.BytesIO(dome(OPEN)))) == pytest.approx(1.0)


def test_gemini_failures(
    catalog: Path,
    comfy: CoralComfy,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    workflow(catalog)
    monkeypatch.setenv(wan.stills.KEY_ENV, "key")
    monkeypatch.setattr(wan.time, "sleep", lambda _: None)
    answers: list[Any] = [dome(OPEN), dome(OPEN)]  # open (magenta), closed as big

    def gemini(prompt: str, *args: Any, **kwargs: Any) -> bytes:
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(wan.stills, "generate", gemini)
    # the closed picture never smaller: the coral fails, the open one is kept
    assert (
        run(catalog, "generate", "--only", "zoanthus", "--gemini", "--attempts", "1")
        == 1
    )
    assert "zoanthus: failed (no closed picture fits)" in capsys.readouterr().out
    assert (catalog / "photos" / "zoanthus-closed-refused.png").exists()
    assert not (catalog / "photos" / "zoanthus-closed.png").exists()
    assert comfy.queued == []
    # a refused key stops the run
    answers[:] = [wan.stills.GenerationError("HTTP 403", fatal=True)]
    assert run(catalog, "generate", "--only", "zoanthus", "--gemini") == 2
    assert "stopped on zoanthus: HTTP 403" in capsys.readouterr().out


def test_the_coral_picture_checks() -> None:
    def photo(box: tuple[int, int, int, int], key=(247, 46, 236)) -> Image.Image:
        return Image.open(io.BytesIO(dome(box, key)))

    check = wan.check_coral_photo
    assert check(photo(OPEN)) == []
    assert check(photo(CLOSED), None, photo(OPEN)) == []
    assert any("not smaller" in p for p in check(photo(OPEN), None, photo(OPEN)))
    # a colony that moved
    moved = check(photo((300, 80, 600, 330)), None, photo(OPEN))
    assert any("framing changed" in p for p in moved)
    # cut off on the side, too small, small picture, no flat background
    assert any("touches the edge" in p for p in check(photo((0, 40, 400, 330))))
    assert any("too small" in p for p in check(photo((250, 200, 400, 330))))
    small = Image.new("RGB", (200, 100), (247, 46, 236))
    assert any("too small" in p for p in check(small))
    grey = Image.new("RGB", (640, 360), (128, 128, 128))
    assert any("flat magenta or green" in p for p in check(grey))
    # the foot may be cut by the bottom edge
    assert check(photo((90, 40, 550, 400))) == []


# ---------------------------------------------------------------------------
# Generation, staging, accept
# ---------------------------------------------------------------------------


def test_a_coral_goes_from_its_pictures_to_the_catalog(
    catalog: Path, comfy: CoralComfy, capsys: pytest.CaptureFixture[str]
) -> None:
    workflow(catalog)
    assert run(catalog, "generate") == 0
    out = capsys.readouterr().out
    assert "xenia: staged" in out
    assert "zoanthus: needs" in out and "zoanthus-closed.png" in out
    assert "1 done, 0 failed, 1 without pictures" in out
    # day: open -> open; close: open -> closed (the pictures, as uploaded)
    assert [q["2"]["inputs"]["image"] for q in comfy.queued] == [
        "in/xenia_reference.png",
        "in/xenia_closed.png",
    ]
    assert comfy.queued[0]["1"]["inputs"]["image"] == "in/xenia_reference.png"
    assert comfy.queued[1]["1"]["inputs"]["image"] == "in/xenia_reference.png"
    texts = [q["4"]["inputs"]["text"] for q in comfy.queued]
    assert texts == [
        "day Xenia on magenta. The crowns pulse.",
        "close Xenia. The crowns shut.",
    ]

    folder = catalog / "clips" / "xenia"
    assert (folder / "day.gif").exists() and (folder / "close.gif").exists()
    meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
    assert meta["scientific"] == "Xenia sp."
    assert meta["source"]["type"] == "ai-generated"
    staged = folder / "build" / "xenia"
    desc = json.loads((staged / "species.json").read_text(encoding="utf-8"))
    assert desc["kind"] == "coral"
    assert set(desc["clips"]) == {"day", "close"}
    assert desc["clips"]["day"]["pingpong"] and not desc["clips"]["close"]["loop"]
    assert desc["clips"]["day"]["fps"] == 12
    assert all("default" in colour for colour in desc["palette"])
    assert [c["fluo"] for c in desc["palette"]] == [False, True, False]

    # a second run makes nothing again; the staged entry is looked at, then accepted
    assert run(catalog, "generate", "--only", "xenia") == 0
    assert len(comfy.queued) == 2
    assert run(catalog, "preview", "xenia", "--no-open") == 0
    assert (folder / "preview.webp").exists() and (folder / "preview.html").exists()
    assert run(catalog, "accept") == 0
    assert validate.check_entry(catalog / "corals" / "xenia", "corals") == []
    assert [p.name for p in wan.targets(catalog, section="corals")] == ["zoanthus"]


def test_the_preview_plays_the_day_then_the_closing(
    catalog: Path, comfy: CoralComfy
) -> None:
    workflow(catalog)
    assert run(catalog, "generate", "--only", "xenia") == 0
    staged = catalog / "clips" / "xenia" / "build" / "xenia"
    desc = json.loads((staged / "species.json").read_text(encoding="utf-8"))
    frames = wan.timeline(staged)
    assert all(f.size == tuple(desc["frame"]) for f in frames)
    day = desc["clips"]["day"]
    cycle = day["to"] - day["from"] + 1
    cycle += cycle - 2  # back and forth
    assert len(frames) > cycle * wan.PREVIEW_CORAL_CYCLES
    # the coral is drawn: opaque pixels, in colours (not the grey of an empty mask)
    assert frames[0].getchannel("A").getbbox() is not None
    assert frames[0].convert("RGB").getcolors(1 << 16) is not None


def test_a_new_picture_is_sent_to_the_video_model(
    catalog: Path, comfy: CoralComfy, capsys: pytest.CaptureFixture[str]
) -> None:
    workflow(catalog)
    assert run(catalog, "generate", "--only", "xenia") == 0
    folder = catalog / "clips" / "xenia"
    before = (folder / "reference_closed.png").read_bytes()
    # The closed picture is made again (a different one, newer than the reference)
    closed = catalog / "photos" / "xenia-closed.png"
    natural.coral_frame(15, 0).save(closed)
    stat = (folder / "reference_closed.png").stat()
    os.utime(closed, (stat.st_atime, stat.st_mtime + 10))
    capsys.readouterr()
    assert run(catalog, "generate", "--only", "xenia") == 0  # clips kept: told
    assert "the pictures are newer than the clips" in capsys.readouterr().out
    assert (folder / "reference_closed.png").read_bytes() != before
    # The clip made again goes with the new reference (not the old one)
    assert run(catalog, "redo", "xenia", "--clips", "close") == 0
    assert run(catalog, "generate", "--only", "xenia") == 0
    assert (folder / "reference_closed.png").read_bytes() != before


def test_the_range_follows_the_length_of_the_video() -> None:
    spec = SPEC
    assert wan.clip_range(spec, "close") == "0-4:1"
    assert wan.clip_range(spec, "close", 5) == "0-4:1"  # as wanted: the wording
    # a workflow with a length of its own: the whole video, thinned
    assert wan.clip_range(spec, "close", 9) == "0-8:2"
    assert wan.clip_range(spec, "close", 3) == "0-2:1"
    assert wan.clip_range(spec, "day", 12) == "0-11:2"


def test_a_longer_video_is_used_whole(
    catalog: Path,
    comfy: CoralComfy,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # The workflow made 9 frames where the wording asks 5: the closing must not
    # be cut half way, the last frame (the closed coral) has to be kept
    long = base.gif(
        [
            natural.coral_frame(40 - 5 * n, 0, (1 - 0.03 * n, 1, 1 + 0.08 * n))
            for n in range(9)
        ]
    )
    monkeypatch.setitem(globals(), "CLOSE", long)
    workflow(catalog)
    assert run(catalog, "generate", "--only", "xenia") == 0
    out = capsys.readouterr().out
    assert "close: the video has 9 frames, the wording asks 5" in out
    assert "day: the video has" not in out
    desc = json.loads(
        (catalog / "clips" / "xenia" / "build" / "xenia" / "species.json").read_text(
            encoding="utf-8"
        )
    )
    close = desc["clips"]["close"]
    assert close["to"] - close["from"] + 1 == 5  # 0, 2, 4, 6, 8


def test_redo_and_build_a_coral(catalog: Path, comfy: CoralComfy) -> None:
    workflow(catalog)
    assert run(catalog, "generate", "--only", "xenia") == 0
    folder = catalog / "clips" / "xenia"
    assert run(catalog, "redo", "xenia", "--clips", "close") == 0
    assert not (folder / "close.gif").exists() and not (folder / "build").exists()
    assert run(catalog, "build") == 0  # a clip is missing: nothing to stage
    assert not (folder / "build").exists()
    assert run(catalog, "generate", "--only", "xenia") == 0
    assert len(comfy.queued) == 3  # only the close clip was made again
    assert (folder / "build" / "xenia" / "species.json").exists()
    shutil.rmtree(folder / "build")
    assert run(catalog, "build") == 0
    assert (folder / "build" / "xenia" / "species.json").exists()


def test_a_clip_without_background_fails_the_coral_only(
    catalog: Path, comfy: CoralComfy
) -> None:
    workflow(catalog)
    natural.coral_frame(40, 0).save(catalog / "photos" / "zoanthus-1.png")
    natural.coral_frame(0, 0).save(catalog / "photos" / "zoanthus-closed.png")
    comfy.clip = base.gif([Image.new("RGB", (60, 60), (90, 120, 60))] * 3)
    assert run(catalog, "generate") == 1  # nothing to cut out: both fail, none stops
    assert len(comfy.queued) == 4


def png(image: Image.Image) -> bytes:
    out = io.BytesIO()
    image.save(out, "PNG")
    return out.getvalue()


def test_the_pictures_are_fitted_to_the_video(catalog: Path) -> None:
    args = argparse.Namespace(photos=catalog / "photos")
    opened, closed = wan.coral_photos(args, "xenia")
    assert opened is not None and opened.name == "xenia-1.png"
    assert closed is not None and closed.name == "xenia-closed.png"
    assert wan.coral_photos(args, "zoanthus") == (None, None)
    folder = catalog / "clips" / "xenia"
    wan.prepare_coral_references(opened, closed, folder, (200, 100))
    for name in ("reference.png", "reference_closed.png"):
        assert Image.open(folder / name).size == (200, 100)
    assert wan.reference_background(folder)[0] == "magenta"
