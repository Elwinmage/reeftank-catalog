"""Corals made of Wan clips: wording, species files, generation, staging, accept."""

from __future__ import annotations

import argparse
import importlib
import io
import json
import shutil
import sys
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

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
    assert in_catalog.isdisjoint(spec["species_motions"])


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


def test_gemini_is_not_for_the_corals(catalog: Path, comfy: CoralComfy) -> None:
    workflow(catalog)
    assert run(catalog, "generate", "--gemini") == 2
    assert comfy.queued == []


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
    assert len(frames) > cycle * wan.PREVIEW_SWIMS
    # the coral is drawn: opaque pixels, in colours (not the grey of an empty mask)
    assert frames[0].getchannel("A").getbbox() is not None
    assert frames[0].convert("RGB").getcolors(1 << 16) is not None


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


# ---------------------------------------------------------------------------
# What goes wrong
# ---------------------------------------------------------------------------


def both_pictures(catalog: Path, entry_id: str) -> None:
    natural.coral_frame(40, 0).save(catalog / "photos" / f"{entry_id}-1.png")
    natural.coral_frame(0, 0).save(catalog / "photos" / f"{entry_id}-closed.png")


def test_a_coral_without_its_motion_sentence_has_no_prompt() -> None:
    with pytest.raises(SystemExit, match="Goniopora: no day motion in the wording"):
        wan.clip_prompt(SPEC, "day", "Goniopora", "magenta", None, "goniopora_lobata")
    # the sentence is the one of the entry: a name alone finds none
    with pytest.raises(SystemExit, match="Xenia: no close motion in the wording"):
        wan.clip_prompt(SPEC, "close", "Xenia", "magenta")


def test_a_catalog_without_seeds_has_no_coral_to_make(tmp_path: Path) -> None:
    assert wan.coral_seeds(tmp_path) == {}
    assert wan.targets(tmp_path, section="corals") == []


def test_a_coral_is_staged_from_its_two_clips_only(
    catalog: Path, comfy: CoralComfy, monkeypatch: pytest.MonkeyPatch
) -> None:
    workflow(catalog)
    assert run(catalog, "generate", "--only", "xenia") == 0
    folder = catalog / "clips" / "xenia"
    spec = wan.load_spec(catalog / "prompts.json")
    # coral_natural.py refusing the clips fails the staging, and what was staged is gone
    asked: list[list[str]] = []
    monkeypatch.setattr(wan.coral_natural, "main", lambda argv: asked.append(argv) or 2)
    with pytest.raises(SystemExit, match=r"xenia: coral_natural\.py failed"):
        wan.stage_coral(folder, spec)
    assert asked[0][0] == "xenia" and str(folder / "day.gif") in asked[0]
    assert not (folder / "build" / "xenia").exists()
    # one clip alone is not enough: coral_natural.py is not even asked
    (folder / "close.gif").unlink()
    with pytest.raises(
        SystemExit, match="xenia: the day and close clips are both needed"
    ):
        wan.stage_coral(folder, spec)
    assert len(asked) == 1


def test_generate_needs_a_workflow_with_its_placeholders(
    catalog: Path, comfy: CoralComfy
) -> None:
    bare = catalog / "bare.json"
    bare.write_text(
        json.dumps({"1": {"class_type": "Note", "inputs": {"text": "hello"}}}),
        encoding="utf-8",
    )
    with pytest.raises(SystemExit, match=r"bare\.json: no .*\(see `template`\)"):
        run(catalog, "generate", "--workflow", str(bare))
    assert comfy.queued == []


def test_limit_makes_the_first_corals_only(
    catalog: Path, comfy: CoralComfy, capsys: pytest.CaptureFixture[str]
) -> None:
    workflow(catalog)
    both_pictures(catalog, "zoanthus")
    assert run(catalog, "generate", "--limit", "1") == 0
    assert "1 done, 0 failed, 0 without pictures" in capsys.readouterr().out
    assert (catalog / "clips" / "xenia" / "build" / "xenia").exists()
    assert not (catalog / "clips" / "zoanthus").exists()
    assert len(comfy.queued) == 2


def test_a_clip_comfy_did_not_make_fails_its_coral_or_stops_the_run(
    catalog: Path,
    comfy: CoralComfy,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    workflow(catalog)
    both_pictures(catalog, "zoanthus")
    # a clip that fails drops its coral: the next one is still tried
    comfy.fail = "out of memory"
    assert run(catalog, "generate") == 1
    out = capsys.readouterr().out
    assert "xenia: failed (" in out and "zoanthus: failed (" in out
    assert "0 done, 2 failed, 0 without pictures" in out
    assert len(comfy.queued) == 2  # one clip asked for each, none after it

    # ComfyUI gone: the next ones cannot work either, the run stops there
    def gone(*_: Any, **__: Any) -> Path:
        raise wan.ComfyError("ComfyUI not reachable", fatal=True)

    monkeypatch.setattr(wan, "make_clip", gone)
    assert run(catalog, "generate") == 2
    out = capsys.readouterr().out
    assert "stopped on xenia: ComfyUI not reachable; start again later" in out
    assert "zoanthus" not in out and "done," not in out


def test_still_needs_its_wording(catalog: Path) -> None:
    spec = {key: value for key, value in SPEC.items() if key != "stills"}
    (catalog / "prompts.json").write_text(json.dumps(spec), encoding="utf-8")
    with pytest.raises(
        SystemExit, match=r"prompts\.json: no wording for a open picture"
    ):
        run(catalog, "still", "xenia", "open")
    # a wording with one kind of picture only
    spec["stills"] = {"open": "open [SPECIE]"}
    (catalog / "prompts.json").write_text(json.dumps(spec), encoding="utf-8")
    with pytest.raises(SystemExit, match="no wording for a closed picture"):
        run(catalog, "still", "xenia", "closed")
