"""Corals made of Wan clips: the cases where something is missing or fails."""

from __future__ import annotations

import importlib
import io
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
sys.path.insert(0, str(Path(__file__).parent))
wan = importlib.import_module("wan_clips")
coral = importlib.import_module("test_wan_coral")
natural = importlib.import_module("test_coral_natural")

catalog = coral.catalog
comfy = coral.comfy
MAGENTA = (247, 46, 236)


def test_a_species_without_its_motion_sentence() -> None:
    with pytest.raises(SystemExit, match="no day motion"):
        wan.clip_prompt(coral.SPEC, "day", "Acropora", "magenta", None, "acropora")


def test_no_seed_folder(tmp_path: Path) -> None:
    assert wan.coral_seeds(tmp_path) == {}


def test_releasing_the_memory_never_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    def refused(*_: Any, **__: Any) -> bytes:
        raise wan.ComfyError("HTTP 404")

    monkeypatch.setattr(wan, "_call", refused)
    wan.release("http://comfy")  # an old ComfyUI without /free: nothing raised


def test_a_wording_without_pictures() -> None:
    with pytest.raises(SystemExit, match="no wording for a open"):
        wan.coral_wording({}, "open", "Xenia", "magenta")


def test_the_opacity_needs_a_key_colour() -> None:
    assert wan.keyed_opacity(Image.new("RGB", (64, 64), (120, 120, 120))) is None


def test_corners_that_are_not_flat() -> None:
    rng = np.random.default_rng(3)
    pixels = np.asarray(MAGENTA, float) + rng.uniform(-60, 60, (360, 640, 3))
    photo = Image.fromarray(np.clip(pixels, 0, 255).astype(np.uint8))
    problems = wan.check_coral_photo(photo, "magenta")
    assert "background is not uniform in the corners" in problems


def test_a_closed_picture_against_an_empty_open_one() -> None:
    closed = Image.open(io.BytesIO(coral.dome(coral.CLOSED)))
    empty = Image.new("RGB", closed.size, MAGENTA)
    # nothing to compare with: only the checks of the picture itself
    assert wan.check_coral_photo(closed, "magenta", empty) == []


def test_gemini_answers_that_are_not_pictures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    answers: list[Any] = [
        wan.stills.GenerationError("HTTP 500"),
        b"not a picture",
        coral.dome(coral.OPEN),
    ]

    def gemini(*_: Any, **__: Any) -> bytes:
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(wan.stills, "generate", gemini)
    monkeypatch.setattr(wan.time, "sleep", lambda _: None)
    photo = wan.ask_coral_picture(
        "open", "zoanthus", "Zoanthus", coral.SPEC, tmp_path, "key", "m", 3, 0
    )
    assert photo is not None and photo.name == "zoanthus-1.png"
    out = capsys.readouterr().out
    assert "no picture (HTTP 500)" in out
    assert "the answer is not an image" in out


def test_staging_needs_both_clips(tmp_path: Path) -> None:
    folder = tmp_path / "xenia"
    folder.mkdir()
    (folder / "day.gif").write_bytes(coral.DAY)
    with pytest.raises(SystemExit, match="both needed"):
        wan.stage_coral(folder, coral.SPEC)


def test_staging_stops_when_the_cut_out_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    folder = tmp_path / "xenia"
    folder.mkdir()
    (folder / "day.gif").write_bytes(coral.DAY)
    (folder / "close.gif").write_bytes(coral.CLOSE)
    natural.coral_frame(40, 0).save(folder / "reference.png")
    monkeypatch.setattr(wan.coral_natural, "main", lambda _: 1)
    with pytest.raises(SystemExit, match="coral_natural.py failed"):
        wan.stage_coral(folder, coral.SPEC)


def test_a_workflow_without_its_placeholders(catalog: Path) -> None:
    flow = catalog / "flow.json"
    flow.write_text(
        json.dumps({"1": {"class_type": "Note", "inputs": {}}}), encoding="utf-8"
    )
    with pytest.raises(SystemExit, match="see `template`"):
        coral.run(catalog, "generate", "--workflow", str(flow))


def test_limit_and_a_comfy_out_of_reach(
    catalog: Path,
    comfy: Any,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    coral.workflow(catalog)

    def unreachable(*_: Any, **__: Any) -> Path:
        raise wan.ComfyError("ComfyUI not reachable", fatal=True)

    monkeypatch.setattr(wan, "make_clip", unreachable)
    assert coral.run(catalog, "generate", "--limit", "1") == 2
    out = capsys.readouterr().out
    assert "stopped on xenia" in out
    assert "zoanthus" not in out  # beyond the limit


def test_a_species_can_have_its_own_strength() -> None:
    spec = {"strength": 0.9, "species_strength": {"xenia": {"day": 0.6}}}
    assert wan.clip_strength(spec, "xenia", "day") == 0.6
    assert wan.clip_strength(spec, "xenia", "close") == 0.9
    assert wan.clip_strength(spec, "zoanthus", "day") == 0.9
    assert wan.clip_strength({}) == 1.0
    # a clip of its own, under the species
    spec["clips"] = {"day": {"strength": 0.7}}
    assert wan.clip_strength(spec, "zoanthus", "day") == 0.7
    assert wan.clip_strength(spec, "xenia", "day") == 0.6
    assert wan.clip_strength(spec, "zoanthus", "close") == 0.9


def test_the_coral_day_clip_is_free_to_move() -> None:
    spec = wan.load_spec(wan.PROMPT_FILES["corals"])
    assert wan.clip_strength(spec, "xenia", "day") < 1.0
    assert wan.clip_strength(spec, "xenia", "close") == 1.0  # it must close


def test_an_accepted_coral_named_is_made_again(catalog: Path) -> None:
    """`done` is in the catalog: left alone, unless asked by `--only`."""
    assert "done" not in {p.name for p in wan.coral_targets(catalog)}
    assert [p.name for p in wan.coral_targets(catalog, ["done"])] == ["done"]
