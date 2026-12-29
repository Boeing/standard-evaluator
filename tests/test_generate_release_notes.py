"""Tests for docs/generate_release_notes.py. They do not use the network."""

import importlib.util
import json
from pathlib import Path

import pytest

DOCS = Path(__file__).resolve().parents[1] / "docs"
SCRIPT = DOCS / "generate_release_notes.py"


@pytest.fixture(scope="module")
def generator():
    spec = importlib.util.spec_from_file_location("generate_release_notes", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


RELEASES = [
    {
        "tag_name": "v0.4.0",
        "name": "Version 0.4.0",
        "published_at": "2026-12-01T10:00:00Z",
        "html_url": "https://github.com/Boeing/standard-evaluator/releases/tag/v0.4.0",
        "body": "## What's Changed\r\n* Added a thing by @someone in #12\r\n\r\n### Details\r\nText",
        "draft": False,
        "prerelease": False,
    },
    {
        "tag_name": "v0.3.9",
        "name": "",
        "published_at": "2026-10-05T10:00:00Z",
        "html_url": "https://github.com/Boeing/standard-evaluator/releases/tag/v0.3.9",
        "body": "",
        "draft": False,
        "prerelease": True,
    },
    {"tag_name": "v0.5.0", "name": "Draft", "body": "not published", "draft": True},
]


class TestDemoteHeadings:
    def test_headings_move_down_one_level(self, generator):
        assert generator.demote_headings("# A\n## B\ntext") == "## A\n### B\ntext"

    def test_depth_is_limited_to_six(self, generator):
        assert generator.demote_headings("###### deep") == "###### deep"

    def test_code_blocks_are_not_changed(self, generator):
        text = "## Title\n```python\n# a comment\n```\n# Next"
        assert generator.demote_headings(text) == "### Title\n```python\n# a comment\n```\n## Next"

    def test_hash_without_a_space_is_not_a_heading(self, generator):
        assert generator.demote_headings("#hashtag") == "#hashtag"


class TestRenderRelease:
    def test_title_date_and_body(self, generator):
        text = generator.render_release(RELEASES[0])
        assert text.startswith("## Version 0.4.0 (v0.4.0) - 2026-12-01")
        assert "### What's Changed" in text
        assert "#### Details" in text
        assert "\r" not in text
        assert "[Release on GitHub](https://github.com/Boeing/standard-evaluator/releases/tag/v0.4.0)" in text

    def test_title_falls_back_to_the_tag(self, generator):
        text = generator.render_release(RELEASES[1])
        assert text.startswith("## v0.3.9 - 2026-10-05 (pre-release)")

    def test_empty_body_gets_a_note(self, generator):
        assert "No release notes were written" in generator.render_release(RELEASES[1])

    def test_tag_is_not_repeated_when_it_is_in_the_name(self, generator):
        release = dict(RELEASES[0], name="v0.4.0 - big release")
        assert generator.render_release(release).startswith("## v0.4.0 - big release - ")


class TestRenderReleaseNotes:
    def test_drafts_are_left_out_and_order_is_kept(self, generator):
        text = generator.render_release_notes(RELEASES)
        assert "v0.5.0" not in text
        assert text.index("v0.4.0") < text.index("v0.3.9")
        assert text.startswith("# Release Notes")

    def test_unreleased_section_comes_first(self, generator):
        block = f"{generator.UNRELEASED_START}\n## Unreleased\n- new\n{generator.UNRELEASED_END}"
        text = generator.render_release_notes(RELEASES, unreleased=block)
        assert text.index("## Unreleased") < text.index("v0.4.0")

    def test_no_releases(self, generator):
        text = generator.render_release_notes([])
        assert text.startswith("# Release Notes")
        assert text.endswith("\n")


class TestExtractUnreleased:
    def test_extracts_the_marked_block(self, generator):
        text = f"before\n{generator.UNRELEASED_START}\nnew\n{generator.UNRELEASED_END}\nafter"
        block = generator.extract_unreleased(text)
        assert block.startswith(generator.UNRELEASED_START)
        assert block.endswith(generator.UNRELEASED_END)
        assert "new" in block and "before" not in block and "after" not in block

    @pytest.mark.parametrize(
        "text",
        ["", "no markers", "<!-- unreleased:start --> only a start", "<!-- unreleased:end --> then <!-- unreleased:start -->"],
    )
    def test_returns_none_without_a_complete_block(self, generator, text):
        assert generator.extract_unreleased(text) is None


class TestMain:
    def test_writes_file_and_keeps_unreleased_section(self, generator, tmp_path):
        source = tmp_path / "releases.json"
        source.write_text(json.dumps(RELEASES), encoding="utf-8")
        output = tmp_path / "release_notes.md"
        output.write_text(
            f"old\n{generator.UNRELEASED_START}\n## Unreleased\n- keep me\n{generator.UNRELEASED_END}\n",
            encoding="utf-8",
        )

        assert generator.main(["--input", str(source), "--output", str(output)]) == 0

        text = output.read_text(encoding="utf-8")
        assert "- keep me" in text
        assert "## Version 0.4.0 (v0.4.0)" in text
        assert text.index("keep me") < text.index("Version 0.4.0")
        assert "old\n" not in text

    def test_running_twice_gives_the_same_file(self, generator, tmp_path):
        source = tmp_path / "releases.json"
        source.write_text(json.dumps(RELEASES), encoding="utf-8")
        output = tmp_path / "release_notes.md"
        generator.main(["--input", str(source), "--output", str(output)])
        first = output.read_text(encoding="utf-8")
        generator.main(["--input", str(source), "--output", str(output)])
        assert output.read_text(encoding="utf-8") == first

    def test_creates_the_file_without_an_existing_one(self, generator, tmp_path):
        source = tmp_path / "releases.json"
        source.write_text("[]", encoding="utf-8")
        output = tmp_path / "new.md"
        generator.main(["--input", str(source), "--output", str(output)])
        assert output.read_text(encoding="utf-8").startswith("# Release Notes")


def test_committed_release_notes_have_an_unreleased_block(generator):
    text = (DOCS / "source" / "release_notes.md").read_text(encoding="utf-8")
    block = generator.extract_unreleased(text)
    assert block is not None
    assert "## Unreleased" in block
