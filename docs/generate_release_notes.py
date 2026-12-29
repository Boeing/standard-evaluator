"""Create the release notes page of the documentation from the GitHub releases.

The release notes are written on GitHub, when a release is created. This script
reads the published releases and writes them to ``docs/source/release_notes.md``,
so that the documentation shows the same text as GitHub.

A hand-written section can stay at the top of the page, for changes that are not
released yet. Put it between these two marker lines in ``release_notes.md``::

    <!-- unreleased:start -->
    ## Unreleased
    ...
    <!-- unreleased:end -->

The script keeps this section when it rewrites the file.

Usage::

    python docs/generate_release_notes.py
    python docs/generate_release_notes.py --repo Boeing/standard-evaluator
    python docs/generate_release_notes.py --input releases.json   # no network

Set the environment variable ``GITHUB_TOKEN`` to get a higher rate limit. The
releases of a public repository can be read without a token.
"""

import argparse
import json
import os
import re
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional

DEFAULT_REPO = "Boeing/standard-evaluator"
DEFAULT_OUTPUT = Path(__file__).parent / "source" / "release_notes.md"

UNRELEASED_START = "<!-- unreleased:start -->"
UNRELEASED_END = "<!-- unreleased:end -->"

HEADER = """# Release Notes

The release notes of Standard Evaluator. They are generated from the
[GitHub releases](https://github.com/{repo}/releases) when the documentation is built.
"""

_FENCE_RE = re.compile(r"^\s*(```|~~~)")
_HEADING_RE = re.compile(r"^(#{1,6})(\s+\S.*)$")


def fetch_releases(repo: str, token: Optional[str] = None) -> List[Dict]:
    """Read all published releases of a repository from the GitHub API.

    Args:
        repo: Repository in the form ``owner/name``.
        token: Optional GitHub token, for a higher rate limit.

    Returns:
        The releases as returned by the API, newest first.
    """
    releases: List[Dict] = []
    page = 1
    while True:
        url = f"https://api.github.com/repos/{repo}/releases?per_page=100&page={page}"
        request = urllib.request.Request(
            url,
            headers={
                "Accept": "application/vnd.github+json",
                "User-Agent": "standard-evaluator-docs",
            },
        )
        if token:
            request.add_header("Authorization", f"Bearer {token}")
        with urllib.request.urlopen(request, timeout=60) as response:
            batch = json.loads(response.read().decode("utf-8"))
        if not batch:
            break
        releases.extend(batch)
        page += 1
    return releases


def demote_headings(body: str, levels: int = 1) -> str:
    """Move the headings of a Markdown text down, outside of code blocks.

    A release is a second level heading of the page, so the headings in its
    text must be below that. A heading never goes deeper than level 6.

    Args:
        body: Markdown text.
        levels: How many levels to go down.

    Returns:
        The Markdown text with demoted headings.
    """
    lines = []
    in_fence = False
    for line in body.splitlines():
        if _FENCE_RE.match(line):
            in_fence = not in_fence
        match = None if in_fence else _HEADING_RE.match(line)
        if match:
            depth = min(len(match.group(1)) + levels, 6)
            line = "#" * depth + match.group(2)
        lines.append(line)
    return "\n".join(lines)


def render_release(release: Dict) -> str:
    """Render one release as a Markdown section.

    Args:
        release: A release in the format of the GitHub API.

    Returns:
        The Markdown section for the release, with a heading and its notes.
    """
    tag = release.get("tag_name", "")
    title = release.get("name") or tag
    if tag and tag not in title:
        title = f"{title} ({tag})"
    published = (release.get("published_at") or release.get("created_at") or "")[:10]
    suffix = f" - {published}" if published else ""
    prerelease = " (pre-release)" if release.get("prerelease") else ""

    parts = [f"## {title}{suffix}{prerelease}", ""]
    body = (release.get("body") or "").replace("\r\n", "\n").strip()
    if body:
        parts += [demote_headings(body), ""]
    else:
        parts += ["No release notes were written for this release.", ""]
    url = release.get("html_url")
    if url:
        parts += [f"[Release on GitHub]({url})", ""]
    return "\n".join(parts)


def extract_unreleased(text: str) -> Optional[str]:
    """Get the hand-written section between the unreleased markers.

    Args:
        text: Content of an existing release notes file.

    Returns:
        The section including both marker lines, or None if there is none.
    """
    start = text.find(UNRELEASED_START)
    end = text.find(UNRELEASED_END)
    if start == -1 or end == -1 or end < start:
        return None
    return text[start : end + len(UNRELEASED_END)]


def render_release_notes(
    releases: List[Dict], repo: str = DEFAULT_REPO, unreleased: Optional[str] = None
) -> str:
    """Render the full release notes page.

    Drafts are left out. The releases keep the order of the list.

    Args:
        releases: Releases as returned by the GitHub API.
        repo: Repository in the form ``owner/name``, used for the links.
        unreleased: Optional hand-written section for the top of the page.

    Returns:
        The Markdown text of the page.
    """
    parts = [HEADER.format(repo=repo)]
    if unreleased:
        parts.append(unreleased + "\n")
    for release in releases:
        if release.get("draft"):
            continue
        parts.append(render_release(release))
    return "\n".join(parts).rstrip() + "\n"


def main(argv: Optional[List[str]] = None) -> int:
    """Write the release notes page from the GitHub releases.

    Args:
        argv: Command line arguments. If None, ``sys.argv`` is used.

    Returns:
        The exit code, 0 on success.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY", DEFAULT_REPO))
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--input",
        type=Path,
        help="Read the releases from a JSON file, in the format of the GitHub API, "
        "instead of from GitHub.",
    )
    args = parser.parse_args(argv)

    if args.input:
        releases = json.loads(args.input.read_text(encoding="utf-8"))
    else:
        releases = fetch_releases(args.repo, os.environ.get("GITHUB_TOKEN"))

    unreleased = None
    if args.output.exists():
        unreleased = extract_unreleased(args.output.read_text(encoding="utf-8"))

    text = render_release_notes(releases, repo=args.repo, unreleased=unreleased)
    args.output.write_text(text, encoding="utf-8")
    print(f"Wrote {len(releases)} releases to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
