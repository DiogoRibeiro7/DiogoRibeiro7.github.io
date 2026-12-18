"""Stage original, explicitly selected Medium export articles for Jekyll.

Run without --write to validate the batch without modifying the repository.
The export remains local; only selected article files are written.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime
from html import escape, unescape
from html.parser import HTMLParser
import json
from pathlib import Path, PurePosixPath
import re
import struct
import sys
from urllib.parse import urlsplit
from zipfile import ZIP_DEFLATED, ZIP_STORED, BadZipFile, ZipFile, ZipInfo
import zlib


MAX_ARTICLE_BYTES = 16 * 1024 * 1024
SEMANTIC_TAGS = frozenset(
    "section div span p h1 h2 h3 h4 h5 h6 a strong b em i u s del "
    "sup sub pre code blockquote ol ul li figure figcaption img hr br "
    "table caption thead tbody tfoot tr th td dl dt dd mark kbd samp".split()
)
VOID_TAGS = frozenset({"img", "hr", "br"})


@dataclass(frozen=True)
class Candidate:
    """Reviewed article identity and destination."""

    story_id: str
    title: str
    date: str
    slug: str


BATCH_01 = (
    Candidate("5d89a40d423", "Apache Flink", "2023-04-04", "apache_flink"),
    Candidate(
        "5f407ca1aef1",
        "Streamline Documentation Generation with Sphinx for Python Projects",
        "2023-07-01",
        "sphinx_documentation_generation",
    ),
    Candidate(
        "d48b7cfc70ac",
        "Streamline Your Development Workflow with GitHub Actions",
        "2023-07-01",
        "github_actions_development_workflow",
    ),
)


def words(source: str) -> list[str]:
    """Normalize text for conservative duplicate screening."""
    return re.findall(r"\w+", unescape(source).casefold())


def shingles(source: str) -> set[tuple[str, ...]]:
    tokens = words(source)
    return {tuple(tokens[i:i + 8]) for i in range(len(tokens) - 7)}


def safe_url(value: str, *, image: bool = False) -> str:
    """Preserve web links but reject executable and ambiguous URLs."""
    if any(ord(char) < 32 or ord(char) == 127 for char in value):
        raise ValueError("Control character in URL")
    if not image and value.startswith("#"):
        return value
    parsed = urlsplit(value)
    schemes = {"https"} if image else {"http", "https"}
    if parsed.scheme not in schemes or not parsed.hostname or parsed.username:
        raise ValueError("Unsupported URL in article")
    return value


class ExportParser(HTMLParser):
    """Extract metadata and semantic HTML, rejecting unsupported body markup."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.title_parts: list[str] = []
        self.in_title = False
        self.date = ""
        self.canonical = ""
        self.started = False
        self.finished = False
        self.stack: list[str] = []
        self.body: list[str] = []
        self.text: list[str] = []
        self.images = 0

    def handle_starttag(
        self, tag: str, attrs: list[tuple[str, str | None]]
    ) -> None:
        values = {key: value or "" for key, value in attrs}
        classes = values.get("class", "").split()
        if not self.started or self.finished:
            if tag == "h1" and not self.started and "p-name" in classes:
                self.in_title = True
            if tag == "time" and "dt-published" in classes:
                self.date = values.get("datetime", "")
            if tag == "a" and "p-canonical" in classes:
                self.canonical = values.get("href", "")
            if self.finished or tag != "section" or values.get("data-field") != "body":
                return
            self.started = True
        if self.finished:
            return
        if tag in {"footer", "article", "body", "html"}:
            if tag != "footer" or self.stack:
                raise ValueError("Unexpected article boundary")
            self.finished = True
            return
        if tag not in SEMANTIC_TAGS:
            raise ValueError(f"Unsupported article element: {tag}")
        # Keep semantic attributes only; never carry styles, tracking or events.
        allowed = {"id", "title"}
        if tag == "a":
            allowed.add("href")
        if tag == "img":
            allowed.update({"src", "alt", "width", "height"})
            if not values.get("src"):
                raise ValueError("Image without source")
            self.images += 1
        if tag in {"td", "th"}:
            allowed.update({"colspan", "rowspan"})
        if tag == "ol":
            allowed.add("start")
        if tag == "code" and re.fullmatch(r"language-[\w+-]+", values.get("class", "")):
            allowed.add("class")
        rendered = []
        for key in sorted(allowed & values.keys()):
            value = values[key]
            if key in {"href", "src"}:
                value = safe_url(value, image=key == "src")
            rendered.append(f' {key}="{escape(value, quote=True)}"')
        self.body.append(f"<{tag}{''.join(rendered)}>")
        if tag not in VOID_TAGS:
            self.stack.append(tag)

    def handle_startendtag(
        self, tag: str, attrs: list[tuple[str, str | None]]
    ) -> None:
        self.handle_starttag(tag, attrs)
        if tag not in VOID_TAGS:
            self.handle_endtag(tag)

    def handle_endtag(self, tag: str) -> None:
        if not self.started or self.finished:
            if tag == "h1" and not self.started:
                self.in_title = False
            return
        if self.finished or tag in VOID_TAGS:
            return
        if not self.stack or self.stack[-1] != tag:
            raise ValueError(f"Unbalanced article element: {tag}")
        self.stack.pop()
        self.body.append(f"</{tag}>")

    def handle_data(self, data: str) -> None:
        if self.in_title and not self.started:
            self.title_parts.append(data)
        if self.started and not self.finished:
            self.body.append(escape(data, quote=False))
            self.text.append(data)


def read_member(archive: ZipFile, info: ZipInfo) -> str:
    """Read one bounded ZIP member, including zeroed central-directory metadata."""
    if max(info.file_size, info.compress_size) > MAX_ARTICLE_BYTES:
        raise ValueError("Article exceeds size limit")
    if info.file_size or not info.compress_size:
        with archive.open(info) as member:
            data = member.read(MAX_ARTICLE_BYTES + 1)
    else:
        # Some Medium exports have zero central-directory size and CRC fields.
        # Read the local header and decompress only this selected member.
        if archive.fp is None or info.flag_bits & 1:
            raise ValueError("Unreadable ZIP member")
        archive.fp.seek(info.header_offset)
        header = archive.fp.read(30)
        if len(header) != 30 or header[:4] != b"PK\x03\x04":
            raise ValueError("Invalid local ZIP header")
        name_length, extra_length = struct.unpack_from("<HH", header, 26)
        archive.fp.seek(name_length + extra_length, 1)
        compressed = archive.fp.read(info.compress_size)
        if len(compressed) != info.compress_size:
            raise ValueError("Truncated ZIP member")
        if info.compress_type == ZIP_STORED:
            data = compressed
        elif info.compress_type == ZIP_DEFLATED:
            decoder = zlib.decompressobj(-15)
            data = decoder.decompress(compressed, MAX_ARTICLE_BYTES + 1)
            if not decoder.eof or decoder.unused_data or decoder.unconsumed_tail:
                raise ValueError("Incomplete or oversized deflate stream")
        else:
            raise ValueError("Unsupported ZIP compression")
    if not data or len(data) > MAX_ARTICLE_BYTES:
        raise ValueError("Empty or oversized article")
    return data.decode("utf-8-sig")


def parse_article(source: str, candidate: Candidate) -> ExportParser:
    parser = ExportParser()
    parser.feed(source)
    parser.close()
    if words(" ".join(parser.title_parts)) != words(candidate.title):
        raise ValueError("Title does not match the reviewed inventory")
    try:
        date = datetime.fromisoformat(parser.date.replace("Z", "+00:00")).date()
    except ValueError as exc:
        raise ValueError("Missing or invalid publication date") from exc
    if str(date) != candidate.date:
        raise ValueError("Publication date does not match inventory")
    canonical = urlsplit(safe_url(parser.canonical))
    hostname = canonical.hostname or ""
    if (
        canonical.scheme != "https"
        or not (hostname == "medium.com" or hostname.endswith(".medium.com"))
        or not (
            canonical.path.rstrip("/").endswith("-" + candidate.story_id)
            or canonical.path.rstrip("/") == "/p/" + candidate.story_id
        )
        or canonical.query
        or canonical.fragment
        or any(char.isspace() or char in "<>`" for char in parser.canonical)
    ):
        raise ValueError("Canonical URL does not match Medium story ID")
    if not parser.started or not parser.finished or parser.stack:
        raise ValueError("Missing or incomplete article body")
    if len(words(" ".join(parser.text))) < 300:
        raise ValueError("Article body too short; review the original source")
    if re.search(r"{%-?\s*endraw\b", "".join(parser.body), re.IGNORECASE):
        raise ValueError("Article contains a Liquid raw-block terminator")
    return parser


def render(candidate: Candidate, parsed: ExportParser) -> str:
    """Keep the original publication date and semantic HTML in a Jekyll post."""
    metadata = {
        "title": candidate.title,
        "date": candidate.date,
        "categories": ["Programming"],
        "permalink": f"/programming/{candidate.slug}/",
        "medium_story_id": candidate.story_id,
        "medium_url": parsed.canonical,
    }
    frontmatter = "\n".join(f"{key}: {json.dumps(value, ensure_ascii=False)}"
                            for key, value in metadata.items())
    body = "".join(parsed.body)
    return (
        f"---\n{frontmatter}\n---\n\n"
        f"Originally published on [Medium](<{parsed.canonical}>).\n\n"
        "{% raw %}\n" + body + "\n{% endraw %}\n"
    )


def stage(archive_path: Path, root: Path, *, write: bool = False) -> None:
    """Preflight the entire reviewed batch before allowing any writes."""
    posts = root / "_posts"
    if not posts.is_dir():
        raise ValueError("Not a blog repository: _posts is missing")
    existing = [
        (path, path.read_text(encoding="utf-8"))
        for path in posts.rglob("*")
        if path.is_file() and path.suffix.lower() in {".md", ".markdown", ".html"}
    ]
    planned: list[tuple[Path, str, int]] = []
    with ZipFile(archive_path) as archive:
        for candidate in BATCH_01:
            matches = [
                info for info in archive.infolist()
                if "posts" in PurePosixPath(info.filename).parts[:-1]
                and not info.is_dir()
                and not PurePosixPath(info.filename).name.lower().startswith("draft")
                and re.search(r"[-_]" + candidate.story_id + r"\.html$", info.filename)
            ]
            if len(matches) != 1:
                raise ValueError(f"Expected one published source for {candidate.story_id}")
            parsed = parse_article(read_member(archive, matches[0]), candidate)
            path = posts / "programming" / f"{candidate.date}-{candidate.slug}.md"
            if path.exists():
                raise ValueError(f"Destination already exists: {path.name}")
            candidate_shingles = shingles(" ".join(parsed.text))
            for old_path, content in existing:
                title = re.search(r"(?m)^title:\s*(.+)$", content)
                if candidate.story_id in content or (
                    title and words(title.group(1).strip("\x22\x27")) == words(candidate.title)
                ):
                    raise ValueError(f"Possible duplicate: {old_path.name}")
                old_shingles = shingles(re.sub(r"<[^>]*>", " ", content))
                overlap = len(candidate_shingles & old_shingles)
                if overlap >= max(20, 0.1 * min(len(candidate_shingles), len(old_shingles))):
                    raise ValueError(f"Possible body duplicate: {old_path.name}")
            generated = render(candidate, parsed)
            planned.append((path, generated, parsed.images))
            existing.append((path, generated))
    for path, content, images in planned:
        if write:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("x", encoding="utf-8") as destination:
                destination.write(content)
        print(f"{'STAGED' if write else 'READY'} {path.relative_to(root)} "
              f"({images} external images to review)")
    if not write:
        print("Dry run: no files written.")


def main() -> int:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive", type=Path, help="Local Medium export ZIP")
    cli.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    cli.add_argument("--write", action="store_true", help="Stage the reviewed batch")
    args = cli.parse_args()
    try:
        stage(args.archive, args.root, write=args.write)
    except (ValueError, OSError, BadZipFile, zlib.error, NotImplementedError) as exc:
        print(f"Import blocked: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
