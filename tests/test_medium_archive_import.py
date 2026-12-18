"""Regression cases for the local-only Medium archive importer."""

from pathlib import Path
import struct
import sys
from zipfile import ZIP_DEFLATED, ZipFile

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from import_medium_archive import BATCH_01, Candidate, parse_article, stage


def article(candidate: Candidate) -> str:
    """Synthetic export with metadata in the footer and two body sections."""
    prose = " ".join(f"{candidate.slug}word{i}" for i in range(350))
    return f"""<!DOCTYPE html><html><body><article>
<header><h1 class="p-name">{candidate.title}</h1></header>
<section data-field="body"><section><p>{prose}</p>
<figure><img src="https://example.com/image.png" alt="Example">
<figcaption>Original caption</figcaption></figure>
<pre><code>if x &lt; 2:
    print("{{{{ x }}}}")</code></pre></section></section>
<section><hr><h2>Second section</h2><p>Original ending.</p></section>
<footer><time class="dt-published" datetime="{candidate.date}T12:00:00Z">Date</time>
<a href="https://medium.com/@author/story-{candidate.story_id}" class="p-canonical">Original</a></footer>
</article></body></html>"""


def make_export(tmp_path: Path, *, count: int = 3, corrupt: bool = False) -> Path:
    archive = tmp_path / "export.zip"
    with ZipFile(archive, "w", compression=ZIP_DEFLATED) as output:
        for i, candidate in enumerate(BATCH_01[:count]):
            content = article(candidate)
            if corrupt and i == 1:
                content = content.replace(candidate.date, "2024-01-01")
            output.writestr(f"posts/{candidate.date}_story_{candidate.story_id}.html", content)
        output.writestr(f"posts/draft_secret_{BATCH_01[0].story_id}.html", "PRIVATE")
        output.writestr("account/security.html", "PRIVATE")
    return archive


def test_preflight_then_write(tmp_path: Path) -> None:
    posts = tmp_path / "_posts"
    posts.mkdir()
    archive = make_export(tmp_path)
    stage(archive, tmp_path)
    assert not list(posts.rglob("*.md"))
    stage(archive, tmp_path, write=True)
    files = list(posts.rglob("*.md"))
    assert len(files) == 3
    for path in files:
        text = path.read_text()
        assert "Original ending." in text
        assert "Original caption" in text
        assert "if x &lt; 2:" in text
        assert "{{ x }}" in text
        assert "{% raw %}" in text
        assert "PRIVATE" not in text
    with pytest.raises(ValueError, match="already exists|duplicate"):
        stage(archive, tmp_path, write=True)


@pytest.mark.parametrize("count,corrupt", [(2, False), (3, True)])
def test_bad_batch_writes_nothing(tmp_path: Path, count: int, corrupt: bool) -> None:
    posts = tmp_path / "_posts"
    posts.mkdir()
    with pytest.raises(ValueError):
        stage(make_export(tmp_path, count=count, corrupt=corrupt), tmp_path, write=True)
    assert not list(posts.rglob("*.md"))


def test_body_duplicate(tmp_path: Path) -> None:
    posts = tmp_path / "_posts"
    posts.mkdir()
    existing = posts / "unrelated-title.md"
    existing.write_text(" ".join(f"{BATCH_01[0].slug}word{i}" for i in range(350)))
    with pytest.raises(ValueError, match="body duplicate"):
        stage(make_export(tmp_path), tmp_path, write=True)
    assert list(posts.rglob("*.md")) == [existing]


@pytest.mark.parametrize("replacement", [
    '<script>alert(1)</script>',
    '<img src="javascript:alert(1)">',
    '<p>{% endraw %}</p>',
    '<iframe src="https://example.com"></iframe>',
])
def test_unsupported_content_is_blocked(replacement: str) -> None:
    candidate = BATCH_01[0]
    with pytest.raises(ValueError):
        parse_article(article(candidate).replace("<p>Original ending.</p>", replacement), candidate)


def test_zeroed_zip_metadata(tmp_path: Path) -> None:
    (tmp_path / "_posts").mkdir()
    archive = make_export(tmp_path)
    raw = bytearray(archive.read_bytes())
    # Reproduce the central-directory issue in the author's December export.
    pos = raw.index(b"PK\x01\x02")
    while raw[pos:pos + 4] == b"PK\x01\x02":
        name, extra, comment = struct.unpack_from("<HHH", raw, pos + 28)
        struct.pack_into("<I", raw, pos + 16, 0)  # CRC
        struct.pack_into("<I", raw, pos + 24, 0)  # uncompressed size
        pos += 46 + name + extra + comment
    archive.write_bytes(raw)
    stage(archive, tmp_path, write=True)
    assert len(list((tmp_path / "_posts").rglob("*.md"))) == 3
