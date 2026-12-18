# Medium archive migration

## Scope

Import previously published, older articles from the author's Medium archive, preserving their original publication dates, attribution, figures, equations and code. Do not import recent research manuscripts or unpublished drafts. Changes enter `develop` through pull requests; production remains on `master`.

## Batch 01 — source acquisition pending

The publication inventory reconciled from the author's Medium export in December 2026 records the following articles. A filename/title comparison against the current blog found no close match; a full-text duplicate check is still required.

| Original date | Article | Medium story | Proposed post |
| --- | --- | --- | --- |
| 2023-04-04 | Apache Flink | [Original](https://medium.com/@diogo-ribeiro-1975/apache-flink-5d89a40d423) | `_posts/programming/2023-04-04-apache_flink.md` |
| 2023-07-01 | Streamline Documentation Generation with Sphinx for Python Projects | [Original](https://medium.com/@diogo-ribeiro-1975/streamline-documentation-generation-with-sphinx-for-python-projects-5f407ca1aef1) | `_posts/programming/2023-07-01-sphinx_documentation_generation.md` |
| 2023-07-01 | Streamline Your Development Workflow with GitHub Actions | [Original](https://medium.com/@diogo-ribeiro-1975/streamline-your-development-workflow-with-github-actions-d48b7cfc70ac) | `_posts/programming/2023-07-01-github_actions_development_workflow.md` |

No article is imported yet: the publication inventory contains metadata, not the article bodies. Acquire the original Medium export HTML and associated assets before proceeding. Never publish placeholder text or private export data.

## Run the importer

Use the original export ZIP on your machine, outside this repository. Do not commit the ZIP or extract its private account files into the blog.

After merging the importer into `develop`, create a separate content branch:

```bash
git switch develop
git pull --ff-only
git switch -c content/medium-archive-batch-01-posts
python scripts/import_medium_archive.py /path/to/medium-export.zip
```

The default run only validates. It requires the three reviewed story IDs, checks titles and dates, rejects drafts and unsupported body elements, and screens the existing posts for exact identity/title or overlapping eight-word sequences. The screen is heuristic and does not replace editorial review. The entire batch is preflighted before any writes.

If the dry run succeeds:

```bash
python scripts/import_medium_archive.py /path/to/medium-export.zip --write
git status --short
python -m pytest -q
```

The importer uses only Python's standard library. It preserves semantic article HTML inside a Jekyll Liquid raw block rather than rewriting the author's prose or code. Unsupported markup stops the batch for manual review. The importer retains external HTTPS image URLs and captions, but does not download assets. Review image availability, equations, code rendering, references and the site layout before opening a content PR. Move assets into the site's asset directory as appropriate and verify all links. Do not publish from this intermediate output without the acceptance checks below.

Tests use synthetic export fixtures, including split body sections and ZIP central-directory size/CRC fields set to zero. A successful test run is not evidence that the actual three articles have been imported; the original export remains required.

## Acceptance checks

- Confirm story ID, publication date, complete source text and republication rights; skip drafts and duplicate editions.
- Preserve the original material, make only necessary formatting adaptations, and document any substantive corrections separately.
- Retain the original Medium URL in the attribution and choose a canonical URL deliberately; do not silently change existing URLs.
- Preserve headings, figures and code using semantic HTML or the site's Markdown conventions. Retain image captions and attribution; resolve image assets and links before publication.
- Follow [post organization](POST_ORGANIZATION.md), including the category directory and stable explicit permalink.
- Run the existing Jekyll build, internal link audit and Python tests on the development PR. Review the rendered content, especially math and code blocks.
- Promote the reviewed batch to `master` separately. No Medium deletions or account changes are required.
