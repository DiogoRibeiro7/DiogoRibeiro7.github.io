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

## Acceptance checks

- Confirm story ID, publication date, complete source text and republication rights; skip drafts and duplicate editions.
- Preserve the original material, make only necessary formatting adaptations, and document any substantive corrections separately.
- Retain the original Medium URL in the attribution and choose a canonical URL deliberately; do not silently change existing URLs.
- Convert headings, figures and code to the site's Markdown conventions. Retain image captions and attribution; resolve image assets and links before publication.
- Follow [post organization](POST_ORGANIZATION.md), including the category directory and stable explicit permalink.
- Run the existing Jekyll build, internal link audit and Python tests on the development PR. Review the rendered content, especially math and code blocks.
- Promote the reviewed batch to `master` separately. No Medium deletions or account changes are required.
