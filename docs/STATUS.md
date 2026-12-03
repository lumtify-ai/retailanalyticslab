# Status — 2026-12-04

## Where we are

Repository created (local only, no remote yet). Phase 0 has not started.

- `CLAUDE.md`, `README.md`, `docs/PLAN.md` written.
- `glossary/columns.tsv`: 24 tables and 188 columns from the Turkish Kaggle package
  (`veri/src/perakende_veri/kaggle/sutunlar.py`), each with its published English
  description. `table_en` and `column_en` are empty.
- `glossary/terms.tsv`: the 33 Turkish glossary terms; `term_en` seeded from each
  term's `ingilizce:` field (empty for replenishment and safety stock, which are
  English already). `slug_en` empty.
- `glossary/names.tsv`: five cast members; Lumoda kept as is.
- `data/pyproject.toml` pins the generator to Turkish origin/main
  632d0ca682b6686776c30212d6f377a514b5cc0f; checked with `pip install --dry-run` that it
  resolves from GitHub.

## Next

1. Owner answers the open decisions in `docs/PLAN.md`.
2. Fill the glossary (phase 0), then the relabelling layer and its equality tests
   (phase 1).
3. Create the GitHub remote once the owner approves the name and visibility.

## Decisions log

- 2026-12-04: separate repository rather than an `/en/` section of the Turkish site,
  because code, identifiers and data are translated too; the generator stays single
  source in the Turkish repo and is consumed pinned.
