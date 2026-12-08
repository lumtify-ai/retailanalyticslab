# Retail Analytics Lab — working rules

This repository is the English edition of perakendeanalitigi.com, published at
retailanalyticslab.com. Everything is translated: articles, code, identifiers, data
(table, column and category names), people, terms and URLs.

Read `docs/STATUS.md` first in every session; `docs/PLAN.md` holds the phases and the
open decisions. Then run `npm run port-status` in `site/` and tell the owner what the
Turkish edition has that this one does not yet.

## Language

- The owner writes to you in Turkish. Answer in Turkish.
- Everything committed here is English: prose, code, identifiers, comments, commit
  messages, docs. No Turkish identifiers survive a port.
- Write English as an English-speaking retail analyst would, not as a translation.
  Prefer the term a UK/US merchandise planner uses (see `glossary/terms.tsv`).

## Source of truth

- The Turkish repo (`C:\Claude\perakendeanalitigi`, github.com/lumtify-ai/perakendeanalitigi)
  stays the source for the synthetic data generator (`veri/`, Lumoda v4). This repo does
  **not** fork the generator: `data/` installs it pinned to a commit and relabels its
  output through `glossary/`.
- The case code (`vakalar/`) and the articles are ported here and then live here.
- Every number in an English article comes from the Turkish edition's full run of the
  same case (its report, e.g. `rapor.txt`), and a test checks each article number
  against that report. A Turkish article figure the report does not back is stale: the
  report wins, and the difference is recorded in `docs/STATUS.md`.
- The ported code is shown equal to the Turkish code by a parity test on a toy or SMALL
  world: same numbers, exactly, after translating names through the glossary. A full
  English run is optional (owner's decision, 2026-12-04: full runs cost hours per
  series). Relabelling never changes a number. If a parity test disagrees, stop and
  find out why before writing a sentence.

## Glossary

- `glossary/columns.tsv`: Turkish table/column → English name, with the description
  already published on Kaggle.
- `glossary/terms.tsv`: Turkish glossary term → English term and slug.
- `glossary/names.tsv`: cast and brand names.
- A name is decided once, in the glossary, and used everywhere. Do not invent an English
  name inside an article or a module; add it to the glossary first.

## Workflow

- Decide routine things yourself and record them in `docs/STATUS.md`. Ask the owner
  only about merging, pushing, publishing, and the decisions listed as open in
  `docs/PLAN.md`.
- Commit only when asked; branch before feature work.
