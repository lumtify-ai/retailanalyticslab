# data

Builds the English Lumoda dataset.

The Turkish generator (`perakende-veri`, Lumoda v4) is installed from the Turkish
repository at a pinned commit (see `pyproject.toml`); it is never copied here. This
package runs it, then renames tables, columns and category values using
`../glossary/`. Numbers are not touched, and the tests prove it.

```powershell
python -m venv ..\.venv
..\.venv\Scripts\python -m pip install -e ".[dev]"
```

| Module                        | What it does                                                     |
|-------------------------------|------------------------------------------------------------------|
| `retail_lab_data.build_tr`    | Runs the pinned generator and writes the Turkish tables, unchanged, to `output/tr/<layer>/*.parquet` |
| `retail_lab_data.relabel`     | Turkish tables → `output/en/<layer>/*.parquet` and `output/en/lumoda-v4.duckdb`, `-crm.duckdb`, `-logistics.duckdb` |
| `retail_lab_data.glossary`    | Reads `../glossary/` and gives the English for a Turkish table, column or value |
| `retail_lab_data.sources`     | Reads tables from a Parquet folder or a `.duckdb` file             |

```powershell
..\.venv\Scripts\python -m retail_lab_data.build_tr          # retail layer: ~8 min, ~5 GB RAM
..\.venv\Scripts\python -m retail_lab_data.build_tr --crm    # both layers: ~30 min, ~22 GB RAM
..\.venv\Scripts\python -m retail_lab_data.relabel           # retail: ~1 min
..\.venv\Scripts\python -m retail_lab_data.relabel --layer crm
..\.venv\Scripts\python -m retail_lab_data.relabel --layer logistics --source C:\Claude\perakendeanalitigi\veri\cikti\v4_lojistik\parquet
..\.venv\Scripts\python -m pytest -q                         # ~6 min retail; ~1 h with CRM and reference
```

The logistics layer (C: warehouse, picking, routes, network, returns; 27 tables) is
built by the Turkish generator from the published retail and CRM files
(`python -m perakende_veri.lojistik.uret` in the Turkish `veri/`, about two hours) and
relabelled here from that build. `build_tr` does not build it. Its ids are partly built
on other ids (`M-T000123` → `S-D000123`, a store's pick order for a delivery); those are
the `join` rows of `codes.tsv`.

## Tests

- `tests/test_glossary.py`: the glossary is one-to-one, matches the pinned
  generator's schema and constants, and translates every string value found in the
  Turkish output.
- `tests/test_relabel.py`: for every table, the English output has the same rows, the
  same columns under their glossary names and the same types; every non-string column
  is identical row by row; every string column equals the glossary's English for the
  Turkish value, row by row; the English DuckDB holds what the Parquet files hold.

The CRM layer needs the generator's review library (`yorum_kutuphanesi.jsonl`). The
generator's packaging declares no package data, so the pinned pip install leaves it out;
`build_tr --crm` then reads it from the Turkish repository at the pinned commit
(`--turkish-repo`, default `C:/Claude/perakendeanalitigi`) and checks its SHA-256.

Environment variables (paths separated by `;` on Windows):

| Variable              | Meaning                                                            |
|-----------------------|--------------------------------------------------------------------|
| `LUMODA_TR_SOURCES`   | Turkish sources `test_glossary.py` scans instead of `output/tr/`    |
| `LUMODA_TR_RETAIL`, `LUMODA_TR_CRM` | Turkish source `test_relabel.py` compares a layer against instead of `output/tr/<layer>` |
| `LUMODA_TR_REFERENCE` | The Turkish site's published dataset (`.duckdb` or Parquet folder); `test_relabel.py` then checks this repo's Turkish build equals it, row for row |

Without output, the output tests are skipped and say so.
