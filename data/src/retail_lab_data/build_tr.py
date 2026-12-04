"""Build the Turkish Lumoda v4 tables with the pinned generator, unchanged.

    python -m retail_lab_data.build_tr            # retail layer (A), ~5 min, ~5 GB
    python -m retail_lab_data.build_tr --crm      # CRM layer (B) too, ~20 GB more

Writes one Parquet file per table to data/output/tr/<layer>/. These are the
Turkish tables exactly as the generator publishes them; the English dataset is
made from them by relabelling through glossary/.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd

OUTPUT_DIR = Path(__file__).resolve().parents[2] / "output" / "tr"


def write_tables(tables: dict[str, pd.DataFrame], target: Path) -> None:
    target.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_parquet(target / f"{name}.parquet", index=False)
        print(f"{name:22s} {len(df):>12,} rows")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--crm", action="store_true", help="also build the CRM layer")
    parser.add_argument("--out", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args(argv)

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    from perakende_veri.v4.magaza import Olcek
    from perakende_veri.v4.uret import tablolari_uret

    t0 = time.perf_counter()
    if args.crm:
        from perakende_veri.v4.crm.girdi import girdi_hamdan
        from perakende_veri.v4.crm.uret import uret_girdiden

        # Same path as the generator's own crm.girdi.girdi_kur, keeping the A tables.
        tables, world, raw = tablolari_uret(Olcek.TAM, donus_ham=True)
        write_tables(tables, args.out / "retail")
        del tables
        crm, _ = uret_girdiden(girdi_hamdan(world, raw))
        write_tables(crm, args.out / "crm")
    else:
        write_tables(tablolari_uret(Olcek.TAM), args.out / "retail")
    print(f"{time.perf_counter() - t0:.0f} s, output in {args.out}")


if __name__ == "__main__":
    main()
