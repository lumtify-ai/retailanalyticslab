"""Build the Turkish Lumoda v4 tables with the pinned generator, unchanged.

    python -m retail_lab_data.build_tr            # retail layer (A), ~5 min, ~5 GB
    python -m retail_lab_data.build_tr --crm      # CRM layer (B) too, ~20 GB more

The CRM layer reads the generator's review library, `perakende_veri/v4/crm/
yorum_kutuphanesi.jsonl`. The generator's packaging declares no package data, so a
pip install from git (how this repo pins it) leaves that file out. When it is
missing, `--crm` takes it from the Turkish repository at the pinned commit
(`--turkish-repo`, `git show <commit>:<path>`) and checks its SHA-256 before use.

Writes one Parquet file per table to data/output/tr/<layer>/. These are the
Turkish tables exactly as the generator publishes them; the English dataset is
made from them by relabelling through glossary/.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
import time
from importlib import metadata
from pathlib import Path

import pandas as pd

OUTPUT_DIR = Path(__file__).resolve().parents[2] / "output" / "tr"
TURKISH_REPO = Path("C:/Claude/perakendeanalitigi")
REVIEW_LIBRARY = "veri/src/perakende_veri/v4/crm/yorum_kutuphanesi.jsonl"
# SHA-256 of the review library (2,469,653 bytes), unchanged from 632d0ca to 4514351.
REVIEW_LIBRARY_SHA256 = "8f54d144c5a50065cb809addb20f2b55b21f34e7b66e67fb0e1f977052b6f217"


def pinned_commit() -> str:
    """The generator's commit as pip recorded it (direct_url.json)."""
    info = json.loads(metadata.distribution("perakende-veri").read_text("direct_url.json") or "{}")
    commit = info.get("vcs_info", {}).get("commit_id")
    if not commit:
        raise SystemExit("perakende-veri is not installed from a pinned git commit")
    return commit


def review_library(turkish_repo: Path) -> Path:
    """Path of the review library: the installed one, else the pinned commit's copy."""
    from perakende_veri.v4.crm import yorum

    if Path(yorum.KUTUPHANE_YOLU).exists():
        return Path(yorum.KUTUPHANE_YOLU)
    commit = pinned_commit()
    data = subprocess.run(["git", "-C", str(turkish_repo), "show", f"{commit}:{REVIEW_LIBRARY}"],
                          check=True, capture_output=True).stdout
    digest = hashlib.sha256(data).hexdigest()
    if digest != REVIEW_LIBRARY_SHA256:
        raise SystemExit(f"review library at {commit[:7]} has SHA-256 {digest}, expected {REVIEW_LIBRARY_SHA256}")
    target = Path(tempfile.gettempdir()) / f"yorum_kutuphanesi-{commit[:12]}.jsonl"
    target.write_bytes(data)
    print(f"review library: {REVIEW_LIBRARY} at {commit[:7]} (SHA-256 checked)")
    return target


def write_tables(tables: dict[str, pd.DataFrame], target: Path) -> None:
    target.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        df.to_parquet(target / f"{name}.parquet", index=False)
        print(f"{name:22s} {len(df):>12,} rows")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--crm", action="store_true", help="also build the CRM layer")
    parser.add_argument("--out", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--turkish-repo", type=Path, default=TURKISH_REPO,
                        help="Turkish repository, read only for the CRM review library (see above)")
    args = parser.parse_args(argv)

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    from perakende_veri.v4.magaza import Olcek
    from perakende_veri.v4.uret import tablolari_uret

    t0 = time.perf_counter()
    if args.crm:
        from perakende_veri.v4.crm import uret as crm_uret, yorum
        from perakende_veri.v4.crm.girdi import girdi_hamdan
        from perakende_veri.v4.crm.uret import uret_girdiden

        library = review_library(args.turkish_repo)   # before the hour-long retail build
        crm_uret.kutuphane_yukle = lambda: yorum.kutuphane_yukle(library)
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
