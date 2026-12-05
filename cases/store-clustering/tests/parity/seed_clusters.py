r"""Seeds `clusters.json` from the Turkish `kumeler.json` (in git in the Turkish repository) until the English run
writes its own.

    cd cases\store-clustering
    ..\..\.venv\Scripts\python -m tests.parity.seed_clusters [C:\Claude\perakendeanalitigi\vakalar\kumeleme\kumeler.json]

The decision day's mappings (K1–K4, the recommendation's clusters, the new stores' assignment, the hidden
segment) are the Turkish run's, relabelled through the glossary (`translate.clusters_from_turkish`); the
partition identities are recomputed from the English labels. The code digest and the feature identity say
they were relabelled: the report refuses this file (it is not produced from an English `result.json`) until
`python -m store_clustering.game` rewrites it, and `tests/test_parity.py::test_clusters_json_equals_the_turkish`
then proves the English run's file equal to this one (digests aside). Initial Allocation's path 0 reads it.
"""

import sys
from pathlib import Path

from store_clustering import game
from tests.parity.translate import clusters_from_turkish

TURKISH = Path(r"C:\Claude\perakendeanalitigi\vakalar\kumeleme\kumeler.json")


def main(argv: list[str]) -> None:
    source = Path(argv[0]) if argv else TURKISH
    en = clusters_from_turkish(source)
    game.CLUSTERS.write_text(game.text(en), encoding="utf-8", newline="\n")
    print(f"written: {game.CLUSTERS} (from {source})")


if __name__ == "__main__":
    main(sys.argv[1:])
