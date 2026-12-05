r"""The English side of the SMALL-world parity (`small_tr.py` is the Turkish side; the same blocks, settings and
SMALL world).

    cd cases\store-clustering
    ..\..\.venv\Scripts\python -m tests.parity.small_en output\parity\small\en\lumoda-v4.duckdb output\parity\small_en.json

~1 min, < 1 GB.
"""

import json
import sys
from pathlib import Path

SETTINGS = {"k_range": range(2, 6), "smallest": 2}
DEMO_K = (2, 3, 4, 5)        # the stability's 80% subsample of ~10 stores needs k < 8


def frame(X) -> dict:
    return {"index": [str(i) for i in X.index], "columns": [str(c) for c in X.columns],
            "values": X.to_numpy().tolist(), "filled": X.attrs.get("filled"),
            "dropped": X.attrs.get("dropped_sales")}


def main(db: str, out: str) -> None:
    from perakende_veri.v4.dunya import dunya_kur
    from perakende_veri.v4.magaza import Olcek

    from store_clustering import constants, game, learn, referee, source, story_run

    world = dunya_kur(Olcek.KUCUK)
    referee._world = lambda: world                    # the referee reads the SMALL world
    game.DEMO_K = DEMO_K                              # the demo's k fitted to the SMALL world
    decision = constants.DECISION_DAY
    con = source.connect(db)
    blocks = {}

    def block(name, f):
        try:
            blocks[name] = game._j(f())
        except Exception as e:                       # noqa: BLE001 — recorded, compared with the Turkish side
            blocks[name] = {"error": type(e).__name__}
        print(name, flush=True)

    try:
        g = game.inputs(con, decision)
        hidden_all = referee.hidden_segment()
        ids = list(g["scope"].loc[g["scope"]["clusterable"], "store_id"])
        hidden = hidden_all.loc[ids]
        o = learn.recommend(None, g["scope"], None, decision,
                            features={a: g["X"][a] for a in learn.RECOMMENDED_FAMILIES}, **SETTINGS)
        blocks["feature_tables"] = {a: game._j(frame(X)) for a, X in g["X"].items()}
        blocks["recommendation_table"] = game._j(game._rows(o.table))
        block("data", lambda: game.data_block(g, decision))
        block("rule", lambda: game.rule_block(g))
        block("features", lambda: game.feature_block(g["X"]))
        block("ml", lambda: game.ml_block(g, o, hidden))
        block("referee", lambda: game.referee_block(g, o, hidden))
        block("stability", lambda: game.stability_block(g, con, o, hidden))
    finally:
        con.close()
    block("new_store", lambda: game.new_store_block(g, o, hidden_all))
    block("ablation", lambda: game.ablation_block(g, o, hidden))

    def story():
        sg = {"scope": g["scope"], "features": g["X"]["S1"], "k1": g["k1"], "k2": g["k2"], "k3": g["k3"],
              "k4": g["k4"], "revenue": g["revenue"], "recommendation": o}
        h, without, hidden_s = story_run.run(sg)
        return story_run.record(sg, h, without, hidden_s)

    block("story", story)
    block("demo", lambda: game.demo_block(g, hidden))
    blocks["hidden_scope"] = game._j(game._labels(hidden_all.loc[list(g["scope"]["store_id"])]))
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(blocks, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"written: {path}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
