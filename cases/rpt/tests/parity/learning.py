"""Compares a path's English learning (`learning.pkl`) with the Turkish dump, exactly.

The dump comes from `tr_dump_learning.py` (run in the Turkish venv). Every frame is
translated (`translate.frame`) and compared value by value in the same row order; curves
share by share (the group keys in the same order); the uncertainty μ, σ, n; p_md option by
option; the model probabilities on the training rows and the logistic coefficients; the
decision-time multipliers (the shared library's names through
`cases/shared/tests/parity/translate.py`).
"""

import importlib.util
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from . import translate as T

_SHARED = Path(__file__).resolve().parents[3] / "shared" / "tests" / "parity" / "translate.py"
_spec = importlib.util.spec_from_file_location("shared_parity_translate", _SHARED)
S = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(S)

METHOD = {"ham": "raw", "duzeltilmis": "adjusted", "gercek": "true", "indirim": "markdown", "cikis": "exit"}
LABEL_COLUMNS = {"etiket_gercek": "label_true", "etiket_duz": "label_adjusted", "kar_gercek": "profit_true",
                 "kar_duz": "profit_adjusted", "tf_gercek": "full_price_true", "tf_duz": "full_price_adjusted"}
CHANNEL = {"magaza": "store", "online": "online"}


def _same_curve(e, c: dict, what: str) -> None:
    assert list(e.group) == [T.column(g) for g in c["grup"]], (what, e.group, c["grup"])
    assert e.method == METHOD[c["yontem"]] and e.target == METHOD[c["hedef"]], what
    assert list(e.seasons) == c["sezonlar"], what
    keys_tr = [tuple(T.G.lookup("category", x) if isinstance(x, str) else x for x in k) for k, _ in c["paylar"]]
    assert list(e.shares) == keys_tr, (what, list(e.shares)[:3], keys_tr[:3])
    for k, (_, v) in zip(keys_tr, c["paylar"]):
        assert np.array_equal(e.shares[k], np.array(v)), (what, k, T.first_difference(e.shares[k], np.array(v)))
    if c["yedek"]:
        _same_curve(e.fallback, c["yedek"], what + "/fallback")


def compare(en_path: Path, tr_dir: Path) -> list[str]:
    """The names of the parts that differ (empty: every part equal)."""
    lrn = pickle.load(open(en_path, "rb"))["learning"]
    L = lrn["learnt"]
    problems: list[str] = []

    def check(name, f):
        try:
            f()
        except AssertionError as e:
            problems.append(f"{name}: {str(e)[:400]}")

    tr_dir = Path(tr_dir)
    check("options", lambda: T.assert_frame_equal(L.options, T.frame(pd.read_parquet(tr_dir / "options.parquet")),
                                                  "options"))
    check("records", lambda: T.assert_frame_equal(lrn["records"], T.frame(pd.read_parquet(tr_dir / "records.parquet")),
                                                  "records"))
    for G in ("AW24", "SS25"):
        tr = T.frame(pd.read_parquet(tr_dir / f"training_{G}.parquet"), columns=LABEL_COLUMNS)
        en = lrn["training"][G]
        check(f"training {G}", lambda en=en, tr=tr, G=G: T.assert_frame_equal(en[tr.columns], tr, f"training {G}"))
        pr = pd.read_parquet(tr_dir / f"proba_{G}.parquet")
        m = L.models[G]
        for model, col in (("lgbm", "lgbm"), ("logistic", "lojistik")):
            check(f"probability {model} {G}", lambda m=m, en=en, model=model, col=col, pr=pr: T.assert_frame_equal(
                pd.DataFrame({"p": m.probability(en, model)}), pd.DataFrame({"p": pr[col].to_numpy()}), model))
        co = pd.read_parquet(tr_dir / f"coef_{G}.parquet")["coef"]
        co.index = [T.column(i) for i in co.index]

        def _coef(m=m, co=co):
            e = m.coefficients()
            assert list(e.index) == list(co.index), (list(e.index), list(co.index))
            assert np.array_equal(e.to_numpy(), co.to_numpy()), T.first_difference(e.to_numpy(), co.to_numpy())
        check(f"coefficients {G}", _coef)
        meta = json.load(open(tr_dir / f"model_{G}.json"))
        check(f"model rows {G}", lambda m=m, meta=meta: (
            None if (m.n, m.positive, list(m.seasons)) == (meta["n"], meta["pozitif"], meta["sezonlar"])
            else (_ for _ in ()).throw(AssertionError((m.n, m.positive, meta)))))

    pind = pd.read_parquet(tr_dir / "p_ind.parquet")["p_ind"]
    pind.index = [T.G.id("option_id", i) for i in pind.index]

    def _p():
        assert list(L.p_md.index) == list(pind.index), "p_md index"
        assert np.array_equal(L.p_md.to_numpy(), pind.to_numpy()), T.first_difference(L.p_md.to_numpy(), pind.to_numpy())
    check("p_md", _p)

    unc = json.load(open(tr_dir / "uncertainty.json"))

    def _u():
        for G, b in unc.items():
            e = L.uncertainty[G]
            assert {str(k): v for k, v in e.mu.items()} == b["mu"], ("mu", G)
            assert {str(k): v for k, v in e.sigma.items()} == b["sigma"], ("sigma", G)
            assert {str(k): v for k, v in e.n.items()} == b["n"], ("n", G)
            assert list(e.seasons) == b["sezonlar"], ("seasons", G)
    check("uncertainty", _u)

    curves = json.load(open(tr_dir / "curves.json"))

    def _c():
        for G, d in curves.items():
            for k, c in d.items():
                y, h = k.split("|")
                _same_curve(L.curves[G][(METHOD[y], METHOD[h])], c, f"{G} {k}")
    check("curves", _c)
    cx = json.load(open(tr_dir / "curves_exit.json"))
    check("curves_exit", lambda: [_same_curve(lrn["curves_exit"][G], c, G) for G, c in cx.items()])

    mult = json.load(open(tr_dir / "multipliers.json"))
    special = S.LIBRARY["value"]

    def _m():
        assert sorted(str(t.date()) for t in L.multipliers) == sorted(mult), "dates"
        for t, c in L.multipliers.items():
            k = str(t.date())
            m = mult[k]
            assert c.weekday == {(CHANNEL[a[0]], a[1]): v for a, v in m["hafta_gunu"]}, ("weekday", k)
            assert c.special_day == {special[a]: v for a, v in m["ozel_gun"].items()}, ("special day", k)

            def lab(a):
                return a if a == "*" else T.G.lookup("category", a)
            assert c.promotion_elasticity == {lab(a): v for a, v in m["esneklik_kampanya"].items()}, ("promotion", k)
            assert c.markdown_elasticity == {lab(a): v for a, v in m["esneklik_markdown"].items()}, ("markdown", k)
            for attr, f in (("life_cycle", "life"), ("size_share", "size")):
                trf = S.frame(pd.read_parquet(tr_dir / f"mult_{f}_{k}.parquet"))
                T.assert_frame_equal(getattr(c, attr).reset_index(drop=True), trf.reset_index(drop=True),
                                     f"{attr} {k}")
    check("multipliers", _m)
    return problems
