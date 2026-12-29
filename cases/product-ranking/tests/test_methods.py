"""The ranking methods: they see only yesterday, they do not reach the hidden world, and their building blocks do what they say."""

import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from product_ranking import methods as y
from product_ranking.engine import Record
from product_ranking.position import LENGTH, curve

PACKAGE = Path(__file__).resolve().parents[1] / "product_ranking"


def master(n=40):
    r = np.random.default_rng(1)
    d = {c: r.choice(list("abc"), n) for c in y.FEATURES}
    return pd.DataFrame({**d, "price": r.uniform(100, 900, n)})


def record(D=60, O=40, seed=0):
    r = np.random.default_rng(seed)
    k = Record.empty(D, O, np.zeros((D, O)), np.ones(LENGTH))
    k.impressions[:] = r.integers(100, 1000, (D, O))
    k.effective[:] = k.impressions * r.uniform(0.1, 1, (D, O))
    k.clicks[:] = r.poisson(k.effective * 0.05)
    return k


def view(d, O=40):
    return SimpleNamespace(day=d, sales7=np.arange(O), launch_day=np.where(np.arange(O) < 5, d - 3, 0))


def every(u):
    in_stock = np.random.default_rng(3).uniform(0, 1, (60, len(u)))
    return [y.Random(0), y.Clicks(), y.Rate(), y.Corrected(u), y.Exploration(u, seed=0), y.Corrected(u, y.Tree(u)), y.Reserved(),
            y.LumodaSized(in_stock), y.Sized(y.Corrected(u), in_stock), y.Zip(u), y.Multiplied(u), y.ZipClicks(), y.ZipSized(u, in_stock)]


def test_a_method_sees_only_yesterday():
    """The record of day d and after does not change the score of the morning of day d."""
    u, d = master(), 40
    a, b = record(), record()
    b.clicks[d:] *= 9
    b.impressions[d:] *= 3
    b.effective[d:] *= 2
    for p, q in zip(every(u), every(u)):
        np.testing.assert_array_equal(p.score(d, view(d), a), q.score(d, view(d), b), err_msg=p.name)


def imports(file: str) -> set[str]:
    tree = ast.parse((PACKAGE / file).read_text(encoding="utf-8"))
    return ({n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
            | {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names})


def test_the_methods_do_not_import_the_hidden_world():
    for file in ("methods.py", "position.py", "data.py", "ordering.py"):
        assert not any("perakende_veri" in x or "referee" in x or "world_build" in x for x in imports(file)), file
        text = (PACKAGE / file).read_text(encoding="utf-8")
        assert "world.pkl" not in text and "load_world" not in text and ".interest" not in text.replace("top.interest", ""), file


def test_the_methods_take_only_the_record_from_the_engine():
    tree = ast.parse((PACKAGE / "methods.py").read_text(encoding="utf-8"))
    taken = [a.name for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module == "engine" for a in n.names]
    assert taken == ["Record"]
    assert "engine" not in " ".join(imports("position.py") | imports("data.py") | imports("ordering.py"))


def test_place_drops_no_product_and_puts_each_in_its_place():
    order = np.arange(100, 140)
    new = np.array([139, 138, 101])
    s = y.place(order, new)
    assert sorted(s) == sorted(order)
    assert s[4] == 139 and s[9] == 138 and s[1] == 101
    assert (y.place(order, np.array([], dtype=int)) == order).all()
    assert sorted(y.place(order[:3], order[2:3])) == sorted(order[:3])


def test_the_positions_share_is_recovered():
    """A known curve: the same product in two lists on the same day at different positions, even though a good product stands higher."""
    r = np.random.default_rng(5)
    true = (2 / (1 + np.arange(1, LENGTH + 1))) ** 0.8
    rows = []
    for g in range(60):
        interest = r.gamma(3, 0.03, 60)
        for l in range(2):
            ranking = np.argsort(-(interest * r.lognormal(0, 0.5, 60)))[:LENGTH]
            for i, o in enumerate(ranking):
                rows.append((g, f"l{l}", i + 1, f"o{o}", 4000, r.poisson(4000 * min(interest[o] * true[i], 0.9)), True))
    k = pd.DataFrame(rows, columns=["day", "list_name", "position", "option_id", "impressions", "clicks", "listed"])
    assert np.abs(curve(k) / true - 1).max() < 0.06


def test_the_correction_sees_the_good_product_in_the_bad_place():
    """Two products, one at position 1 and one at position 40: raw clicks pick the one at the top, corrected interest the one that is
    really wanted."""
    u = master(12)
    u[["subcategory", "gender"]] = "a"
    k = Record.empty(30, 12, np.zeros((30, 12)), np.ones(LENGTH))
    k.impressions[:] = 1000
    k.effective[:] = 1000 * 0.3
    k.effective[:, 0], k.effective[:, 1] = 1000, 100
    k.clicks[:] = k.effective * 0.05
    k.clicks[:, 0], k.clicks[:, 1] = 40, 12
    g = view(29, 12)
    assert y.Clicks().score(29, g, k)[0] > y.Clicks().score(29, g, k)[1]
    p = y.Corrected(u).score(29, g, k)
    assert p[1] > p[0]


def test_the_zip_takes_one_from_each_and_drops_no_product():
    a, b = np.array([1, 2, 3, 4, 5]), np.array([5, 1, 4, 3, 2])
    assert y.zip_up(a, b).tolist() == [1, 5, 2, 4, 3]
    r = np.random.default_rng(0)
    for n in (1, 2, 7, 48):
        x = r.permutation(n)
        assert sorted(y.zip_up(x, r.permutation(x))) == list(range(n))
