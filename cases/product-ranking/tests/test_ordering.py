"""The order of lists and options is the Turkish edition's (the glossary is the proof), the report names a list as a reader would,
and the constants of the case are the generator's where they repeat it."""

import pandas as pd
from retail_lab_data import glossary

import report
from product_ranking import analysis, constants as c, engine, methods, ordering, position

G = glossary.load()


def english(name: str) -> str:
    return G.value("online_liste_gunluk", "liste", name)


def test_genders_and_kinds_are_in_the_turkish_sort_order():
    genders = G.domains["product_gender"]
    assert tuple(genders[tr] for tr in sorted(genders)) == ordering.GENDERS
    kinds = G.domains["online_list_prefix"] | G.domains["online_list"]
    assert tuple(kinds[tr] for tr in sorted(kinds)) == ordering.KINDS
    assert (c.CATEGORY, c.SEARCH, c.NEW_IN) == (kinds["kategori"], kinds["arama"], kinds["yeni_gelenler"])


def test_lists_sort_as_their_turkish_names():
    turkish = ([f"kategori:{category}:{gender}" for category in G.domains["category"] for gender in G.domains["product_gender"]]
               + [f"arama:{sub}" for sub in G.domains["subcategory"]] + list(G.domains["online_list"]))
    assert ordering.lists([english(x) for x in reversed(turkish)]) == [english(x) for x in sorted(turkish)]
    assert len(set(map(english, turkish))) == len(turkish)


def test_options_and_frames_sort_as_the_turkish_ids():
    turkish = ["MDL0560-BRD", "MDL0560-SYH", "MDL0033-GRM", "MDL0033-BYZ", "MDL0002-SYH"]
    ids = [G.id("option_id", x) for x in turkish]
    assert ordering.options(ids) == [G.id("option_id", x) for x in sorted(turkish)]
    d = pd.DataFrame({"list_name": [english("kategori:Alt Giyim:Kadın")] * 3 + [english("arama:Etek")] * 2, "option_id": ids, "x": range(5)})
    tr = pd.DataFrame({"liste": ["kategori:Alt Giyim:Kadın"] * 3 + ["arama:Etek"] * 2, "option_id": turkish, "x": range(5)})
    assert ordering.arrange(d, ["list_name", "option_id"]).x.tolist() == tr.sort_values(["liste", "option_id"]).x.tolist()


def test_the_scene_is_the_turkish_storys_skirt():
    assert analysis.SCENE == G.id("option_id", "MDL0560-BRD")
    assert c.COLLECTION == G.value("urun", "line", "Collection")


def test_a_list_is_named_as_a_reader_would():
    assert report.list_label(english("kategori:Alt Giyim:Kadın")) == "Women's Bottoms"
    assert report.list_label(english("kategori:Üst Giyim:Erkek")) == "Men's Tops"
    assert report.list_label(english("kategori:Üst Giyim:Unisex")) == "Unisex Tops"
    assert report.list_label(english("kategori:Elbise & Tulum:Kadın")) == "Women's Dresses and Jumpsuits"
    assert report.list_label(english("arama:Etek")) == "search: Skirt"


def test_every_arm_has_a_name_and_the_names_carry_the_turkish_numbers():
    assert list(report.ARM_NAME) == c.ARMS and len(c.ARMS) == 16
    assert set(report.DEMO_ARMS) <= set(c.ARMS) and (c.BASELINE, c.HEADLINE) == ("lumoda", "corrected")
    assert {a for pair in analysis.PAIRS for a in pair} <= set(c.ARMS) and len(analysis.PAIRS) == 19


def test_the_constants_repeat_the_generators():
    from perakende_veri.v4.crm import online, sabitler
    assert position.LENGTH == online.L_UZUN and analysis.NEW_PERIOD == sabitler.YENI_GELEN_GUN and methods.WINDOW == 28
    assert sabitler.SATIS_PENCERE_GUN == 7
    assert set(engine.PREPARED.values()) <= {f.name for f in __import__("dataclasses").fields(online._Hazir)}
    assert (engine.CATEGORY_KIND, engine.SEARCH_KIND) == (0, 3)
