"""The case's canonical orders reproduce the Turkish text order (proved against the
glossary), and the case's constants are the glossary's English for the Turkish ones."""

import pandas as pd
import pytest
from retail_analytics import features
from retail_lab_data import glossary

import report
from stockout import ordering, story

G = glossary.load()
VALUE = {r["name_tr"]: r["name_en"] for r in G.rows("library.tsv") if r["kind"] == "value"}

# the Turkish values of each breakdown (evaluate.breakdowns), as the Turkish report sorts them
TURKISH = {
    "day_state": ["stoklu", "tukenen", "bos"],
    "duration": ["kisa", "uzun"],
    "hit": ["hit", "diger"],
    "channel": ["magaza", "online"],
}


@pytest.mark.parametrize("breakdown", sorted(TURKISH))
def test_breakdown_values_in_turkish_text_order(breakdown):
    turkish_order = [VALUE[v] for v in sorted(TURKISH[breakdown])]
    english = [VALUE[v] for v in TURKISH[breakdown]]
    assert ordering.breakdown_values(breakdown, english) == turkish_order
    assert ordering.breakdown_values(breakdown, reversed(english)) == turkish_order
    # the English text order differs for most of them: the tuple is needed
    assert list(ordering.BREAKDOWN_VALUES[breakdown]) == turkish_order


def test_line_values_in_turkish_text_order():
    turkish = [r["value_tr"] for r in G.rows("values.tsv") if r["domain"] == "line"]
    english = [G.lookup("line", v) for v in sorted(turkish)]
    assert ordering.breakdown_values("line", reversed(english)) == english


def test_channels_follow_the_code_order():
    assert list(ordering.CHANNELS) == list(features.CHANNELS)
    assert ordering.channels(["online", "store"]) == ["store", "online"]
    assert ordering.labels(["x", "online", "a", "store"], ordering.CHANNELS) == ["store", "online", "a", "x"]


def test_lines_first_then_canonical():
    assert ordering.lines(["Outlet", "New", "NOS", "Basic", "Collection"], story.LINES) == \
        ["Collection", "Basic", "NOS", "Outlet", "New"]
    assert ordering.lines(["NOS", "Basic"], story.LINES) == ["Basic", "NOS"]


def test_by_year_channel_sorts_as_the_turkish_outer_merge():
    df = pd.DataFrame({"year": [2024, 2023, 2023, 2024], "channel": ["store", "online", "store", "online"],
                       "v": [1, 2, 3, 4]})
    out = ordering.by_year_channel(df)
    assert list(zip(out["year"], out["channel"])) == [(2023, "store"), (2023, "online"),
                                                      (2024, "store"), (2024, "online")]
    assert list(out.index) == [0, 1, 2, 3] and list(out.columns) == ["year", "channel", "v"]


def test_story_constants_are_the_glossary_english():
    assert story.GENDERS == tuple(G.value("urun", "cinsiyet", v) for v in ("Erkek", "Unisex"))
    assert story.ALI_CITY == G.value("magaza", "sehir", "İstanbul")
    assert story.LINES == tuple(G.lookup("line", v) for v in ("Collection", "Basic", "NOS", "Outlet"))
    online = G.value("magaza", "tip", "Online")
    assert online == "Online"


def test_story_choice_is_the_turkish_choice():
    option, store, day = ("MDL0047-IND", "M022", "2023-12-17")       # the Turkish HIKAYE_SECIMI
    assert report.STORY_CHOICE == (G.id("option_id", option), G.id("store_id", store), day)
