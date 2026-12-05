"""Turkish case outputs → English, through the glossary (for the parity tests).

The Turkish clustering case writes `cikti/sonuc.json`, `cikti/hikaye.json` and `kumeler.json` with Turkish
keys and values. `translate` turns any of them into the English structure: keys by glossary/library.tsv
(kinds `sc_result`, `sc_key`, `sc_column`, `sc_argument`; `OVERRIDE` where one Turkish key has two English
names in two places), store ids by codes.tsv, labels by their kind (regions, cities, store types values.tsv;
locations library.tsv `sc_location`; hidden segments and climates `sc_segment`, `sc_climate`; K3 cells region × grades;
feature column names block / attribute / value; ablation family names). The values that are digests of
English names (partition and feature identities, the code digest) cannot be translated; `comparable` drops
them on both sides before a comparison, and `clusters_from_turkish` recomputes the partition identities from
the translated labels.

Texts the case code writes (the data block's reasons, the story's relaxed records, the readings, the rule
names, the clusters.json note) are translated by `TEXT` and `_reading`, which hold the English text the
English code writes; a text the tables do not know is an error, never passed through.
"""

import json
import re
from pathlib import Path

import pandas as pd
from retail_lab_data import glossary

G = glossary.load()


def _library(*kinds: str) -> dict[str, str]:
    out = {}
    for kind in kinds:
        for r in G.rows("library.tsv"):
            if r["kind"] == kind:
                out.setdefault(r["name_tr"], r["name_en"])
    return out


_HIDDEN = {**_library("sc_segment"), **_library("sc_climate")}
_LOCATION = _library("sc_location")
_BLOCK = _library("sc_block")
_SCALE = _library("sc_scale")
_RESULT = _library("sc_result")
_KEY = _library("sc_key", "sc_column", "sc_argument")
_ATTRIBUTE = {a: G.column("urun", a) for a in ("alt_kategori", "fiyat_segmenti", "kalip")}
_ATTRIBUTE_DOMAIN = {"alt_kategori": "subcategory", "fiyat_segmenti": "price_segment", "kalip": "fit"}
_REGION = G.domains["region"]
_CITY = G.domains["city"]
_TYPE = G.domains["store_type"]
_SIZE_SET = G.domains["size_set"]

# a Turkish key whose English name depends on where it stands: (parent's English key, key) or key alone
OVERRIDE = {
    "sehir": "city", ("city_climate", "sehir"): "cities",
    ("periods", "donem"): "period",
    ("candidate_table", "oneri"): "recommended", ("recommendation_table", "oneri"): "recommended",
    ("ablation", "alt_blok"): "sub_block", ("ablation", "sutun"): "column",
    "magazalar": "stores", "segmentler": "segments", "kumeler": "clusters",
}
_FAMILY = {"S1+olcek": "S1+scale", "S1_stoklu": "S1_in_stock"}
_METHOD = {"merkez": "centroid"}
_STEPS = (
    "the same cell: the same K3 group (a cell of merged grades) instead of the same region and grade",
    "pair 1: the condition that both stores are metro went",
    "pair 1: the Istanbul store condition went",
    "distance threshold: pair 1 the upper 30%, pair 2 the lower 30% (instead of quartiles)",
    "distance threshold: pair 1 the upper 40%, pair 2 the lower 40%",
    "pair 2: the non-Istanbul store may be metro too (Ankara, Izmir)",
    "distance threshold: pair 1 the upper half, pair 2 the lower half",
    "pair 2: the Istanbul–Anatolia pair condition went (the cast's consistency breaks)",
)
TEXT = {
    "lansmandan sonra açılıyor": "opens after the launch",
    "kapanmış ya da kapanış kararı verilmiş": "closed or closure decided",
    "bölge": "region", "ciro sınıfı": "sales volume grade", "bölge × ciro sınıfı": "region × sales volume grade",
    "konum": "location",
    "YALNIZ ÖLÇÜM: gizli segment (hakem); karar kodu okumaz. Kahin küme kolu içindir.":
        "MEASUREMENT ONLY: the hidden segment (referee); decision code does not read it. For the oracle cluster arm.",
    # the story ladder (hikaye_sec.ADIMLAR → story.STEPS, in order)
    "aynı hücre: aynı bölge ve ciro sınıfı yerine aynı K3 grubu (sınıfları birleşik hücre)": _STEPS[0],
    "1. çift: iki mağazanın metropol olması şartı kalktı": _STEPS[1],
    "1. çift: İstanbul mağazası şartı kalktı": _STEPS[2],
    "uzaklık eşiği: 1. çift üst %30, 2. çift alt %30 (çeyrek yerine)": _STEPS[3],
    "uzaklık eşiği: 1. çift üst %40, 2. çift alt %40": _STEPS[4],
    "2. çift: İstanbul olmayan mağaza metropol de olabilir (Ankara, İzmir)": _STEPS[5],
    "uzaklık eşiği: 1. çift üst yarı, 2. çift alt yarı": _STEPS[6],
    "2. çift: İstanbul-Anadolu çifti şartı kalktı (kadro tutarlılığı bozulur)": _STEPS[7],
    # the forced scene's records (hikaye_sec._zorlanan → story._forced)
    "zorlandı": "forced",
    "1. çift: bölgeler farklı (aynı bölge olmalı)": "pair 1: the regions differ (should be the same region)",
    "1. çift: ciro sınıfları farklı (aynı olmalı)": "pair 1: the volume grades differ (should be the same)",
    "1. çift: iki mağaza da metropol değil": "pair 1: not both stores metro",
    "1. çift: İstanbul mağazası yok": "pair 1: no Istanbul store",
    "1. çift: ML kümeleri aynı (farklı olmalı)": "pair 1: the ML clusters are the same (should differ)",
    "1. çift: karışım uzaklığı üst çeyrekte değil": "pair 1: the mix distance is not in the upper quartile",
    "2. çift: bölge aynı (farklı bölge olmalı)": "pair 2: the same region (should be different regions)",
    "2. çift: İstanbul-Anadolu çifti değil": "pair 2: not an Istanbul–Anatolia pair",
    "2. çift: İstanbul olmayan mağaza metropol (Anadolu mağazası değil)":
        "pair 2: the non-Istanbul store is metro (not an Anatolian store)",
    "2. çift: ML kümeleri farklı (aynı olmalı)": "pair 2: the ML clusters differ (should be the same)",
    "2. çift: karışım uzaklığı alt çeyrekte değil": "pair 2: the mix distance is not in the lower quartile",
}
_READING = re.compile(r"^(.+) adedinin (.+) (alt kategorisindeki|fiyat segmentindeki|kalıbındaki) payı$")
_READING_ATTRIBUTE = {"alt kategorisindeki": ("alt_kategori", "subcategory"),
                      "fiyat segmentindeki": ("fiyat_segmenti", "price segment"), "kalıbındaki": ("kalip", "fit")}
_GROUP_TEXT = {"Collection": "Collection", "Basic ve NOS": "Basic and NOS"}
# digests of English names: not translatable, dropped before comparing
DIGEST_KEYS = {"identity", "feature_identity", "code", "data_fingerprint", "recommendation_identity"}
_PLAIN = re.compile(r"[A-C]+|S\d|kmeans|ward|knn|\d+|\d{4}-\d{2}-\d{2}|[0-9a-f]{64}|S\d\|\d+|\d{4}\|\d{4}|.*\.duckdb|")


def store_id(v: str) -> str:
    return G.id("store_id", v)


def feature(column: str) -> str:
    """A Turkish feature column name (or a sub-block name) in English (`karisim/Collection/kalip/regular` →
    `mix/Collection/fit/regular`; `beden_stoklu/Kadın Harf` → `size_in_stock/Women's Alpha`)."""
    p = str(column).split("/")
    block = _BLOCK[p[0]]
    if p[0].startswith("karisim") and len(p) >= 3:
        out = [block, p[1], _ATTRIBUTE[p[2]]]
        if len(p) == 4:
            out.append(G.domains[_ATTRIBUTE_DOMAIN[p[2]]][p[3]])
        return "/".join(out)
    if p[0] == "olcek":
        return f"{block}/{_SCALE[p[1]]}"
    if p[0].startswith("beden") and len(p) == 2 and p[1] in _SIZE_SET:
        return f"{block}/{_SIZE_SET[p[1]]}"
    return "/".join([block, *p[1:]])


def _reading(v: str) -> str | None:
    m = _READING.match(v)
    if not m:
        return None
    group, value, attr = m.groups()
    a_tr, a_en = _READING_ATTRIBUTE[attr]
    value_en = G.domains[_ATTRIBUTE_DOMAIN[a_tr]].get(value, value)
    return f"the share of {_GROUP_TEXT[group]} units in the {value_en} {a_en}"


def label(v):
    """A label or a text of any kind in English (cluster numbers and grades as they are)."""
    if not isinstance(v, str):
        return v
    for table in (_REGION, _CITY, _TYPE, _LOCATION, _HIDDEN, _BLOCK, TEXT, _FAMILY, _METHOD):
        if v in table:
            return table[v]
    if "×" in v and v.rsplit("×", 1)[0] in _REGION:
        r, g = v.rsplit("×", 1)
        return f"{_REGION[r]}×{g}"
    if re.fullmatch(r"M\d{2,3}|ONL", v):
        return store_id(v)
    if "/" in v and v.split("/", 1)[0] in _BLOCK:
        return feature(v)
    if "|" in v:
        return "|".join(_FAMILY.get(p, p) for p in v.split("|"))
    r = _reading(v)
    if r is not None:
        return r
    try:
        return G.store_name(v)                  # "İstanbul 4" → "Istanbul 4"
    except (glossary.MissingEnglish, KeyError, ValueError):
        pass
    if _PLAIN.fullmatch(v):
        return v
    raise KeyError(f"no English for the Turkish value {v!r}")


def _key(k: str, parent: str) -> str:
    if (parent, k) in OVERRIDE:
        return OVERRIDE[(parent, k)]
    if k in OVERRIDE:
        return OVERRIDE[k]
    if parent == "" and k in _RESULT:
        return _RESULT[k]
    if k in _BLOCK:                 # a feature block as a key (block columns, filled cells)
        return _BLOCK[k]
    if k in _KEY:
        return _KEY[k]
    if k in _RESULT:
        return _RESULT[k]
    try:
        return label(k)
    except KeyError:
        return k                    # an English key already (z, n, k, w, a … d, ari, ami, ml, k1 … k4)


def translate(x, parent: str = ""):
    """A Turkish JSON structure (result, story, clusters) in English."""
    if isinstance(x, dict):
        out = {}
        for k, v in x.items():
            ek = _key(k, parent)
            out[ek] = translate(v, ek)
        return out
    if isinstance(x, list):
        return [translate(v, parent) for v in x]
    return label(x)


def comparable(x):
    """`x` without the digests of names (`DIGEST_KEYS`), for an equality check."""
    if isinstance(x, dict):
        return {k: comparable(v) for k, v in x.items() if k not in DIGEST_KEYS}
    if isinstance(x, list):
        return [comparable(v) for v in x]
    return x


def differences(a, b, path: str = "", out: list | None = None, limit: int = 20) -> list[str]:
    """The paths where two JSON structures differ (exact equality, no tolerance)."""
    out = [] if out is None else out
    if len(out) >= limit:
        return out
    if isinstance(a, dict) and isinstance(b, dict):
        if list(a) != list(b):
            out.append(f"{path}: keys {list(a)} != {list(b)}")
        for k in a:
            if k in b:
                differences(a[k], b[k], f"{path}/{k}", out, limit)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append(f"{path}: length {len(a)} != {len(b)}")
        for i, (x, y) in enumerate(zip(a, b)):
            differences(x, y, f"{path}[{i}]", out, limit)
    elif a != b or type(a) is not type(b) and not (isinstance(a, (int, float)) and isinstance(b, (int, float))):
        out.append(f"{path}: {a!r} != {b!r}")
    return out


def clusters_from_turkish(path: Path) -> dict:
    """The Turkish `kumeler.json` in English, with the partition identities recomputed from the English labels
    (`learn.partition_identity`). The code digest and the feature identity are digests of Turkish names and
    stay marked as such: the English run (`python -m store_clustering.game`) writes its own."""
    from store_clustering import learn

    tr = json.loads(Path(path).read_text(encoding="utf-8"))
    en = translate(tr)
    for r in en["rule"].values():
        r["identity"] = learn.partition_identity(pd.Series(r["label"]))
    en["ml"]["identity"] = learn.partition_identity(pd.Series(en["ml"]["label"]))
    en["code"] = f"relabelled from the Turkish kumeler.json (code {tr['kod'][:12]})"
    en["ml"]["feature_identity"] = f"relabelled from the Turkish kumeler.json ({tr['ml']['ozellik_kimligi'][:12]})"
    return en
