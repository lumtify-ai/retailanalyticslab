"""Read glossary/ and give the English for a Turkish table, column or value.

Every English name comes from the TSV files in glossary/; nothing is invented
here. `Glossary.value` raises `MissingEnglish` when a Turkish value has no English
in the glossary, so a gap shows up as an error rather than a Turkish leftover.

Files:
    columns.tsv        table and column names
    values.tsv         category values, by domain
    value_columns.tsv  how each string column is translated (form + domain)
    codes.tsv          id prefixes, word codes and joined ids (M001 → S001, DEPO → DC,
                       M-T000123 → S-D000123)
    names.tsv          cast, brand and supplier names
    terms.tsv          glossary terms and slugs (site, not data)
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

GLOSSARY_DIR = Path(__file__).resolve().parents[3] / "glossary"

# Forms in value_columns.tsv.
VALUE = "value"            # the whole value is in a values.tsv domain
LIST = "list"              # comma-separated values of one domain; empty = all
ID = "id"                  # an id; its parts are in codes.tsv / values.tsv
NAME = "name"              # a names.tsv name of one kind
STORE_NAME = "store_name"  # "<city> <n>" or a fixed store name
PRODUCT_NAME = "product_name"  # "<gender> <line> <model_name> <colour> <size>"
ONLINE_LIST = "online_list"    # yeni_gelenler, indirim, kategori:<c>:<g>, arama:<s>
VERBATIM = "verbatim"      # language-neutral text (YYYY-MM, HH:MM)
FREE_TEXT = "free_text"    # not translated (review text, see docs/STATUS.md)
FORMS = {VALUE, LIST, ID, NAME, STORE_NAME, PRODUCT_NAME, ONLINE_LIST, VERBATIM, FREE_TEXT}

# Id kinds made of other ids or of values.tsv domains rather than one prefix.
OPTION_ID = "option_id"    # <model_code>-<colour_code>
PRODUCT_ID = "product_id"  # <model_code>-<colour_code>-<size>
STORE_RETURN = "store_return"  # <store_id>-<yyyymmdd>-<product_id> (logistics: a closed store's return)

# A prefix row of codes.tsv matches the prefix and then digits, dashes allowed after the
# first digit (logistics locations: T01-01-1-1).
PREFIX_DIGITS = r"\d[\d_-]*"

# codes.tsv rows with part "join" are a prefix followed by an id of another kind
# (logistics: M-T000123 is the store pick order of delivery T000123). The kind of
# that rest, by (id_kind, code_tr):
JOIN_REST = {
    ("pick_order_id", "M-"): "delivery_id",
    ("pick_order_id", "O-"): "receipt_id",
    ("return_id", "O-"): "receipt_line_id",
    ("return_id", "K-"): STORE_RETURN,
}


class MissingEnglish(KeyError):
    """A Turkish name or value has no English in the glossary."""


def read_tsv(name: str, directory: Path = GLOSSARY_DIR) -> list[dict[str, str]]:
    with open(directory / name, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


@dataclass
class Glossary:
    directory: Path = GLOSSARY_DIR
    _cache: dict = field(default_factory=dict, repr=False)

    # --- raw files -----------------------------------------------------------------

    def rows(self, name: str) -> list[dict[str, str]]:
        if name not in self._cache:
            self._cache[name] = read_tsv(name, self.directory)
        return self._cache[name]

    # --- names -----------------------------------------------------------------------

    @cached_property
    def tables(self) -> dict[str, str]:
        return {r["table_tr"]: r["table_en"] for r in self.rows("columns.tsv") if not r["column_tr"]}

    @cached_property
    def columns(self) -> dict[tuple[str, str], str]:
        return {
            (r["table_tr"], r["column_tr"]): r["column_en"]
            for r in self.rows("columns.tsv")
            if r["column_tr"]
        }

    def table(self, table_tr: str) -> str:
        try:
            return self.tables[table_tr]
        except KeyError:
            raise MissingEnglish(f"table {table_tr!r}") from None

    def column(self, table_tr: str, column_tr: str) -> str:
        try:
            return self.columns[table_tr, column_tr]
        except KeyError:
            raise MissingEnglish(f"column {table_tr}.{column_tr}") from None

    # --- values ----------------------------------------------------------------------

    @cached_property
    def domains(self) -> dict[str, dict[str, str]]:
        out: dict[str, dict[str, str]] = {}
        for r in self.rows("values.tsv"):
            out.setdefault(r["domain"], {})[r["value_tr"]] = r["value_en"]
        return out

    @cached_property
    def names(self) -> dict[str, dict[str, str]]:
        out: dict[str, dict[str, str]] = {}
        for r in self.rows("names.tsv"):
            out.setdefault(r["kind"], {})[r["name_tr"]] = r["name_en"]
        return out

    @cached_property
    def codes(self) -> dict[str, dict[tuple[str, str], str]]:
        out: dict[str, dict[tuple[str, str], str]] = {}
        for r in self.rows("codes.tsv"):
            out.setdefault(r["id_kind"], {})[r["part"], r["code_tr"]] = r["code_en"]
        return out

    @cached_property
    def value_columns(self) -> dict[tuple[str, str], tuple[str, str]]:
        return {
            (r["table_tr"], r["column_tr"]): (r["form"], r["domain"])
            for r in self.rows("value_columns.tsv")
        }

    def lookup(self, domain: str, value_tr: str) -> str:
        try:
            return self.domains[domain][value_tr]
        except KeyError:
            raise MissingEnglish(f"{domain} value {value_tr!r}") from None

    def name(self, kind: str, name_tr: str) -> str:
        try:
            return self.names[kind][name_tr]
        except KeyError:
            raise MissingEnglish(f"{kind} name {name_tr!r}") from None

    def value(self, table_tr: str, column_tr: str, value):
        """English for one value of a Turkish string column. None stays None."""
        if value is None or (isinstance(value, float) and value != value):
            return value
        try:
            form, domain = self.value_columns[table_tr, column_tr]
        except KeyError:
            raise MissingEnglish(f"no rule for string column {table_tr}.{column_tr}") from None
        if form == VALUE:
            return self.lookup(domain, value)
        if form == LIST:
            return ",".join(self.lookup(domain, v) for v in value.split(",")) if value else value
        if form == ID:
            return self.id(domain, value)
        if form == NAME:
            return self.name(domain, value)
        if form == STORE_NAME:
            return self.store_name(value)
        if form == PRODUCT_NAME:
            return self.product_name(value)
        if form == ONLINE_LIST:
            return self.online_list(value)
        if form in (VERBATIM, FREE_TEXT):
            return value
        raise ValueError(f"unknown form {form!r} for {table_tr}.{column_tr}")

    # --- ids -------------------------------------------------------------------------

    def id(self, kind: str, value: str) -> str:
        if kind == OPTION_ID:
            m = re.fullmatch(r"(MDL\d{4})-([A-Z]{3})", value)
            if not m:
                raise MissingEnglish(f"option_id {value!r}")
            return f"{self.id('model_code', m[1])}-{self.lookup('colour_code', m[2])}"
        if kind == PRODUCT_ID:
            m = re.fullmatch(r"(MDL\d{4}-[A-Z]{3})-([A-Z0-9]+)", value)
            if not m:
                raise MissingEnglish(f"product_id {value!r}")
            return f"{self.id(OPTION_ID, m[1])}-{self.lookup('size', m[2])}"
        if kind == STORE_RETURN:
            m = re.fullmatch(r"([^-]+)-(\d+)-(.+)", value)
            if not m:
                raise MissingEnglish(f"store return {value!r}")
            return f"{self.id('store_id', m[1])}-{m[2]}-{self.id(PRODUCT_ID, m[3])}"
        codes = self.codes.get(kind)
        if codes is None:
            raise MissingEnglish(f"id kind {kind!r}")
        if ("word", value) in codes:
            return codes["word", value]
        if kind == "location":
            return self.id("store_id", value)
        for (part, code_tr), code_en in codes.items():
            if part == "join" and value.startswith(code_tr):
                return code_en + self.id(JOIN_REST[kind, code_tr], value[len(code_tr):])
            if part == "prefix":
                m = re.fullmatch(re.escape(code_tr) + f"({PREFIX_DIGITS})", value)
                if m:
                    return code_en + m[1]
        raise MissingEnglish(f"{kind} {value!r}")

    def id_pattern(self, kind: str, language: str = "tr") -> str:
        """A regular expression matching every valid id of `kind` (for SQL checks)."""
        side = "code_tr" if language == "tr" else "code_en"
        vside = "value_tr" if language == "tr" else "value_en"
        if kind in (OPTION_ID, PRODUCT_ID):
            colours = [r[vside] for r in self.rows("values.tsv") if r["domain"] == "colour_code"]
            option = self.id_pattern("model_code", language) + "-(" + "|".join(map(re.escape, colours)) + ")"
            if kind == OPTION_ID:
                return option
            sizes = [r[vside] for r in self.rows("values.tsv") if r["domain"] == "size"]
            return option + "-(" + "|".join(map(re.escape, sizes)) + ")"
        if kind == STORE_RETURN:
            return (self.id_pattern("store_id", language) + r"-\d+-"
                    + self.id_pattern(PRODUCT_ID, language))
        rows = [r for r in self.rows("codes.tsv") if r["id_kind"] == kind]
        if not rows:
            raise MissingEnglish(f"id kind {kind!r}")
        alts = [re.escape(r[side]) for r in rows if r["part"] == "word"]
        alts += [re.escape(r[side]) + PREFIX_DIGITS for r in rows if r["part"] == "prefix"]
        alts += [re.escape(r[side]) + self.id_pattern(JOIN_REST[kind, r["code_tr"]], language)
                 for r in rows if r["part"] == "join"]
        if kind == "location":
            alts.append(self.id_pattern("store_id", language))
        return "(" + "|".join(alts) + ")"

    # --- templates -------------------------------------------------------------------

    def store_name(self, value: str) -> str:
        if value in self.domains.get("store_name", {}):
            return self.domains["store_name"][value]
        m = re.fullmatch(r"(.+) (\d+)", value)
        if not m:
            raise MissingEnglish(f"store name {value!r}")
        return f"{self.lookup('city', m[1])} {m[2]}"

    def product_name(self, value: str) -> str:
        words = value.split(" ")
        if len(words) < 5:
            raise MissingEnglish(f"product name {value!r}")
        gender, line, size, middle = words[0], words[1], words[-1], " ".join(words[2:-1])
        for colour in self.domains["colour"]:
            if middle.endswith(" " + colour):
                model = middle[: -len(colour) - 1]
                if model in self.domains["model_name"]:
                    return " ".join([
                        self.lookup("product_name_gender", gender),
                        self.lookup("line", line),
                        self.lookup("model_name", model),
                        self.lookup("colour", colour),
                        self.lookup("size", size),
                    ])
        raise MissingEnglish(f"product name {value!r}")

    def online_list(self, value: str) -> str:
        if value in self.domains["online_list"]:
            return self.domains["online_list"][value]
        prefix, _, rest = value.partition(":")
        if prefix == "kategori":
            category, _, gender = rest.rpartition(":")
            return ":".join([
                self.lookup("online_list_prefix", prefix),
                self.lookup("category", category),
                self.lookup("product_gender", gender),
            ])
        if prefix == "arama":
            return f"{self.lookup('online_list_prefix', prefix)}:{self.lookup('subcategory', rest)}"
        raise MissingEnglish(f"online list {value!r}")


def load(directory: Path = GLOSSARY_DIR) -> Glossary:
    return Glossary(directory)
