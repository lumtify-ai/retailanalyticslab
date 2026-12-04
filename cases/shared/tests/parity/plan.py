"""The parity plan both jobs follow: the window, the store subset, spans and sizes.

The daily table (stock) is compared in full: every eligible cell-day of 2023–2025.
Everything downstream runs on a fixed subset of stores, because the full pipeline
twice (Turkish and English) would take hours and more memory than the machine has.
The subset exercises every code path the full run does:

    S001  Outlet, Istanbul      (the outlet price lane)
    S004  Mall, closes 2023-09  (a closing store)
    S007  refurbishment 2023-11 (closed days in the middle of the window)
    S021  Mall, opens 2023-08   (an opening store)
    S022  refurbishment 2024-09
    S059  High Street, Trabzon  (Black Sea region promotions)
    S080  High Street, Bodrum   (Aegean)
    ONL   online                (the DC stock path, region-scoped promotions excluded)

Every option and colour stays in (the order-dependence lives in the SKU and colour
order); the ML estimator draws from more in-stock rows than its sample, so the random
draw by row position is exercised.
"""

from datetime import date

WINDOW = (date(2023, 1, 1), date(2025, 12, 31))
STORES_EN = ["S001", "S004", "S007", "S021", "S022", "S059", "S080", "ONL"]
STORES_TR = ["M" + s[1:] if s != "ONL" else s for s in STORES_EN]

FEATURE_SPAN = (date(2024, 11, 1), date(2025, 1, 1))     # BF 2024, holidays, markdowns
NEIGHBOUR_SPAN = (date(2025, 1, 1), date(2025, 2, 1))
LEARN_END = date(2024, 12, 31)
DECISION_DATE = date(2025, 3, 3)
DECISION_TARGET_SPAN = (date(2025, 2, 1), date(2025, 3, 3))
ML_SAMPLE = 300_000
ML_TARGET_SPAN = (date(2025, 1, 1), date(2025, 7, 1))

# lost_sales.summary levels (Turkish names / English names)
SUMMARY_LEVELS_TR = {"total": [], "channel": ["kanal"], "category": ["ust_kategori"],
                     "year_channel": ["yil", "kanal"], "store_week": ["magaza_id", "hafta"],
                     "city_line": ["sehir", "line"]}
SUMMARY_LEVELS_EN = {"total": [], "channel": ["channel"], "category": ["category"],
                     "year_channel": ["year", "channel"], "store_week": ["store_id", "week"],
                     "city_line": ["city", "line"]}
