// site/src/lib/demoFormat.ts
//
// The measure keys below are the English names of the Turkish scenario keys
// (src/data/senaryolar/*.json on the Turkish site). The scenarios themselves
// are ported in phase 4; until then no series has a demo and these keys are
// the provisional English names. Money stays in Turkish lira (TRY), because
// Lumoda stays a Turkish retailer: `_try` is lira, `_mtry` million lira, `_k`
// thousand units.

/**
 * Measures printed with a fixed number of decimals on the demo card. The
 * report and the articles print these measures with this many decimals;
 * `toLocaleString` drops trailing zeros, so ARI 1.0 would show as "1",
 * stability 0.970 as "0.97", availability 97.0 as "97".
 */
const DECIMALS: Record<string, number> = {
  referee_ari: 3,
  stability: 3,
  silhouette: 3,
  // Size and pack: the report prints the first-4-weeks percentages with one
  // decimal and gross profit in whole lira.
  availability_first4: 1,
  size_loss_share_first4: 1,
  broken_pair_share_pct_first4: 1,
  gross_profit_try: 0,
  // Markdown calendar: the report prints the money and unit cards with one
  // decimal (million TRY, thousand units, percent). The full-price STR card
  // comes as `fp_str`: Initial allocation's `full_price_str` card keeps
  // printing a whole number and stays out of this table; otherwise that demo's
  // output would change.
  contribution_gap_mtry: 1,
  dead_stock_k: 1,
  markdown_mtry: 1,
  end_str: 1,
  fp_str: 1,
  // Broken-size transfer: the report prints the net difference in million
  // TRY and the two percentages with one decimal, and the broken-size
  // difference as a whole number.
  net_gap_mtry: 1,
  broken_size_gap: 0,
  received_sold_pct: 1,
  incremental_sales_pct: 1,
  // Life-cycle curve: the report prints the measure ratios with three
  // decimals and money with two, and the demo values come straight from those
  // cells (see vakalar/yasam-egrisi/senaryolar.py on the Turkish site). If the
  // decimals drifted from the report's, the demo would print a number the
  // report does not contain.
  wape: 3,
  symmetric_wape: 3,
  phase2_bias: 3,
  tail_mean: 3,
  contribution_mtry: 2,
  // Narrowing the collection: the report prints the subcategory's contribution
  // gap in million TRY with two decimals (its DEMO table; the demo values come
  // from there, see cases/sku-rationalisation/site_demo.py). The unit cards are
  // whole numbers.
  subcategory_gap_mtry: 2,
  // Route Optimisation: the report prints transport cost in thousand TRY and pallet fill in
  // per cent, to one decimal (its DEMO table; cases/route-optimisation/site_demo.py). Counts
  // are whole numbers.
  transport_ktry: 1,
  pallet_fill_pct: 1,
  // Warehouse Picking: the report prints metres and minutes to one decimal and minutes per order
  // to two (its DEMO table; cases/warehouse-picking/site_demo.py). Tours and orders are whole numbers.
  metres_walked: 1,
  picking_minutes: 1,
  metres_per_order: 1,
  minutes_per_order: 2,
  // Network Design: the report prints money in million TRY to one decimal and the delivery day to two
  // (its DEMO table; cases/network-design/scenarios.py).
  annual_bill_mtry: 1,
  gap_to_today_mtry: 1,
  gap_to_corrected_mtry: 1,
  mean_delivery_days: 2,
  // Opening and closing transfers: the report prints the gaps in thousand TRY as whole numbers
  // (its DEMO table; cases/opening-closing-transfer/scenarios.py).
  seasonal_revenue_ktry: 0,
  continuity_profit_ktry: 0,
  transport_gap_ktry: 0,
  net_gap_ktry: 0,
  // Customer churn prediction: the report prints the spend in million TRY to one decimal
  // (its DEMO table; cases/customer-churn/scenarios.py).
  absent_spend_mtry: 1,
  // Supplier performance: the report prints the gaps in million TRY to one decimal and the repeat order in units
  // (its DEMO table; cases/supplier-performance/scenarios.py).
  purchases_gap_mtry: 1,
  revenue_gap_mtry: 1,
  gap_after_purchases_mtry: 1,
  repeat_gap_units: 0,
  // Demand forecast: the report prints the forecast gap in whole per cent, the initial order in units and the
  // leftover goods in million TRY to one decimal (its DEMO table; cases/demand-forecast/scenarios.py).
  forecast_gap_pct: 0,
  initial_buy_gap_units: 0,
  leftover_gap_mtry: 1,
  // Product ranking: the report prints clicks per 100 list views to one decimal and the click difference and the
  // share of sales in whole per cent (its DEMO table; cases/product-ranking/scenarios.py).
  clicks_100: 1,
  click_difference_pct: 0,
  top10_sales_pct: 0,
  sized_clicks_100: 1,
  // Lifetime value: the report prints the remaining value in whole TRY and the shares in whole per cent
  // (its DEMO table; cases/lifetime-value/scenarios.py).
  remaining_mean_try: 0,
  remaining_median_try: 0,
  absent_pct: 0,
  top_fifth_pct: 0,
}

/** Gaps whose plus is written too. The minus is written "−", as in the sales table. */
const SIGNED = new Set([
  'gap_to_today_mtry',
  'gap_to_corrected_mtry',
  'seasonal_revenue_ktry',
  'continuity_profit_ktry',
  'transport_gap_ktry',
  'net_gap_ktry',
  'purchases_gap_mtry',
  'revenue_gap_mtry',
  'gap_after_purchases_mtry',
  'repeat_gap_units',
  'forecast_gap_pct',
  'initial_buy_gap_units',
  'leftover_gap_mtry',
  'click_difference_pct',
])

/**
 * The locale for every number on a demo card. The Turkish site prints with
 * `tr-TR` (1.234,5); this site prints British English (1,234.5).
 */
const LOCALE = 'en-GB'

/** Prints a demo measure's value in English number format. */
export function demoValue(measure: string, value: number): string {
  const decimals = DECIMALS[measure]
  if (decimals === undefined) return value.toLocaleString(LOCALE)
  // A value that rounds to zero is printed without a minus sign ("0.0", not "-0.0").
  if (Math.abs(value) < 0.5 / 10 ** decimals) value = 0
  const text = value.toLocaleString(LOCALE, {
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
  })
  if (!SIGNED.has(measure)) return text
  return value > 0 ? `+${text}` : text.replace('-', '−')
}
