// site/tests/demoFormat.test.ts
//
// The format of the number on a demo card. On the Turkish site the component
// printed the value with `toLocaleString('tr-TR')`; in the Store grouping
// demo that showed ARI 1.0 as "1" and stability 0.97 as "0,97", while the
// report and the articles print these measures with three decimals ("1,000",
// "0,970"). The number of decimals comes per measure from a table; measures
// not in the table print as before, so the other series' demos do not change.
//
// This site prints in British English (en-GB): the decimal separator is a
// point and thousands are grouped with commas.
import { readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { describe, expect, it } from 'vitest'
import { demoValue } from '../src/lib/demoFormat'

const DEMO = fileURLToPath(new URL('../src/components/Demo.astro', import.meta.url))

describe('demoValue', () => {
  it('prints the clustering measures with three decimals', () => {
    expect(demoValue('referee_ari', 1)).toBe('1.000')
    expect(demoValue('referee_ari', 0.022)).toBe('0.022')
    expect(demoValue('silhouette', 0.308)).toBe('0.308')
    expect(demoValue('silhouette', 0.27)).toBe('0.270')
    expect(demoValue('stability', 0.97)).toBe('0.970')
  })

  it("prints the size and pack measures with the report's decimals", () => {
    // The report prints the first-4-weeks percentages with one decimal (with
    // a zero too, as in 97.0%) and gross profit in whole lira; zero decimals
    // must not drop to "97".
    expect(demoValue('availability_first4', 96.5)).toBe('96.5')
    expect(demoValue('availability_first4', 97)).toBe('97.0')
    expect(demoValue('size_loss_share_first4', 58.4)).toBe('58.4')
    expect(demoValue('broken_pair_share_pct_first4', 2)).toBe('2.0')
    expect(demoValue('gross_profit_try', 535940376)).toBe('535,940,376')
  })

  it('prints the markdown calendar measures with one decimal and drops minus zero', () => {
    // The report prints million TRY, thousand units and percentages with one
    // decimal; 82.0 must not drop to "82", and a difference that rounds to
    // zero must not show as "-0.0".
    expect(demoValue('dead_stock_k', 4.3)).toBe('4.3')
    expect(demoValue('markdown_mtry', 14)).toBe('14.0')
    expect(demoValue('end_str', 82)).toBe('82.0')
    expect(demoValue('fp_str', 50)).toBe('50.0')
    expect(demoValue('fp_str', 46.6)).toBe('46.6')
    // Initial allocation's card is a separate key: a whole value drops its
    // decimals as before.
    expect(demoValue('full_price_str', 54)).toBe('54')
    expect(demoValue('contribution_gap_mtry', 0.5)).toBe('0.5')
    expect(demoValue('contribution_gap_mtry', -0.2)).toBe('-0.2')
    expect(demoValue('contribution_gap_mtry', 0)).toBe('0.0')
    expect(demoValue('contribution_gap_mtry', -0)).toBe('0.0')
  })

  it("prints the broken-size transfer measures with the report's decimals", () => {
    // The net difference and both conversion percentages with one decimal (3
    // as "3.0"), the broken-size difference as a whole number; a value that
    // rounds to zero shows no minus.
    expect(demoValue('net_gap_mtry', 3)).toBe('3.0')
    expect(demoValue('net_gap_mtry', -0.04)).toBe('0.0')
    expect(demoValue('received_sold_pct', 41)).toBe('41.0')
    expect(demoValue('incremental_sales_pct', 12.34)).toBe('12.3')
    expect(demoValue('broken_size_gap', 1234)).toBe('1,234')
    expect(demoValue('broken_size_gap', 1234.4)).toBe('1,234')
  })

  it("prints the life-cycle curve measures with the report's decimals", () => {
    // Not in the Turkish test; added so that every key in the table is
    // exercised at least once.
    expect(demoValue('wape', 0.2)).toBe('0.200')
    expect(demoValue('symmetric_wape', 0.1234)).toBe('0.123')
    expect(demoValue('phase2_bias', 1)).toBe('1.000')
    expect(demoValue('tail_mean', 0.05)).toBe('0.050')
    expect(demoValue('contribution_mtry', 12.5)).toBe('12.50')
  })

  it("prints the narrowing-the-collection measures with the report's decimals", () => {
    // The report prints the subcategory's contribution gap in million TRY with
    // two decimals (its DEMO table) and the units as whole numbers; a value
    // that rounds to zero shows no minus.
    expect(demoValue('subcategory_gap_mtry', -1.5)).toBe('-1.50')
    expect(demoValue('subcategory_gap_mtry', 0)).toBe('0.00')
    expect(demoValue('subcategory_gap_mtry', -0.001)).toBe('0.00')
    expect(demoValue('cut_plan_units', 4800)).toBe('4,800')
  })

  it("prints the Warehouse Picking cards with the report's decimals", () => {
    // Report, DEMO table: metres, minutes and metres per order to one decimal; tours and orders whole.
    expect(demoValue('metres_walked', 4520)).toBe('4,520.0')
    expect(demoValue('picking_minutes', 118)).toBe('118.0')
    expect(demoValue('metres_per_order', 13.7)).toBe('13.7')
    expect(demoValue('minutes_per_order', 2.5)).toBe('2.50')
    expect(demoValue('tour_count', 47)).toBe('47')
    expect(demoValue('orders_picked', 1250)).toBe('1,250')
    expect(demoValue('late_orders', 0)).toBe('0')
  })

  it("prints the Network Design cards with the report's decimals and the gaps with their sign", () => {
    // The report's DEMO table: money in million TRY to one decimal, the day to two; a gap shows its plus too.
    expect(demoValue('annual_bill_mtry', 35)).toBe('35.0')
    expect(demoValue('gap_to_today_mtry', 6.4)).toBe('+6.4')
    expect(demoValue('gap_to_today_mtry', -16.1)).toBe('−16.1')
    expect(demoValue('mean_delivery_days', 1.9)).toBe('1.90')
    expect(demoValue('gap_to_corrected_mtry', 1.6)).toBe('+1.6')
    expect(demoValue('gap_to_corrected_mtry', 0)).toBe('0.0')
    expect(demoValue('gap_to_corrected_mtry', 0.04)).toBe('0.0')
    expect(demoValue('gap_to_corrected_mtry', -0.04)).toBe('0.0')
  })

  it('prints the opening and closing transfer gaps in thousand TRY, whole and signed', () => {
    for (const measure of ['seasonal_revenue_ktry', 'continuity_profit_ktry', 'transport_gap_ktry', 'net_gap_ktry']) {
      expect(demoValue(measure, 4633), measure).toBe('+4,633')
      expect(demoValue(measure, -28), measure).toBe('−28')
      expect(demoValue(measure, 0), measure).toBe('0')
    }
  })

  it('prints the customer churn spend in million TRY, to one decimal', () => {
    expect(demoValue('absent_spend_mtry', 300)).toBe('300.0')
    expect(demoValue('absent_customers', 35310)).toBe('35,310')
  })

  it('prints the supplier performance gaps in million TRY and the repeat order in units, all signed', () => {
    for (const measure of ['purchases_gap_mtry', 'revenue_gap_mtry', 'gap_after_purchases_mtry']) {
      expect(demoValue(measure, 4), measure).toBe('+4.0')
      expect(demoValue(measure, -12.3), measure).toBe('−12.3')
    }
    expect(demoValue('repeat_gap_units', -13040)).toBe('−13,040')
  })

  it('prints the demand forecast gap in per cent, the initial order in units and the leftover goods in million TRY, all signed', () => {
    expect(demoValue('forecast_gap_pct', -52)).toBe('−52')
    expect(demoValue('initial_buy_gap_units', 13040)).toBe('+13,040')
    expect(demoValue('leftover_gap_mtry', -11.5)).toBe('−11.5')
    expect(demoValue('leftover_gap_mtry', 2)).toBe('+2.0')
  })

  it('prints the product ranking clicks to one decimal, the click difference signed and the shares whole', () => {
    expect(demoValue('clicks_100', 114)).toBe('114.0')
    expect(demoValue('click_difference_pct', 35)).toBe('+35')
    expect(demoValue('click_difference_pct', 0)).toBe('0')
    expect(demoValue('top10_sales_pct', 49)).toBe('49')
    expect(demoValue('sized_clicks_100', 97.5)).toBe('97.5')
  })

  it('prints the lifetime value cards as whole numbers', () => {
    expect(demoValue('remaining_mean_try', 4049)).toBe('4,049')
    expect(demoValue('remaining_median_try', 0)).toBe('0')
    expect(demoValue('absent_pct', 21)).toBe('21')
    expect(demoValue('top_fifth_pct', 39)).toBe('39')
  })

  it('prints a measure not in the table as before', () => {
    for (const [measure, value] of [
      ['smallest_cluster', 7],
      ['availability', 69.51],
      ['net_profit_try', 1234567],
      ['full_price_str', 52.7],
      ['solve_time_s', 0.5],
    ] as const) {
      expect(demoValue(measure, value), measure).toBe(value.toLocaleString('en-GB'))
    }
  })
})

// The two checks below read the Demo component. On the Turkish site they
// checked exact Turkish label strings; here they check only that a label key
// exists, so that the label wording stays the UI's to choose.
describe('Demo.astro', () => {
  it('gives the broken-size transfer measures a label', () => {
    // Without a label the reader would see a raw key such as 'net_gap_mtry'.
    const source = readFileSync(DEMO, 'utf8')
    for (const measure of [
      'net_gap_mtry',
      'broken_size_gap',
      'received_sold_pct',
      'incremental_sales_pct',
    ]) {
      expect(source, measure).toMatch(new RegExp(`\\b${measure}: ['"][^'"]+['"]`))
    }
  })

  it('prints the value with this formatter', () => {
    const source = readFileSync(DEMO, 'utf8')
    expect(source).toMatch(/import \{ demoValue \} from ['"]\.\.\/lib\/demoFormat['"]/)
    expect(source).toMatch(/demoValue\(/)
    expect(source).not.toMatch(/\.toLocaleString\(/)
  })
})
