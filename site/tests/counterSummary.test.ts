// site/tests/counterSummary.test.ts
import { describe, expect, it } from 'vitest'
import { exclusionReason, query, summarise, type Row } from '../scripts/counterSummary'

const HUMAN = 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/154.0.0.0 Safari/537.36'

function row(changes: Partial<Row> = {}): Row {
  return {
    day: 20762, // 5 November 2026, days since the start of 1970
    page: '/glossary/',
    country: 'GB',
    network: 'British Telecommunications PLC',
    userAgent: HUMAN,
    requestType: 'image',
    views: 1,
    uniques: 1,
    newVisitors: 1,
    channel: '',
    ...changes,
  }
}

describe('exclusionReason', () => {
  it('does not exclude an ordinary browser', () => {
    expect(exclusionReason(row())).toBeNull()
  })

  it('excludes a request that does not come from a page on the site', () => {
    expect(exclusionReason(row({ page: '' }))).toBe('no page')
  })

  it('excludes a request not made for an image, but not an old browser that sends no header', () => {
    expect(exclusionReason(row({ requestType: 'document' }))).toBe('not an image')
    expect(exclusionReason(row({ requestType: '' }))).toBeNull()
  })

  it.each([
    'Mozilla/5.0 (compatible; Googlebot/2.1; +http://www.google.com/bot.html)',
    'Mozilla/5.0 (compatible; Baiduspider-render/2.0)',
    'Mozilla/5.0 Chrome/153.0.0.0 Safari/537.36 (compatible; Google-InspectionTool/1.0)',
    'Mozilla/5.0 (X11; Linux x86_64) HeadlessChrome/120.0.0.0',
    'Mozilla/5.0 Chrome/143.0.0.0 Safari/537.36 iubenda-radar/3.37.0',
    'curl/8.4.0',
    '',
  ])('excludes one that calls itself a bot, or gives no user agent: %s', (userAgent) => {
    expect(exclusionReason(row({ userAgent }))).toBe('bot')
  })

  it('excludes an out-of-date Chrome user agent', () => {
    const old = 'Mozilla/5.0 (Linux; Android 10; HUAWEI P30 Pro) Chrome/89.0.4389.105 Mobile Safari/537.36'
    expect(exclusionReason(row({ userAgent: old }))).toBe('old Chrome')
  })

  it.each(['DIGITALOCEAN-ASN', 'Amazon.com, Inc.', 'Hangzhou Alibaba Advertising Co.,Ltd.', 'OVH SAS'])(
    'excludes a data centre network: %s',
    (network) => {
      expect(exclusionReason(row({ network }))).toBe('data centre')
    },
  )

  it.each(['Akamai International B.V.', 'Cloudflare, Inc.', 'Fastly, Inc.'])(
    'does not count an iCloud Private Relay exit as a data centre: %s',
    (network) => {
      expect(exclusionReason(row({ network }))).toBeNull()
    },
  )
})

describe('summarise', () => {
  it('adds up what remains by day and counts the excluded separately by reason', () => {
    const summary = summarise([
      row({ views: 5, uniques: 2, newVisitors: 1 }),
      row({ day: 20761, views: 3, uniques: 3, newVisitors: 3 }),
      row({ network: 'OVH SAS', views: 7, uniques: 7, newVisitors: 7 }),
      row({ page: '', views: 2, uniques: 2, newVisitors: 2 }),
    ])
    expect(summary.days).toEqual([
      { day: '2026-11-04', views: 3, uniques: 3, newVisitors: 3 },
      { day: '2026-11-05', views: 5, uniques: 2, newVisitors: 1 },
    ])
    expect(summary.total).toEqual({ views: 8, uniques: 5, newVisitors: 4 })
    expect(summary.excluded).toEqual({ 'data centre': 7, 'no page': 2 })
  })

  it('ranks pages and countries by views', () => {
    const summary = summarise([
      row({ page: '/a/', country: 'GB', views: 1 }),
      row({ page: '/b/', country: 'DE', views: 4 }),
      row({ page: '/b/', country: 'GB', views: 2 }),
    ])
    expect(summary.pages).toEqual([
      ['/b/', 6],
      ['/a/', 1],
    ])
    expect(summary.countries).toEqual([
      ['DE', 4],
      ['GB', 3],
    ])
  })

  it('ranks channels by views, counts the untagged too, and leaves out the excluded', () => {
    const summary = summarise([
      row({ channel: 'linkedin', views: 3 }),
      row({ channel: '', views: 1 }),
      row({ channel: 'kaggle', views: 1, network: 'OVH SAS' }),
    ])
    expect(summary.channels).toEqual([
      ['linkedin', 3],
      ['', 1],
    ])
  })

  it('returns an empty summary when there is no data', () => {
    const summary = summarise([])
    expect(summary.days).toEqual([])
    expect(summary.total).toEqual({ views: 0, uniques: 0, newVisitors: 0 })
  })
})

describe('query', () => {
  it('accounts for sampling and cuts the day on Istanbul time', () => {
    const sql = query(30)
    expect(sql).toContain('SUM(_sample_interval)')
    expect(sql).toContain('SUM(_sample_interval * double1)')
    expect(sql).toContain('toUInt32(timestamp) + 10800')
    expect(sql).toContain("INTERVAL '30' DAY")
    expect(sql).toContain('FROM retaillab_counter')
    expect(sql).toContain('FORMAT JSON')
    expect(sql).toContain('blob6 AS channel')
    expect(sql).toMatch(/GROUP BY.*channel/)
  })

  it('rejects an invalid number of days', () => {
    expect(() => query(0)).toThrow()
    expect(() => query(1.5)).toThrow()
    expect(() => query(200)).toThrow()
  })
})
