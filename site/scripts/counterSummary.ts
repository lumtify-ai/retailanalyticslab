// site/scripts/counterSummary.ts
//
// The pure part that turns counter data into a readable summary; the network
// work is in read-counter.ts. Filtering happens here, at read time: the Worker
// keeps the raw record, so when a rule changes, past data can be read again
// under the new rule.

export interface Row {
  /** Istanbul day since the start of 1970 (the Worker counts in Istanbul days). */
  day: number
  page: string
  country: string
  network: string
  userAgent: string
  requestType: string
  views: number
  uniques: number
  newVisitors: number
  /** The `?k=` tag of a shared link; empty for an untagged visit. */
  channel: string
}

const BOT =
  /bot\b|bot\/|crawl|spider|slurp|headless|lighthouse|pagespeed|inspectiontool|iubenda|semrush|ahrefs|bytespider|gptbot|claude|perplexity|facebookexternalhit|curl|wget|python|httpclient|okhttp|java\/|go-http|node-fetch|axios|scrapy/i

// Chrome updates itself; a version below 100 (pre-2022) is a strong sign that
// the user agent is fake. On the Turkish site, 2026-11, most of the
// "Chrome/89 HUAWEI" traffic seen in the dashboard came from the same Chinese
// address blocks.
const OLD_CHROME_THRESHOLD = 100

// Akamai, Cloudflare and Fastly are left out on purpose: iCloud Private Relay
// (Safari) exits appear from these networks, and the reader there is a real
// person.
const DATA_CENTRE =
  /amazon|google|microsoft|digitalocean|alibaba|tencent|huawei cloud|ovh|hetzner|linode|vultr|choopa|oracle|contabo|leaseweb|m247|scaleway|datacamp|hostinger/i

export type Reason = 'no page' | 'not an image' | 'bot' | 'old Chrome' | 'data centre'

/** Why a row does not count as human traffic, or null if it does. */
export function exclusionReason(r: Row): Reason | null {
  if (!r.page) return 'no page'
  // Old browsers that do not send the Sec-Fetch header are not excluded.
  if (r.requestType && r.requestType !== 'image') return 'not an image'
  if (!r.userAgent || BOT.test(r.userAgent)) return 'bot'
  const chrome = r.userAgent.match(/Chrome\/(\d+)/)
  if (chrome && Number(chrome[1]) < OLD_CHROME_THRESHOLD) return 'old Chrome'
  if (DATA_CENTRE.test(r.network)) return 'data centre'
  return null
}

function ranked(counts: Map<string, number>): [string, number][] {
  return [...counts].sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]))
}

function add(counts: Map<string, number>, key: string, n: number): void {
  counts.set(key, (counts.get(key) ?? 0) + n)
}

export function summarise(rows: Row[]) {
  const days = new Map<number, { views: number; uniques: number; newVisitors: number }>()
  const pages = new Map<string, number>()
  const countries = new Map<string, number>()
  const channels = new Map<string, number>()
  const excluded: Partial<Record<Reason, number>> = {}
  const total = { views: 0, uniques: 0, newVisitors: 0 }

  for (const r of rows) {
    const reason = exclusionReason(r)
    if (reason) {
      excluded[reason] = (excluded[reason] ?? 0) + r.views
      continue
    }
    const day = days.get(r.day) ?? { views: 0, uniques: 0, newVisitors: 0 }
    for (const target of [day, total]) {
      target.views += r.views
      target.uniques += r.uniques
      target.newVisitors += r.newVisitors
    }
    days.set(r.day, day)
    add(pages, r.page, r.views)
    add(countries, r.country, r.views)
    add(channels, r.channel, r.views)
  }

  return {
    days: [...days]
      .sort((a, b) => a[0] - b[0])
      .map(([day, d]) => ({
        day: new Date(day * 86_400_000).toISOString().slice(0, 10),
        ...d,
      })),
    total,
    pages: ranked(pages),
    countries: ranked(countries),
    channels: ranked(channels),
    excluded,
  }
}

/** Raw rows of the last `days` days. Capped at 92 because data is kept for three months. */
export function query(days: number): string {
  if (!Number.isInteger(days) || days < 1 || days > 92) {
    throw new Error(`The number of days must be a whole number from 1 to 92: ${days}`)
  }
  // `+ 10800` shifts timestamps to Istanbul time (UTC+3) before cutting days,
  // the same day boundary the Worker uses (worker/index.ts).
  return `
    SELECT
      intDiv(toUInt32(timestamp) + 10800, 86400) AS day,
      blob1 AS page,
      blob2 AS country,
      blob3 AS network,
      blob4 AS userAgent,
      blob5 AS requestType,
      blob6 AS channel,
      SUM(_sample_interval) AS views,
      SUM(_sample_interval * double1) AS uniques,
      SUM(_sample_interval * double2) AS newVisitors
    FROM retaillab_counter
    WHERE timestamp > NOW() - INTERVAL '${days}' DAY
    GROUP BY day, page, country, network, userAgent, requestType, channel
    LIMIT 100000
    FORMAT JSON`
}
