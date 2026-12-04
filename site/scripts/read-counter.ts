// site/scripts/read-counter.ts
//
// The visit counter's report: `npm run counter` or `npm run counter -- 7`.
// Needs the environment variables CLOUDFLARE_ACCOUNT_ID and
// CLOUDFLARE_API_TOKEN, the token with "Account Analytics Read" permission.
import { query, summarise, type Row } from './counterSummary'

const account = process.env.CLOUDFLARE_ACCOUNT_ID
const token = process.env.CLOUDFLARE_API_TOKEN
if (!account || !token) {
  console.error('CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN must be set.')
  process.exit(1)
}

const days = Number(process.argv[2] ?? 30)
const response = await fetch(
  `https://api.cloudflare.com/client/v4/accounts/${account}/analytics_engine/sql`,
  { method: 'POST', headers: { Authorization: `Bearer ${token}` }, body: query(days) },
)
if (!response.ok) {
  console.error(`Query rejected (${response.status}): ${await response.text()}`)
  process.exit(1)
}

// The SQL API may return numbers as strings in JSON; all go through Number.
const { data } = (await response.json()) as { data: Record<string, string | number>[] }
const rows: Row[] = data.map((d) => ({
  day: Number(d.day),
  page: String(d.page),
  country: String(d.country),
  network: String(d.network),
  userAgent: String(d.userAgent),
  requestType: String(d.requestType),
  views: Number(d.views),
  uniques: Number(d.uniques),
  newVisitors: Number(d.newVisitors),
  channel: String(d.channel ?? ''),
}))

const summary = summarise(rows)

console.log(`\nLast ${days} days, human estimate (bots filtered out)\n`)
console.log('Day         Unique browsers   New        Views')
for (const d of summary.days) {
  console.log(
    `${d.day}  ${String(d.uniques).padStart(15)}  ${String(d.newVisitors).padStart(4)}  ${String(d.views).padStart(11)}`,
  )
}
console.log(
  `Total       ${String(summary.total.uniques).padStart(15)}  ${String(summary.total.newVisitors).padStart(4)}  ${String(summary.total.views).padStart(11)}`,
)
console.log('\n"Unique" counts each browser once a day; summed over days, the same person is counted several times.')
console.log('"New" is a browser visiting the site for the first time; it does not count a returning reader, and counts again a reader who clears the cache or opens a private window.')

console.log('\nMost read pages')
for (const [page, n] of summary.pages.slice(0, 15)) {
  console.log(`${String(n).padStart(6)}  ${page}`)
}

console.log('\nCountries')
for (const [country, n] of summary.countries.slice(0, 10)) {
  console.log(`${String(n).padStart(6)}  ${country || '(unknown)'}`)
}

console.log('\nExcluded views')
for (const [reason, n] of Object.entries(summary.excluded)) {
  console.log(`${String(n).padStart(6)}  ${reason}`)
}
