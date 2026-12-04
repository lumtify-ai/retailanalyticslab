// site/worker/index.ts
//
// The site's only server code: a visit counter without JavaScript. The
// invisible <img src="/counter.gif"> on every page comes here; the pages
// themselves never touch this code (wrangler.jsonc, run_worker_first). Most
// bots that fetch the HTML but not the image are therefore not counted.
//
// Unique counting uses no cookie and no IP. The image is `no-cache`, so the
// browser asks again on every page and sends back the date it holds in
// `If-Modified-Since`. That date is "the start of today", the same for
// everyone; it carries nothing personal and only says whether this browser
// has been here earlier today.

const COUNTER_PATH = '/counter.gif'

// A transparent 1x1 GIF. This constant byte array is all that is held at
// module level.
const GIF = Uint8Array.from(atob('R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7'), (c) =>
  c.charCodeAt(0),
)

const DAY_MS = 86_400_000
// The counting day is Istanbul's, as on the Turkish edition, so that the two
// editions' daily figures cover the same hours and the owner reads both on
// one clock. Türkiye has not used daylight saving time since 2016: a fixed
// UTC+3.
const ISTANBUL_OFFSET_MS = 3 * 3_600_000

// Analytics Engine limit: an index is at most 96 bytes. The path arrives
// percent-encoded from the URL parser, so it is ASCII; characters equal bytes.
const INDEX_LIMIT = 96
const USER_AGENT_LIMIT = 512
const CHANNEL_LIMIT = 32

/** Start of the current day in Istanbul (epoch ms). */
function startOfDay(now: number): number {
  return Math.floor((now + ISTANBUL_OFFSET_MS) / DAY_MS) * DAY_MS - ISTANBUL_OFFSET_MS
}

/** URL of the page that requested the image. Null if it is not from this site. */
function pageUrl(request: Request): URL | null {
  const referer = request.headers.get('Referer')
  if (!referer) return null
  try {
    const url = new URL(referer)
    return url.host === new URL(request.url).host ? url : null
  } catch {
    return null
  }
}

/**
 * Channel tag added to a shared link: `?k=linkedin`, otherwise `utm_source`.
 * The parameter name `k` is the Turkish edition's, kept so that the owner tags
 * links the same way on both sites. It stays in the URL of the page the reader
 * landed on; the site uses `Referrer-Policy: strict-origin-when-cross-origin`,
 * so a same-site image request carries the URL with its query
 * (public/_headers). The value is in the reader's hands: it is lower-cased and
 * only ASCII letters, digits, dot, hyphen and underscore are kept.
 */
function channelTag(url: URL | null): string {
  const raw = url?.searchParams.get('k') ?? url?.searchParams.get('utm_source') ?? ''
  return raw
    .toLowerCase()
    .replace(/[^a-z0-9._-]/g, '')
    .slice(0, CHANNEL_LIMIT)
}

function record(request: Request, env: Env, firstToday: boolean, firstEver: boolean): void {
  const url = pageUrl(request)
  const page = url?.pathname ?? ''
  try {
    env.COUNTER.writeDataPoint({
      blobs: [
        page,
        String(request.cf?.country ?? ''),
        String(request.cf?.asOrganization ?? ''),
        (request.headers.get('User-Agent') ?? '').slice(0, USER_AGENT_LIMIT),
        request.headers.get('Sec-Fetch-Dest') ?? '',
        // Added last on the Turkish site: older data points read blob6 as empty.
        channelTag(url),
      ],
      doubles: [firstToday ? 1 : 0, firstEver ? 1 : 0],
      indexes: [page.slice(0, INDEX_LIMIT) || 'none'],
    })
  } catch (error) {
    // A count may be lost, but the page must not show a broken image.
    console.error(JSON.stringify({ event: 'counter_write_failed', error: String(error) }))
  }
}

export async function counterResponse(request: Request, env: Env, now: number): Promise<Response> {
  if (new URL(request.url).pathname !== COUNTER_PATH) return env.ASSETS.fetch(request)

  if (request.method !== 'GET' && request.method !== 'HEAD') {
    return new Response(null, { status: 405, headers: { Allow: 'GET, HEAD' } })
  }

  const today = startOfDay(now)
  const previous = Date.parse(request.headers.get('If-Modified-Since') ?? '')
  const firstEver = Number.isNaN(previous)
  const firstToday = firstEver || previous < today

  if (request.method === 'GET') record(request, env, firstToday, firstEver)

  const headers = {
    'Cache-Control': 'private, no-cache',
    'Last-Modified': new Date(today).toUTCString(),
    'X-Robots-Tag': 'noindex',
    'X-Content-Type-Options': 'nosniff',
  }
  if (!firstToday) return new Response(null, { status: 304, headers })
  return new Response(request.method === 'GET' ? GIF : null, {
    headers: { ...headers, 'Content-Type': 'image/gif' },
  })
}

export default {
  fetch(request: Request, env: Env): Promise<Response> {
    return counterResponse(request, env, Date.now())
  },
} satisfies ExportedHandler<Env>
