// site/tests/counter.test.ts
import { describe, expect, it } from 'vitest'
import { counterResponse } from '../worker/index'

// 5 November 2026, 15:00 in Istanbul. The Istanbul day starts at 21:00 UTC.
const NOW = Date.UTC(2026, 10, 5, 12)
const TODAY = new Date(Date.UTC(2026, 10, 4, 21)).toUTCString()
const YESTERDAY = new Date(Date.UTC(2026, 10, 3, 21)).toUTCString()

const PAGE = 'https://retailanalyticslab.com/glossary/'

function request(
  headers: Record<string, string> = { Referer: PAGE },
  method = 'GET',
  path = '/counter.gif',
) {
  const r = new Request('https://retailanalyticslab.com' + path, { method, headers })
  return Object.assign(r, { cf: { country: 'GB', asOrganization: 'British Telecommunications PLC' } })
}

/** Equivalent of a real binding that collects the data points written. */
function environment() {
  const written: { blobs: string[]; doubles: number[]; indexes: string[] }[] = []
  return {
    written,
    env: {
      COUNTER: { writeDataPoint: (p: (typeof written)[number]) => void written.push(p) },
      ASSETS: { fetch: async () => new Response('asset') },
    },
  }
}

const run = (r: Request, env: unknown, now = NOW) => counterResponse(r as never, env as never, now)

describe('counter image', () => {
  it("answers a browser's first request with a 1x1 GIF", async () => {
    const { env } = environment()
    const response = await run(request(), env)
    expect(response.status).toBe(200)
    expect(response.headers.get('Content-Type')).toBe('image/gif')
    const body = new Uint8Array(await response.arrayBuffer())
    expect(new TextDecoder().decode(body.slice(0, 6))).toBe('GIF89a')
  })

  it('ties the cache to revalidation so the browser asks again on every page', async () => {
    const { env } = environment()
    const response = await run(request(), env)
    expect(response.headers.get('Cache-Control')).toBe('private, no-cache')
    expect(response.headers.get('Last-Modified')).toBe(TODAY)
  })

  it('is not indexed and is closed to type sniffing', async () => {
    const { env } = environment()
    const response = await run(request(), env)
    expect(response.headers.get('X-Robots-Tag')).toBe('noindex')
    expect(response.headers.get('X-Content-Type-Options')).toBe('nosniff')
  })
})

describe('unique counting (cookieless)', () => {
  it('a browser that has never visited counts as both first today and first ever', async () => {
    const { env, written } = environment()
    await run(request(), env)
    expect(written[0].doubles).toEqual([1, 1])
  })

  it('a browser returning the same day gets a 304 and only a view is written', async () => {
    const { env, written } = environment()
    const response = await run(request({ Referer: PAGE, 'If-Modified-Since': TODAY }), env)
    expect(response.status).toBe(304)
    expect(await response.arrayBuffer()).toHaveProperty('byteLength', 0)
    expect(response.headers.get('Last-Modified')).toBe(TODAY)
    expect(written[0].doubles).toEqual([0, 0])
  })

  it('a browser returning from an earlier day counts as first today but not first ever', async () => {
    const { env, written } = environment()
    const response = await run(request({ Referer: PAGE, 'If-Modified-Since': YESTERDAY }), env)
    expect(response.status).toBe(200)
    expect(response.headers.get('Last-Modified')).toBe(TODAY)
    expect(written[0].doubles).toEqual([1, 0])
  })

  it('the day boundary follows Istanbul time', async () => {
    // Still 21:30 on 5 November in UTC, 00:30 on 6 November in Istanbul: a new day.
    const { env, written } = environment()
    const response = await run(
      request({ Referer: PAGE, 'If-Modified-Since': TODAY }),
      env,
      Date.UTC(2026, 10, 5, 21, 30),
    )
    expect(response.status).toBe(200)
    expect(written[0].doubles).toEqual([1, 0])
  })

  it('treats an unreadable date header as never visited', async () => {
    const { env, written } = environment()
    await run(request({ Referer: PAGE, 'If-Modified-Since': 'sometime yesterday' }), env)
    expect(written[0].doubles).toEqual([1, 1])
  })
})

describe('channel tag', () => {
  // The ?k=linkedin added to a shared link stays in the URL of the page the
  // reader landed on. The site uses Referrer-Policy:
  // strict-origin-when-cross-origin, so a same-site image request carries the
  // URL with its query; the counter reads the tag from there. The page field
  // is still written without the query.
  const channel = async (referer: string) => {
    const { env, written } = environment()
    await run(request({ Referer: referer }), env)
    return written[0].blobs[5]
  }

  it('writes the k tag to the sixth field, and the page field stays without a query', async () => {
    const { env, written } = environment()
    await run(request({ Referer: PAGE + '?k=linkedin' }), env)
    expect(written[0].blobs[0]).toBe('/glossary/')
    expect(written[0].blobs[5]).toBe('linkedin')
  })

  it('reads utm_source if there is no k; with both, k wins', async () => {
    expect(await channel(PAGE + '?utm_source=Newsletter')).toBe('newsletter')
    expect(await channel(PAGE + '?k=kaggle&utm_source=newsletter')).toBe('kaggle')
  })

  it('the channel is empty on an untagged page and for a request from another site', async () => {
    expect(await channel(PAGE)).toBe('')
    expect(await channel('https://elsewhere.example/glossary/?k=linkedin')).toBe('')
  })

  it('cleans the tag: lower case, only letters, digits, dot, hyphen and underscore, at most 32 characters', async () => {
    expect(await channel(PAGE + '?k=LinkedIn%3Cscript%3E')).toBe('linkedinscript')
    expect(await channel(PAGE + '?k=hacker_news.2-a')).toBe('hacker_news.2-a')
    expect(await channel(PAGE + '?k=' + 'a'.repeat(100))).toHaveLength(32)
    expect(await channel(PAGE + '?k=%C3%A7%C4%B1')).toBe('')
  })
})

describe('data point written', () => {
  it('writes page, country, network, browser and request type in a fixed order', async () => {
    const { env, written } = environment()
    await run(
      request({ Referer: PAGE, 'User-Agent': 'Mozilla/5.0 Test', 'Sec-Fetch-Dest': 'image' }),
      env,
    )
    expect(written[0].blobs).toEqual([
      '/glossary/',
      'GB',
      'British Telecommunications PLC',
      'Mozilla/5.0 Test',
      'image',
      '',
    ])
    expect(written[0].indexes).toEqual(['/glossary/'])
  })

  it('writes the IP address to no field', async () => {
    const { env, written } = environment()
    await run(
      request({ Referer: PAGE, 'CF-Connecting-IP': '203.0.113.7', 'X-Real-IP': '203.0.113.7' }),
      env,
    )
    expect(JSON.stringify(written[0])).not.toContain('203.0.113.7')
  })

  it("drops the query part of the page's URL", async () => {
    const { env, written } = environment()
    await run(request({ Referer: PAGE + '?utm_source=mail&name=ali' }), env)
    expect(written[0].blobs[0]).toBe('/glossary/')
  })

  it('writes a request from another site or without a referer as having no page', async () => {
    const { env, written } = environment()
    await run(request({ Referer: 'https://elsewhere.example/glossary/' }), env)
    await run(request({}), env)
    expect(written.map((p) => p.blobs[0])).toEqual(['', ''])
    // Analytics Engine cannot use an empty index as a sampling key.
    expect(written.map((p) => p.indexes[0])).toEqual(['none', 'none'])
  })

  it('caps long values: index 96 bytes, browser 512 characters', async () => {
    const { env, written } = environment()
    await run(
      request({
        Referer: `https://retailanalyticslab.com/${'a'.repeat(300)}/`,
        'User-Agent': 'b'.repeat(2000),
      }),
      env,
    )
    expect(written[0].indexes[0]).toHaveLength(96)
    expect(written[0].blobs[3]).toHaveLength(512)
  })

  it('returns the image even if the write fails', async () => {
    const response = await run(request(), {
      COUNTER: {
        writeDataPoint: () => {
          throw new Error('could not write')
        },
      },
    })
    expect(response.status).toBe(200)
  })
})

describe('routing', () => {
  it('leaves paths other than the counter to the assets, without counting', async () => {
    const { env, written } = environment()
    const response = await run(request({}, 'GET', '/glossary/'), env)
    expect(await response.text()).toBe('asset')
    expect(written).toEqual([])
  })

  it('answers a HEAD request but does not count it', async () => {
    const { env, written } = environment()
    const response = await run(request({}, 'HEAD'), env)
    expect(response.status).toBe(200)
    expect(written).toEqual([])
  })

  it('rejects other methods', async () => {
    const { env, written } = environment()
    const response = await run(request({}, 'POST'), env)
    expect(response.status).toBe(405)
    expect(written).toEqual([])
  })
})
