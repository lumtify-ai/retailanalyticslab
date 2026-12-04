import { fileURLToPath } from 'node:url'
import { defineConfig } from 'astro/config'
import mdx from '@astrojs/mdx'
import sitemap from '@astrojs/sitemap'
import { unified } from '@astrojs/markdown-remark'
import tailwindcss from '@tailwindcss/vite'
import remarkMath from 'remark-math'
import rehypeKatex from 'rehype-katex'
import {
  draftArticleUrls,
  draftSeriesUrls,
  inactiveStageUrls,
  sitemapFilter,
} from './src/lib/publication.mjs'

// On Windows, new URL().pathname keeps a leading slash before the drive letter
const ARTICLE_ROOT = fileURLToPath(new URL('./src/content/article/', import.meta.url))
const AREA_ROOT = fileURLToPath(new URL('./src/content/area/', import.meta.url))
const SERIES_ROOT = fileURLToPath(new URL('./src/content/series/', import.meta.url))

export default defineConfig({
  site: 'https://retailanalyticslab.com',
  // No language prefix: this site is English only and stays that way. The
  // Turkish edition lives on its own domain (perakendeanalitigi.com), in its
  // own repository and with its own glossary, so an `/en/` prefix here would
  // never pair with a `/tr/` one. The Turkish site dropped its `/tr/` prefix
  // on 2026-08-30 for the same reason.
  integrations: [
    mdx(),
    // Draft articles are built and linked from the series cover, but they are
    // not announced in the sitemap; the same pages also print <meta
    // name="robots" content="noindex"> (src/layouts/Base.astro). The page of an
    // inactive stage (src/pages/[area]/index.astro) and the cover and demo of a
    // series whose articles are all drafts (src/pages/[area]/[series]/) are
    // treated the same way.
    sitemap({
      filter: sitemapFilter([
        ...draftArticleUrls(ARTICLE_ROOT),
        ...inactiveStageUrls(AREA_ROOT, ARTICLE_ROOT),
        ...draftSeriesUrls(SERIES_ROOT, ARTICLE_ROOT),
      ]),
    }),
  ],
  markdown: {
    // markdown.remarkPlugins / rehypePlugins are deprecated in Astro 7; plugins
    // now go to the unified() processor of @astrojs/markdown-remark. Same
    // behaviour, no warning.
    processor: unified({
      remarkPlugins: [remarkMath],
      rehypePlugins: [rehypeKatex],
    }),
  },
  vite: {
    plugins: [tailwindcss()],
    build: {
      // Vite inlines small assets into CSS as base64 data: URIs. One KaTeX
      // font fell under that limit and was blocked by the CSP on the live
      // Turkish site:
      //   Loading the font 'data:font/woff2;base64,...' violates the
      //   following Content Security Policy directive: "font-src 'self'"
      // Rather than loosen the CSP with data:, inlining is switched off, so
      // font-src 'self' stays a meaningful guarantee. The cost is one small
      // request, served with a year-long immutable cache.
      assetsInlineLimit: 0,
    },
  },
})
