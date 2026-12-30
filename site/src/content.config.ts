import { defineCollection } from 'astro:content'
import { glob } from 'astro/loaders'
import { z } from 'astro/zod'
import { DEFINITION_MIN_LENGTH } from './lib/treeShape'

const area = defineCollection({
  loader: glob({ pattern: '**/*.md', base: './src/content/area' }),
  schema: z.object({
    // A stage area's title and order come from the map (src/data/map.ts);
    // repeated in frontmatter, the two would drift apart over time. Only the
    // off-map shelf (foundations) carries its own title. Read it through
    // src/lib/areaTitle.ts, never data.title directly.
    title: z.string().optional(),
    // The <title> shown in search results. The H1 and the breadcrumbs keep the
    // map's name; this field only carries the searched question (e.g. "What
    // is a repeat order?") into the title.
    searchTitle: z.string().optional(),
    // The first paragraph opens straight with the definition; a page that
    // opens with a story does not get quoted. Without a minimum an empty
    // string passed; the tree validation applies the same floor
    // (src/lib/treeShape.ts).
    definition: z.string().min(DEFINITION_MIN_LENGTH),
  }),
})

const series = defineCollection({
  loader: glob({ pattern: '**/*.md', base: './src/content/series' }),
  schema: z.object({
    title: z.string(),
    area: z.string(),
    summary: z.string(),
    // Algorithm ids from the map (src/data/map.ts): the ones the series builds
    // and that sit in its own stage. Algorithms the series only mentions are
    // listed nowhere (spec §0.1 item 7).
    algorithms: z.array(z.string()).min(1),
    demo: z.boolean().default(false),
    // The demo page's description (the meta description and the sentence under
    // the title): the series' question and what the reader chooses in the demo.
    // Every series with a demo carries one (src/pages/[area]/[series]/demo.astro);
    // a shared template made twenty demo pages look like one page to a search
    // engine.
    demoDescription: z.string().max(220).optional(),
    // Concept series: explainer articles that define a measure; it needs no
    // story or results article (src/lib/validate.ts · validateSeriesContent,
    // Ruling R32).
    concept: z.boolean().default(false),
  }),
})

// Area and series are not kept in frontmatter; they come from the file path:
//   article/transfer/block-transfer/the-model.mdx  → area with series
//   article/foundations/product-hierarchy.mdx      → single area
const article = defineCollection({
  loader: glob({ pattern: '**/*.mdx', base: './src/content/article' }),
  schema: z.object({
    title: z.string(),
    type: z.enum(['story', 'explainer', 'technical', 'results']),
    order: z.number().int().positive(),
    summary: z.string().max(300),
    author: z.string(),
    status: z.enum(['published', 'draft']).default('published'),
  }),
})

const glossary = defineCollection({
  loader: glob({ pattern: '**/*.md', base: './src/content/glossary' }),
  schema: z.object({
    term: z.string(),
    short: z.string().max(200), // tooltip text
    // The Turkish `ingilizce` (English name) field is dropped: on this site
    // the term itself is English.
    aliases: z.array(z.string()).default([]),
    // An entry with its own page (/glossary/<term>/). Its rules:
    // src/lib/glossaryPage.ts · validateGlossaryPages.
    page: z.boolean().default(false),
    // The page's <title> and H1; it opens with the searched question
    // ("What is sell-through rate?").
    searchTitle: z.string().optional(),
  }),
})

const cast = defineCollection({
  loader: glob({ pattern: '**/*.md', base: './src/content/cast' }),
  schema: z.object({
    name: z.string(),
    role: z.string(),
    intro: z.string().max(200),
  }),
})

export const collections = { area, series, article, glossary, cast }
