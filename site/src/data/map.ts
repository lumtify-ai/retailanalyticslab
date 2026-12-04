// site/src/data/map.ts
//
// The single source of the site's own map, derived from Lumtify's retail
// planning map: https://www.lumtify.com/perakende-planlama/
// The split into phases and the list of algorithms depart from Lumtify's by
// the owner's decision (spec §0.1 items 8 and 10).
//
// Order, name and slug live here; no other file repeats them. English names
// and slugs come from glossary/site.tsv. Stage slugs are **permanent** —
// stages without articles are fixed now too, so that the name is not argued
// over when the first article arrives. Algorithm ids never reach a URL; they
// are only referred to from series frontmatter.
//
// If Lumtify's map changes (a stage is added, a name changes) only this file
// is updated. If the slug of a stage that has a live page changes, a line in
// `public/_redirects` is mandatory — otherwise old links return 404.

/** A planning algorithm: display name and the id used in series frontmatter. */
export type Algorithm = { id: string; name: string }

/** One stage of the map: permanent number, permanent slug, name and algorithms. */
export type Stage = { no: number; slug: string; name: string; algorithms: Algorithm[] }

/**
 * The map's three phases. The first two are the two sides of the season
 * axis; the third holds processes that do not sit on that axis but feed data
 * into every decision (spec §0.1 item 8).
 */
export type PhaseSlug = 'pre-season' | 'in-season' | 'other-processes'

export type Phase = { slug: PhaseSlug; name: string; stages: Stage[] }

export const MAP: Phase[] = [
  {
    slug: 'pre-season',
    name: 'Pre-season',
    stages: [
      {
        no: 1,
        slug: 'mfp',
        name: 'Merchandise Financial Planning (MFP)',
        algorithms: [{ id: 'long-range-demand', name: 'Long-range demand forecast (macro)' }],
      },
      {
        no: 2,
        slug: 'range-plan',
        name: 'Range Plan',
        algorithms: [{ id: 'life-cycle-curve', name: 'Product life cycle curve forecasting' }],
      },
      {
        no: 3,
        slug: 'product-strategy',
        name: 'Product strategy',
        algorithms: [{ id: 'trend-tracking', name: 'Consumer trend tracking' }],
      },
      {
        no: 4,
        slug: 'collection',
        name: 'Collection development',
        algorithms: [
          { id: 'design-suggestion', name: 'AI product design suggestions' },
          { id: 'product-performance', name: 'Product performance forecasting' },
          { id: 'sku-rationalisation', name: 'SKU rationalisation' },
        ],
      },
      {
        no: 5,
        slug: 'assortment',
        name: 'Assortment Planning',
        algorithms: [
          { id: 'initial-pricing', name: 'Initial price setting' },
          { id: 'mid-range-demand', name: 'Mid-range demand forecast' },
          { id: 'size-prepack', name: 'Size analysis (prepack optimisation)' },
        ],
      },
      {
        no: 6,
        slug: 'store-clustering',
        name: 'Store clustering',
        algorithms: [{ id: 'store-grouping', name: 'Store grouping with machine learning' }],
      },
    ],
  },
  {
    slug: 'in-season',
    name: 'In-season',
    stages: [
      {
        no: 7,
        slug: 'allocation',
        name: 'Allocation',
        algorithms: [
          { id: 'initial-allocation', name: 'Automated initial allocation' },
          { id: 'strategy-suggestion', name: 'Strategy recommendation models' },
        ],
      },
      {
        no: 8,
        slug: 'replenishment',
        name: 'Replenishment',
        algorithms: [{ id: 'forecast-replenishment', name: 'Forecast-based automated replenishment' }],
      },
      {
        no: 9,
        slug: 'rpt',
        name: 'Repeat orders (RPT)',
        algorithms: [{ id: 'repeat-order-quantity', name: 'Repeat-order need and quantity' }],
      },
      {
        no: 10,
        slug: 'transfer',
        name: 'Store-to-store transfers',
        algorithms: [
          { id: 'block-transfer', name: 'Block transfer' },
          { id: 'broken-size-transfer', name: 'Broken-size transfer (consolidation)' },
          { id: 'opening-closing-transfer', name: 'Store opening and closing transfers' },
        ],
      },
      {
        no: 11,
        slug: 'markdown',
        name: 'Markdowns, promotions and campaigns',
        algorithms: [
          { id: 'price-elasticity', name: 'Price elasticity model' },
          { id: 'markdown', name: 'Markdown optimisation' },
        ],
      },
    ],
  },
  {
    slug: 'other-processes',
    name: 'Other processes',
    stages: [
      {
        no: 12,
        slug: 'sourcing',
        name: 'Sourcing and production',
        algorithms: [{ id: 'supplier-performance', name: 'Supplier performance and selection' }],
      },
      {
        no: 13,
        slug: 'business-intelligence',
        name: 'Business intelligence and analytics',
        algorithms: [
          { id: 'lost-sales', name: 'Stockouts and lost sales' },
          { id: 'broken-sizes-slow-stock', name: 'Broken sizes and slow-moving stock analysis' },
          { id: 'algorithm-success', name: 'Measuring algorithm success' },
        ],
      },
      {
        no: 14,
        slug: 'warehousing',
        name: 'Warehousing and logistics',
        algorithms: [
          { id: 'network-design', name: 'Network design optimisation' },
          { id: 'warehouse-layout', name: 'Warehouse layout optimisation' },
          { id: 'warehouse-picking', name: 'Warehouse picking optimisation' },
          { id: 'routing', name: 'Route optimisation' },
          { id: 'returns-packing', name: 'Returns packing optimisation' },
        ],
      },
      {
        no: 15,
        slug: 'crm',
        name: 'CRM and customer analytics',
        algorithms: [
          { id: 'customer-segmentation', name: 'Customer segmentation' },
          { id: 'customer-churn', name: 'Customer churn prediction' },
          { id: 'ltv', name: 'Customer lifetime value (LTV) forecasting' },
          { id: 'product-recommendation', name: 'Product recommendation systems' },
          { id: 'product-ranking', name: 'Product ranking' },
          { id: 'review-classification', name: 'Review classification' },
        ],
      },
    ],
  },
]

/**
 * Names that cannot be a stage slug at the root: the three phase slugs (each
 * has its own page), `foundations` (the off-map shelf), and the other
 * collection roots of the content tree (`glossary`, `cast`, `dataset`). If a
 * stage collided with one of them, two meanings would share one path and
 * Astro would silently build the wrong page.
 */
export const RESERVED_ROOT_NAMES: readonly string[] = [
  'pre-season',
  'in-season',
  'other-processes',
  'foundations',
  'glossary',
  'cast',
  'dataset',
]

/** The off-map shelf; it has an area file but is not a stage (see RESERVED_ROOT_NAMES). */
export const FOUNDATIONS = 'foundations'

/** Finds the stage with this slug and the phase it belongs to. */
export function findStage(slug: string): { phase: Phase; stage: Stage } | undefined {
  for (const phase of MAP) {
    const stage = phase.stages.find((s) => s.slug === slug)
    if (stage) return { phase, stage }
  }
  return undefined
}

/** Finds the algorithm with this id, the stage it sits in and the phase. */
export function findAlgorithm(
  id: string,
): { phase: Phase; stage: Stage; algorithm: Algorithm } | undefined {
  for (const phase of MAP) {
    for (const stage of phase.stages) {
      const algorithm = stage.algorithms.find((a) => a.id === id)
      if (algorithm) return { phase, stage, algorithm }
    }
  }
  return undefined
}

/**
 * The season axis, in order: Pre-season ends, In-season begins. Other
 * processes do not sit on this axis (see PhaseSlug). The home page's process
 * line joins a phase row that continues the axis to the next one
 * (ProcessLine.astro).
 */
export const SEASON_AXIS: readonly PhaseSlug[] = ['pre-season', 'in-season']

/** True if the phase after `phase` directly follows it on the season axis. */
export function axisContinues(phase: Phase, next: Phase | undefined): boolean {
  if (!next) return false
  const i = SEASON_AXIS.indexOf(phase.slug)
  return i !== -1 && SEASON_AXIS[i + 1] === next.slug
}
