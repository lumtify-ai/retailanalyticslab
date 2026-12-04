// site/src/lib/areaTitle.ts
import { findStage } from '../data/map'

/** A stage area's title comes from the map; Foundations' from frontmatter. */
export function areaTitle(areaId: string, data: { title?: string }): string {
  const found = findStage(areaId)
  if (found) return found.stage.name
  if (data.title) return data.title
  throw new Error(
    `Area "${areaId}" is not a stage on the map and has no title in its frontmatter ` +
      `(src/content/area/${areaId}.md). If it is a stage, it must have the same name as ` +
      `the slug in src/data/map.ts; if it is an off-map shelf, it must set title.`,
  )
}
