export function seasonScatterData(standings) {
  const points = (standings || []).filter(row => row.games > 0
    && row.net_points_per_100 != null && row.win_percentage != null
    && Number.isFinite(Number(row.net_points_per_100)) && Number.isFinite(Number(row.win_percentage)))
    .map(row => ({ id: row.team_id, name: row.name, games: row.games,
      x: Number(row.net_points_per_100), y: Number(row.win_percentage) }))
  if (!points.length) return { points, correlation: null, line: null, xMin: -1, xMax: 1 }
  const values = points.map(point => point.x)
  const min = Math.min(...values), max = Math.max(...values), padding = Math.max((max - min) * .08, 1)
  const meanX = values.reduce((sum, x) => sum + x, 0) / points.length
  const meanY = points.reduce((sum, point) => sum + point.y, 0) / points.length
  const xx = points.reduce((sum, point) => sum + (point.x - meanX) ** 2, 0)
  const yy = points.reduce((sum, point) => sum + (point.y - meanY) ** 2, 0)
  const xy = points.reduce((sum, point) => sum + (point.x - meanX) * (point.y - meanY), 0)
  return { points, xMin: min - padding, xMax: max + padding,
    correlation: points.length > 1 && xx > 0 && yy > 0 ? xy / Math.sqrt(xx * yy) : null,
    line: points.length > 1 && xx > 0 ? { slope: xy / xx, intercept: meanY - xy / xx * meanX } : null }
}
