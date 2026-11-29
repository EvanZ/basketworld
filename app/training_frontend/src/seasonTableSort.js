export function toggleSort(current, key, ascending = false) {
  return {key, direction: current.key === key
    ? (current.direction === 'asc' ? 'desc' : 'asc')
    : (ascending ? 'asc' : 'desc')}
}

export function sortRows(rows, sort, valueFor) {
  const missing = value => value == null || (typeof value === 'number' && !Number.isFinite(value))
  return [...rows].sort((a, b) => {
    const first = valueFor(a, sort.key), second = valueFor(b, sort.key)
    // Unavailable values stay at the bottom in either direction.
    if (missing(first) !== missing(second)) return missing(first) ? 1 : -1
    const comparison = missing(first) ? 0 : typeof first === 'string'
      ? first.localeCompare(second, undefined, {numeric: true}) : first - second
    return comparison * (sort.direction === 'asc' ? 1 : -1)
      || (a.name || '').localeCompare(b.name || '')
      || String(a.player_id || a.team_id || '').localeCompare(String(b.player_id || b.team_id || ''))
  })
}
