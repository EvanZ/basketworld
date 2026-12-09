export function actualWinRate(wins, games) {
  return games > 0 ? wins / games : null
}

// Standardize the opponent roster mix instead of rewarding easier PFSP schedules.
export function rosterRankings(report, mode = 0) {
  if (!report?.available || !report.teams?.length) return []
  const total = values => values.reduce((sum, value) => sum + value, 0)
  const rows = report.teams.map((team, index) => {
    const games = report.completed_games[mode][index]
    const wins = total(report.wins[mode][index])
    const ties = total(report.ties[mode][index])
    const played = total(games)
    return {
      ...team, games: played, wins, ties, losses: played - wins - ties,
      actualWinRate: actualWinRate(wins, played),
      estimate: played > 0 ? total(report.win_scores[mode][index]) / report.teams.length : null,
      coverage: games.filter(count => count > 0).length,
      evidence: total(report.weighted_evidence[mode][index]),
    }
  }).sort((a, b) => (b.estimate ?? -1) - (a.estimate ?? -1) || a.name.localeCompare(b.name))
  let rank = null
  return rows.map((row, index) => {
    if (row.estimate === null) return { ...row, rank: null }
    if (index === 0 || Math.abs(row.estimate - rows[index - 1].estimate) > 1e-12) rank = index + 1
    return { ...row, rank }
  })
}
