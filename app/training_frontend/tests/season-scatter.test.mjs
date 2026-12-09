import test from 'node:test'
import assert from 'node:assert/strict'
import { seasonScatterData } from '../src/seasonScatter.js'

test('plots completed team standings and computes Pearson correlation', () => {
  const data = seasonScatterData([
    { team_id: 'a', name: 'A', games: 4, net_points_per_100: -10, win_percentage: 25 },
    { team_id: 'b', name: 'B', games: 4, net_points_per_100: 0, win_percentage: 50 },
    { team_id: 'c', name: 'C', games: 4, net_points_per_100: 10, win_percentage: 75 },
    { team_id: 'd', name: 'D', games: 0, net_points_per_100: null, win_percentage: null },
  ])
  assert.equal(data.points.length, 3)
  assert.equal(data.correlation, 1)
  assert.equal(data.line.slope, 2.5)
  assert.equal(data.line.intercept, 50)
  assert.ok(data.xMin < -10 && data.xMax > 10)
})

test('handles unavailable and constant values without inventing correlation', () => {
  assert.equal(seasonScatterData([]).correlation, null)
  const rows = [0, 1].map(i => ({ team_id: String(i), name: String(i), games: 1, net_points_per_100: 0, win_percentage: i * 100 }))
  const result = seasonScatterData(rows)
  assert.equal(result.correlation, null)
  assert.equal(result.line, null)
  assert.ok(result.xMin < result.xMax)
})
