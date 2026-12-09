import test from 'node:test'
import assert from 'node:assert/strict'
import { actualWinRate, rosterRankings } from '../src/rosterRankings.js'

test('actual win percentage uses wins over completed games', () => {
  assert.equal(actualWinRate(7, 10), .7)
  assert.equal(actualWinRate(0, 10), 0)
  assert.equal(actualWinRate(0, 0), null)
})

function report() {
  return {
    available: true, teams: [{ id: 'a', name: 'A' }, { id: 'b', name: 'B' }],
    win_scores: [[[.9, .3], [.7, .7]], [[.5, .5], [.5, .5]]],
    completed_games: [[[900, 100], [100, 100]], [[0, 0], [0, 0]]],
    wins: [[[810, 30], [65, 70]], [[0, 0], [0, 0]]],
    ties: [[[0, 0], [10, 0]], [[0, 0], [0, 0]]],
    weighted_evidence: [[[90, 10], [20, 30]], [[0, 0], [0, 0]]],
  }
}

test('equal opponent weighting avoids rewarding the easier raw schedule', () => {
  const data = report(), original = JSON.stringify(data)
  const rows = rosterRankings(data)
  assert.deepEqual(rows.map(row => [row.id, row.rank]), [['b', 1], ['a', 2]])
  assert.equal(rows[1].estimate, .6) // A's raw 84% win rate must not be its ranking score.
  assert.equal(rows[1].actualWinRate, .84)
  assert.equal(rows[0].estimate, .7)
  assert.equal(rows[0].wins, 135)
  assert.equal(rows[0].losses, 55)
  assert.equal(rows[0].ties, 10)
  assert.equal(rows[0].games, 200)
  assert.equal(rows[0].actualWinRate, .675) // Ties are not wins.
  assert.equal(rows[0].evidence, 50)
  assert.equal(JSON.stringify(data), original)
})

test('inactive modes do not rank neutral priors as actual results', () => {
  assert.ok(rosterRankings(report(), 1).every(row => row.rank === null && row.estimate === null && row.actualWinRate === null && row.coverage === 0))
  assert.deepEqual(rosterRankings({ available: false }), [])
})

test('unseen opponents retain neutral estimates and equal scores share a rank', () => {
  const data = report()
  data.completed_games[0][0] = [20, 0]
  data.wins[0][0] = [10, 0]
  data.win_scores[0] = [[.9, .5], [.7, .7]]
  const rows = rosterRankings(data)
  assert.deepEqual(rows.map(row => row.rank), [1, 1])
  assert.equal(rows.find(row => row.id === 'a').coverage, 1)
})
