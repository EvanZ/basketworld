<script setup>
import { computed, ref } from 'vue'
import { rosterRankings } from './rosterRankings'
const props = defineProps({ report: { type: Object, required: true }, mode: { type: Number, default: 0 } })
const sortKey = ref('rank'), direction = ref(1)
const rows = computed(() => rosterRankings(props.report, props.mode).sort((a, b) => {
  const x = a[sortKey.value], y = b[sortKey.value]
  if (x === null || y === null) return x === y ? a.name.localeCompare(b.name) : x === null ? 1 : -1
  return direction.value * (typeof x === 'string' ? x.localeCompare(y) : x - y) || a.name.localeCompare(b.name)
}))
const hasResults = computed(() => rows.value.some(row => row.games > 0))
const estimateHelp = 'Average estimated win score across all league opponents, weighted equally. Each matchup uses recent results with decaying evidence and a neutral 50% prior; ties count as half a win. Historical opponent checkpoints affect the estimate.'
const columns = [
  { key: 'rank', label: 'Rank' }, { key: 'name', label: 'Team' },
  { key: 'estimate', label: 'Estimated win score', title: estimateHelp },
  { key: 'actualWinRate', label: 'Actual win %', title: 'Cumulative wins divided by completed league-versus-league games. Ties are not wins.' },
  { key: 'wins', label: 'W' }, { key: 'losses', label: 'L' }, { key: 'ties', label: 'T' },
  { key: 'games', label: 'Games' }, { key: 'coverage', label: 'Opponents faced' },
  { key: 'evidence', label: 'Weighted evidence' },
]
function sort(key) {
  if (sortKey.value === key) direction.value *= -1
  else { sortKey.value = key; direction.value = ['rank', 'name'].includes(key) ? 1 : -1 }
}
</script>

<template>
  <section class="training-rankings">
    <h4>Training team rankings · {{ mode === 0 ? 'sampled' : 'deterministic' }} opponents</h4>
    <p>Ranks each roster as the learner against an equally weighted mix of all league rosters, including itself. Uses the current PFSP matchup estimates: ties count as half a win, with a {{ report.config.roster_pfsp_half_life_updates }}-update evidence half-life and a neutral prior.</p>
    <p>Actual win % is cumulative wins divided by completed games; ties are not wins. W–L–T and games are learner-side results against league rosters. Fresh opponents are excluded. Historical policy strength still affects these training rankings; they are not season standings or isolated roster-strength ratings.</p>
    <p v-if="!hasResults">No completed league-versus-league games for this action mode yet. Teams are unranked.</p>
    <div class="ranking-scroll"><table>
      <thead><tr><th v-for="column in columns" :key="column.key" :title="column.title" :aria-sort="sortKey === column.key ? (direction === 1 ? 'ascending' : 'descending') : 'none'"><button @click="sort(column.key)">{{ column.label }} {{ sortKey === column.key ? (direction === 1 ? '↑' : '↓') : '' }}</button></th></tr></thead>
      <tbody><tr v-for="row in rows" :key="row.id">
        <td>{{ row.rank ?? '—' }}</td><td>{{ row.name }}</td>
        <td :title="estimateHelp">{{ row.estimate === null ? '—' : `${(100 * row.estimate).toFixed(1)}%` }} <small v-if="row.games > 0 && row.coverage < report.teams.length">(partial coverage)</small></td>
        <td>{{ row.actualWinRate === null ? '—' : `${(100 * row.actualWinRate).toFixed(1)}%` }}</td>
        <td>{{ row.wins.toLocaleString() }}</td><td>{{ row.losses.toLocaleString() }}</td><td>{{ row.ties.toLocaleString() }}</td>
        <td>{{ row.games.toLocaleString() }}</td><td>{{ row.coverage }}/{{ report.teams.length }}</td><td>{{ row.evidence.toFixed(1) }}</td>
      </tr></tbody>
    </table></div>
    <p class="note">Unseen matchups contribute the 50% prior. Teams with no games are unranked. Weighted evidence excludes prior pseudo-games and is not a confidence interval.</p>
  </section>
</template>

<style scoped>
h4 { margin: 1rem 0 .5rem; }
p { font-size: .9rem; }
.ranking-scroll { overflow: auto; max-height: 28rem; }
table { width: 100%; border-collapse: collapse; }
th, td { text-align: left; padding: .45rem; font-size: .9rem; border-bottom: 1px solid #64748b33; }
td { white-space: nowrap; }
th button { padding: 0; font: inherit; font-size: .85rem; color: inherit; background: transparent; border: 0; cursor: pointer; }
small, .note { opacity: .75; }
.training-rankings { margin-bottom: 1.5rem; }
</style>
