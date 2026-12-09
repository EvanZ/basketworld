<script setup>
import { computed, onBeforeUnmount, onMounted, ref } from 'vue'
import { api } from './api'
import TrainingRosterRankings from './TrainingRosterRankings.vue'
import { actualWinRate } from './rosterRankings'
const props = defineProps({ runId: { type: String, required: true } })
const data = ref(null), error = ref(''), learner = ref(0), mode = ref(0)
const sortKey = ref('name'), direction = ref(1)
let timer, busy = false, disposed = false
async function refresh() {
  if (busy) return
  busy = true
  try { const result = await api.rosterMatchmaking(props.runId); if (!disposed) { data.value = result; error.value = '' } }
  catch (e) { if (!disposed) error.value = e.message }
  finally { busy = false }
}
onMounted(() => { refresh(); timer = setInterval(refresh, 5000) })
onBeforeUnmount(() => { disposed = true; clearInterval(timer) })
const rows = computed(() => {
  if (!data.value?.available) return []
  const d = data.value, m = Number(mode.value), a = Number(learner.value)
  return d.teams.map((t, i) => ({ ...t, probability: d.probabilities[m][a][i],
    win: d.win_scores[m][a][i], games: d.completed_games[m][a][i],
    actualWinRate: actualWinRate(d.wins[m][a][i], d.completed_games[m][a][i]),
    evidence: d.weighted_evidence[m][a][i], actual: d.actual_selections[m][a][i], expected: d.expected_selections[m][a][i],
  })).sort((a,b) => {
    const x = a[sortKey.value], y = b[sortKey.value]
    if (x === null || y === null) return x === y ? a.name.localeCompare(b.name) : x === null ? 1 : -1
    return direction.value * (typeof x === 'string' ? x.localeCompare(y) : x - y) || a.name.localeCompare(b.name)
  })
})
function sort(key) { if (sortKey.value === key) direction.value *= -1; else { sortKey.value = key; direction.value = key === 'name' ? 1 : -1 } }
const percent = x => `${(100 * x).toFixed(1)}%`
const name = id => id < 0 ? 'Fresh roster' : data.value.teams[id]?.name || 'Unknown roster'
const checkpoint = info => info?.update_index != null ? `U${info.update_index}` : (info?.source || 'Unknown')
const estimateHelp = 'Estimated score for this matchup using recent results with decaying evidence and a neutral 50% prior. Wins count as 1, ties as 0.5, losses as 0. Results combine the historical opponent checkpoints faced.'
const columns = [{key:'name', label:'Opponent roster'}, {key:'win', label:'Estimated win score', title:estimateHelp}, {key:'actualWinRate', label:'Actual win %', title:'Cumulative wins divided by completed games; ties are not wins.'}, {key:'games',label:'Completed games'}, {key:'evidence', label:'Weighted evidence'}, {key:'probability',label:'Selection probability'}, {key:'expected',label:'Expected selections'}, {key:'actual',label:'Actual selections'}]
</script>
<template>
  <section class="roster-matchmaking">
    <h3>Roster matchmaking</h3>
    <p v-if="error" role="alert">{{ error }}</p>
    <p v-if="!data">Loading roster diagnostics…</p>
    <p v-else-if="!data.available">{{ data.reason }}</p>
    <template v-else>
      <p>Data at U{{ data.update.toLocaleString() }} · {{ new Date(data.published_at).toLocaleString() }} · Updated every 10 training updates.</p>
      <p>PFSP pools roster results across opponent policies with competitive exponent {{ data.config.roster_pfsp_exponent ?? 1 }} and {{ percent(data.config.roster_pfsp_epsilon) }} uniform exploration. Learner rosters are uniformly selected. Ties count as half a win.</p>
      <div class="controls">
        <label>Opponent actions<select aria-label="Matchmaking opponent actions" v-model.number="mode"><option :value="0">Sampled</option><option :value="1">Deterministic</option></select></label>
      </div>
      <TrainingRosterRankings :report="data" :mode="mode" />
      <h4>Matchup details</h4>
      <div class="controls">
        <label>Learner roster<select aria-label="Matchmaking learner roster" v-model.number="learner"><option v-for="(t,i) in data.teams" :key="t.id" :value="i">{{ t.name }}</option></select></label>
      </div>
      <p>Selection counts: U{{ data.window_start }}–U{{ data.window_end }}. Expected counts sum probabilities used for eligible league-versus-league assignments. Current probabilities may have changed.</p>
      <div class="table-scroll"><table>
        <thead><tr><th v-for="c in columns" :key="c.key" :title="c.title" :aria-sort="sortKey === c.key ? (direction === 1 ? 'ascending' : 'descending') : 'none'"><button @click="sort(c.key)">{{ c.label }} {{ sortKey === c.key ? (direction === 1 ? '↑' : '↓') : '' }}</button></th></tr></thead>
        <tbody><tr v-for="r in rows" :key="r.id"><td>{{ r.name }}</td><td :title="estimateHelp">{{ percent(r.win) }} <small v-if="r.games === 0">(prior only)</small></td><td>{{ r.actualWinRate == null ? '—' : percent(r.actualWinRate) }}</td><td>{{ r.games.toLocaleString() }}</td><td>{{ r.evidence.toFixed(1) }}</td><td>{{ percent(r.probability) }}</td><td>{{ r.expected.toFixed(1) }}</td><td>{{ r.actual.toLocaleString() }}</td></tr></tbody>
      </table></div>
      <p>Actual win % is cumulative wins divided by completed games; ties are not wins. Weighted evidence applies a {{ data.config.roster_pfsp_half_life_updates }}-update half-life, is capped at {{ data.config.roster_pfsp_max_effective_games }} games, and excludes the two prior pseudo-games. The display window does not limit estimator history.</p>
      <details><summary>Learner roster exposure · last 100 updates</summary>
        <div class="exposure"><span v-for="(t,i) in data.teams" :key="t.id">{{ t.name }}: <strong>{{ data.learner_selections[i] }}</strong></span></div>
        <p>Counts persistent learner selections against either league or fresh opponents, across action modes.</p>
      </details>
      <details><summary>Latest {{ data.recent_games.length }} completed games · across the run</summary>
        <p>This bounded sample shows actual assignments and completed results. It is separate from season records.</p>
        <div class="table-scroll"><table><thead><tr><th>Assigned / completed</th><th>Learner</th><th>Opponent</th><th>Opponent policy</th><th>Actions</th><th>Roster probability</th><th>Score / result</th></tr></thead><tbody>
          <tr v-for="(g,i) in data.recent_games" :key="i"><td>U{{ g.assignment_update }} / U{{ g.completion_update }}</td><td>{{ name(g.learner_roster) }}</td><td>{{ name(g.opponent_roster) }}</td><td>{{ checkpoint(g.opponent_policy) }}</td><td>{{ g.opponent_mode }}</td><td>{{ g.selection_probability == null ? '—' : percent(g.selection_probability) }}</td><td>{{ g.learner_score }}–{{ g.opponent_score }} · {{ g.win_score === 1 ? 'W' : g.win_score === 0 ? 'L' : 'T' }}</td></tr>
        </tbody></table></div>
      </details>
    </template>
  </section>
</template>
<style scoped>
.roster-matchmaking { margin: 1.2rem 0; padding: 1rem; border: 1px solid var(--border, #334155); border-radius: .6rem; }
.controls { display:flex; gap:1rem; flex-wrap:wrap; } label { display:grid; gap:.4rem; } .table-scroll { overflow:auto; max-height:32rem; } table { width:100%; border-collapse:collapse; } th,td { text-align:left; padding:.45rem; font-size:.9rem; white-space:nowrap; border-bottom:1px solid #64748b33; } th { white-space:normal; } th button { white-space:normal; padding:0; font:inherit; font-size:.85rem; color:inherit; background:transparent; border:0; cursor:pointer; } small { opacity:.7; } details { margin-top:1rem; } summary { cursor:pointer; } .exposure { display:grid; grid-template-columns:repeat(auto-fill,minmax(220px,1fr)); gap:.5rem; padding:1rem 0; }
</style>
