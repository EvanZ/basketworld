<script setup>
import { computed, onMounted, onBeforeUnmount, ref } from 'vue';
import { situationAnalysisRequest } from '@/services/api';
import { actionLabel, analysisContext, playerLabel, sortedActions } from '@/utils/situationAnalysis';
import { formatPolicyPercent } from '@/utils/probabilityFormat.mjs';
const props = defineProps({ state: Object, draft: Object, selected: Number, token: String, active: Boolean,
  disabled: Boolean, names: Object, numbers: Object, playerDeterministic: Boolean, opponentDeterministic: Boolean });
const mode = ref('possession');
const budgets = ref({ possession: 512, critic: 32 });
const budget = computed({ get: () => budgets.value[mode.value], set: value => { budgets.value[mode.value] = value; } });
const seed = ref(1), job = ref(null), saved = ref([]), selectedSaved = ref('');
const busy = ref(false), error = ref(''), expanded = ref(null), chosenSort = ref(null), descending = ref(true);
let timer = null, disposed = false, generation = 0;
const running = computed(() => ['queued', 'running'].includes(job.value?.status));
const context = computed(() => analysisContext(props));
const stale = computed(() => !!job.value && job.value.metadata.client_context !== context.value);
const meta = computed(() => job.value?.metadata || {});
const criticReport = computed(() => meta.value.analysis_mode === 'critic');
const sortKey = computed(() => chosenSort.value ?? (criticReport.value ? 'critic_estimate' : 'mean'));
const rows = computed(() => sortedActions((job.value?.result?.rows || []).map(r => ({ ...r, label: actionLabel(r.action, meta.value) })), sortKey.value, descending.value));
const columns = computed(() => criticReport.value
  ? [['label', 'Action'], ['raw_probability', 'Raw %'], ['critic_estimate', 'Critic estimate']]
  : [['label', 'Action'], ['raw_probability', 'Raw %'], ['policy_probability', 'Rollout %'], ['critic_estimate', 'First-step critic'], ['mean', 'Point differential'], ['advantage', 'Advantage'], ['completed', 'Completed'], ['paired_count', 'Paired samples']]);
const boxColumns = [['pts', 'PTS'], ['fg', 'FG'], ['two', '2PT'], ['three', '3PT'], ['dunk', 'DUNK'], ['orb', 'ORB'], ['drb', 'DRB'], ['reb', 'REB'], ['ast', 'AST'], ['stl', 'STL'], ['blk', 'BLK'], ['tov', 'TOV'], ['perimeter_contests', 'PER CON'], ['rim_contests', 'RIM CON']];
const sampleHelp = 'Averages use only matched seed indices that completed for every compared action. They cover events after the captured state through the end of the current possession, including offensive rebounds; not the whole game.';
const intervalHelp = '95% confidence interval: mean ± 1.96 × sample standard deviation / √N, using paired samples. This estimates simulation sampling uncertainty for this situation and these policies. Unavailable with fewer than two samples.';
const reportHelp = {
  label: 'The selected player’s forced first action. Other players and all later decisions follow the loaded policies and action modes.',
  raw_probability: 'The selected player’s legal-action probability when decoded first, before any teammate actions. This matches the raw court annotations for the captured situation.',
  policy_probability: 'Average unforced action probability over the autoregressive player orders and earlier teammate actions sampled for the first step of the rollouts. Older saved reports contain a single evaluation instead. This is not the action’s success rate.',
  critic_estimate: 'Mean immediate team training reward plus discounted next-board value from the same team’s checkpoint. True terminal states contribute only the immediate reward. Brackets give a 95% Monte Carlo interval across sampled steps, excluding model uncertainty.',
  mean: `Average change in the selected player’s team score minus the opponent’s score during the simulated possession. Higher is better for the selected team. Includes rule-awarded points and is not an individual player’s PTS. ${sampleHelp}`,
  advantage: 'For each matched seed, subtract the policy-reference action’s point differential from this action’s point differential, then average those differences. Positive means this action did better. Its interval is calculated from those paired differences, not by subtracting interval endpoints. The reference has zero advantage.',
  completed: 'Number of rollouts for this action that reached the end of the possession or game without truncation. This can exceed Paired samples when a different action failed to finish for the same seed.',
  paired_count: 'Number of matched seed indices that finished for every action. This is N for all reported means, box-score averages, and confidence intervals. Each index starts all candidate actions with the same random seed; their subsequent paths can differ.',
  reference: 'The legal action with the highest average unforced rollout-context probability. All advantages are measured against this action. Older reports use a single policy evaluation.',
  truncated: 'Rollouts excluded because they hit the simulation’s step limit or the environment reported truncation. If any action is truncated for a seed index, that index is excluded from every action’s estimates.',
  budget: 'Number of matched seeds for each legal first action. Each seed simulates one step for the critic comparison or a possession for the rollout comparison.',
  seed: 'Random seed for the comparison. Matched rollout indices reuse the same starting seed across actions. Together with the captured state, policies, and settings, this makes the comparison reproducible.',
  modes: 'Sampled: draw actions from policy probabilities. Deterministic: choose the highest-probability action. These settings apply separately to the two teams for unforced decisions; shot outcomes and other game randomness still apply.',
};
const shootingHelp = category => `${category}: average makes / average attempts per paired possession rollout, followed by 100 × total makes / total attempts. This is an aggregate percentage, not the average of individual rollout percentages. Blocked attempts count as misses; — means no attempts. ${sampleHelp}`;
const boxHelp = {
  pts: 'Average points credited to this player from made shots, with each make weighted by its shot value. Does not subtract opponent points. Team total instead uses the actual score increase, including rule-awarded points, so it can exceed the sum of player PTS.',
  fg: shootingHelp('All field goals, including dunks'),
  two: shootingHelp('All two-point field goals, including layups and dunks'),
  three: shootingHelp('Three-point field goals'),
  dunk: shootingHelp('Dunks, also included in FG and 2PT'),
  orb: 'Average offensive rebounds credited to the player. An offensive rebound continues the simulated possession, so a rollout can include more than one.',
  drb: 'Average defensive rebounds credited to the player. The rebound that ends the current possession is included.',
  reb: 'Average total rebounds: ORB + DRB.',
  ast: 'Average assists credited by the game’s assist rules on made shots during the simulated possession.',
  stl: 'Average steals credited to the player on turnover events. Not every turnover is a steal.',
  blk: 'Average blocked shots credited to the player. A block is separate from a rebound or steal and does not necessarily end the possession.',
  tov: 'Average turnovers charged to the player, including violations recorded as turnovers. Team total also includes turnovers with no individual player attribution.',
  perimeter_contests: 'Average perimeter shot contests credited to the player. For a shot with eligible perimeter contesters, one eligible defender is selected uniformly for box-score credit. This counts credited contests, not all eligible defenders, blocks, or forced misses.',
  rim_contests: 'Average rim shot contests credited to the player. For a shot with eligible rim contesters, one eligible defender is selected uniformly for box-score credit. This counts credited contests, not all eligible defenders, blocks, or forced misses.',
};
function boxTooltip(key) { return ['fg', 'two', 'three', 'dunk'].includes(key) ? boxHelp[key] : `${boxHelp[key]} ${sampleHelp}`; }
const teamTotalHelp = 'Sum of player averages for this team, except PTS uses the actual team score increase and TOV includes unattributed team turnovers. Shooting percentages use the team’s combined makes and attempts.';
const skillTooltip = skill => `${skill.replaceAll('_', ' ')}: captured player attribute used in the simulations, not estimated from rollout results. ${skill.endsWith('_pct') ? 'Shown as the stored fraction (0.70 means 70%), before situational adjustments.' : 'Shown in the environment’s skill units, not as a percentage or a regression coefficient.'}`;
const number = (value, digits = 3) => value == null ? '—' : Number(value).toFixed(digits);
const ci = value => value ? `[${number(value[0])}, ${number(value[1])}]` : 'Interval unavailable';
function boxValue(row, key) {
  const fields = { fg: ['fgm', 'fga'], two: ['two_pm', 'two_pa'], three: ['three_pm', 'three_pa'], dunk: ['dunk_m', 'dunk_a'] }[key];
  if (!fields) return number(row[key], 2);
  const [made, attempts] = fields.map(f => row[f]);
  return `${number(made, 2)}/${number(attempts, 2)} (${attempts > 0 ? number(made / attempts * 100, 1) + '%' : '—'})`;
}
function teamName(team) { return meta.value.rosters?.teams?.[team === 0 ? 'team_a' : 'team_b']?.name || `Team ${team === 0 ? 'A' : 'B'}`; }
function sort(key) { descending.value = sortKey.value === key ? !descending.value : key !== 'label'; chosenSort.value = key; }
async function listSaved() {
  const data = await situationAnalysisRequest();
  if (!disposed) saved.value = data.analyses;
}
async function poll(id, version) {
  if (disposed || version !== generation) return;
  try {
    const result = await situationAnalysisRequest(`/${id}`);
    if (disposed || version !== generation) return;
    job.value = result;
    if (running.value) timer = setTimeout(() => poll(id, version), 1500);
    else await listSaved();
  } catch (err) { if (version === generation) error.value = err.message; }
}
async function start() {
  busy.value = true; error.value = ''; expanded.value = null;
  const version = ++generation;
  clearTimeout(timer);
  chosenSort.value = null; descending.value = true;
  try {
    const result = await situationAnalysisRequest('', { token: props.token, draft: props.draft || null,
      analysis_mode: mode.value, selected_player: props.selected, rollouts_per_action: Number(budget.value), seed: Number(seed.value),
      player_deterministic: props.playerDeterministic, opponent_deterministic: props.opponentDeterministic,
      names: props.names || {}, numbers: props.numbers || {}, context_key: context.value });
    if (disposed || version !== generation) return;
    job.value = result; selectedSaved.value = result.id;
    poll(result.id, version);
  } catch (err) { error.value = err.message; }
  finally { busy.value = false; }
}
async function cancel() {
  try { await situationAnalysisRequest(`/${job.value.id}/cancel`, {}); }
  catch (err) { error.value = err.message; }
}
async function openSaved() {
  if (!selectedSaved.value) return;
  clearTimeout(timer); expanded.value = null; error.value = '';
  chosenSort.value = null; descending.value = true;
  await poll(selectedSaved.value, ++generation);
}
onMounted(async () => {
  try {
    await listSaved();
    // Reconnect to the one active background job after a page refresh.
    const activeJob = saved.value.find(item => ['queued', 'running'].includes(item.status));
    if (activeJob && !disposed) { selectedSaved.value = activeJob.id; await openSaved(); }
  } catch (err) { error.value = err.message; }
});
onBeforeUnmount(() => { disposed = true; generation++; clearTimeout(timer); });
</script>

<template>
  <section class="situation-analysis" aria-label="Situation action comparisons" data-capture-hide>
    <details :open="active || !!job">
      <summary>Situation action comparisons</summary>
      <div v-if="active" class="analysis-controls">
        <label>Comparison <select v-model="mode" :disabled="running || busy"><option value="possession">Possession rollout</option><option value="critic">One-step critic</option></select></label>
        <label :title="reportHelp.budget">Samples per action <input v-model.number="budget" type="number" min="1" max="10000" :disabled="running || busy"></label>
        <label :title="reportHelp.seed">Seed <input v-model.number="seed" type="number" min="0" max="4294967295" :disabled="running || busy"></label>
        <button :disabled="disabled || running || busy || selected == null || !Number.isInteger(budget) || budget < 1 || budget > 10000" @click="start">Compare actions</button>
      </div>
      <p v-if="active && draft">Comparison uses the current draft. You do not need to click Apply first.</p>
      <div class="analysis-controls">
        <label title="Reopen a locally saved comparison with its captured state, policies, settings, and results. It may describe a different situation from the current board.">Saved analyses <select v-model="selectedSaved" :disabled="running" @change="openSaved">
          <option value="">Select an analysis</option>
          <option v-for="item in saved" :key="item.id" :value="item.id">{{ new Date(item.created_at).toLocaleString() }} · {{ playerLabel(item.metadata.selected_player, item.metadata) }} · {{ item.metadata.analysis_mode === 'critic' ? 'One-step critic' : 'Possession rollout' }} · {{ item.status }}</option>
        </select></label>
        <button :disabled="running" @click="listSaved().catch(e => error = e.message)">Reload list</button>
      </div>
      <p v-if="error" role="alert">{{ error }}</p>
      <template v-if="job">
        <p><strong title="The player whose first action is varied. Point differential is measured from this player’s team’s perspective.">{{ playerLabel(meta.selected_player, meta) }}</strong> · <span title="Status of this comparison job, such as queued, running, completed, or cancelled.">{{ job.status }}</span> · <span title="Processed rollout paths across all candidate actions / total requested paths. Processed paths can include truncations; this is not the paired sample count.">{{ job.progress }}/{{ job.total }} samples</span>
          <button v-if="running" @click="cancel">Cancel</button>
        </p>
        <progress v-if="running" :value="job.progress" :max="job.total" aria-label="Rollout progress" />
        <p v-if="running">The first batch includes compilation. You can inspect other tabs while this runs.</p>
        <p v-if="stale" class="stale" role="status">Saved/captured situation — these results do not describe the current board.</p>
        <p v-if="job.error" role="alert">{{ job.error }}</p>
        <p><span :title="reportHelp.modes">{{ teamName(0) }}: {{ meta.action_modes?.[0] }} · {{ teamName(1) }}: {{ meta.action_modes?.[1] }}</span> · <span :title="reportHelp.budget">{{ meta.rollouts_per_action }} samples per action</span> · <span :title="reportHelp.seed">seed {{ meta.seed }}</span></p>
        <p v-if="criticReport && job.result">One-step critic estimates for {{ teamName(job.result.selected_team) }} use a reward multiplier of {{ number(job.result.reward_scale) }} and a next-board discount of {{ job.result.gamma }}. Higher is better.</p>
        <template v-else-if="job.result">
          <p>First-step critic predicts the remaining training return for {{ teamName(job.result.selected_team) }} from each action’s first step. Point differential measures points scored minus conceded through the end of that possession. Compare the action rankings. Brackets show 95% confidence intervals.</p>
          <p v-if="!('gamma' in job.result)">This saved rollout predates first-step critic estimates. Run a new comparison to include them.</p>
          <p v-else-if="job.result.gamma == null">First-step estimates are unavailable because the checkpoint has no recorded training discount.</p>
        </template>
        <p v-if="rows.some(r => r.truncated)">Some rollouts hit the step limit. Estimates use only seed indices completed for every action; see paired sample counts.</p>
        <p v-if="!criticReport && job.result && !job.result.policy_probability_method">This older report has one policy evaluation; its Rollout % is not a context average and Raw % was not saved.</p>
        <div v-if="rows.length" class="analysis-scroll">
          <p class="help-hint">Hover over a column heading or value for its definition and calculation.</p>
          <table><thead><tr><th v-for="[key, label] in columns" :key="key" :title="reportHelp[key]" :aria-sort="sortKey === key ? (descending ? 'descending' : 'ascending') : 'none'"><button :title="reportHelp[key]" @click="sort(key)">{{ label }} {{ sortKey === key ? (descending ? '↓' : '↑') : '' }}</button></th></tr></thead>
            <tbody><template v-for="row in rows" :key="row.action">
              <tr :class="{ 'action-row': !criticReport }" @click="!criticReport && (expanded = expanded === row.action ? null : row.action)">
                <td v-if="criticReport" title="Selected player’s forced first action">{{ row.label }}</td>
                <td v-else :title="reportHelp.label"><button :aria-expanded="expanded === row.action" :title="expanded === row.action ? 'Hide box scores' : 'Show box scores'" @click.stop="expanded = expanded === row.action ? null : row.action"><span class="expand-arrow" aria-hidden="true">{{ expanded === row.action ? '▼' : '▶' }}</span>{{ row.label }}</button><small v-if="row.reference" :title="reportHelp.reference"> Policy reference</small></td>
                <td :title="reportHelp.raw_probability">{{ row.raw_probability == null ? '—' : formatPolicyPercent(row.raw_probability) }}</td>
                <td v-if="criticReport" :title="reportHelp.critic_estimate">{{ number(row.critic_estimate) }}<small>{{ ci(row.ci) }}</small></td>
                <template v-else>
                  <td :title="`${reportHelp.policy_probability} Probability: ${row.policy_probability ?? 'unavailable'}.`">{{ formatPolicyPercent(row.policy_probability) }}</td>
                  <td :title="reportHelp.critic_estimate">{{ number(row.critic_estimate) }}<small :title="intervalHelp">{{ ci(row.critic_ci) }}</small></td>
                  <td :title="reportHelp.mean">{{ number(row.mean) }}<small :title="intervalHelp">{{ ci(row.ci) }}</small></td>
                  <td :title="reportHelp.advantage">{{ number(row.advantage) }}<small :title="`${intervalHelp} Here the observations are action-minus-reference differences for matched seeds.`">{{ ci(row.advantage_ci) }}</small></td>
                  <td :title="reportHelp.completed">{{ row.completed }}<small v-if="row.truncated" :title="reportHelp.truncated">{{ row.truncated }} truncated</small></td><td :title="reportHelp.paired_count">{{ row.paired_count }}</td>
                </template>
              </tr>
              <tr v-if="!criticReport && expanded === row.action"><td :colspan="columns.length">
                <p>Box-score averages per completed paired possession rollout; FG columns show makes/attempts and aggregate percentages.</p>
                <div v-for="team in row.box_score" :key="team.team" class="analysis-scroll">
                  <strong>{{ teamName(team.team) }}</strong>
                  <table><thead><tr><th title="Player identity from the captured roster. Each row shows that player’s average statistics across the paired possession rollouts.">Player</th><th v-for="[key,label] in boxColumns" :key="key" class="has-help" :title="boxTooltip(key)" tabindex="0">{{ label }}</th></tr></thead><tbody>
                    <tr v-for="player in team.players" :key="player.player_id"><td>{{ playerLabel(player.player_id, meta) }}</td><td v-for="[key] in boxColumns" :key="key" :title="boxTooltip(key)">{{ boxValue(player, key) }}</td></tr>
                    <tr><th :title="teamTotalHelp">Team total</th><td v-for="[key] in boxColumns" :key="key" :title="`${boxTooltip(key)} ${teamTotalHelp}`">{{ boxValue(team.totals, key) }}</td></tr>
                  </tbody></table>
                </div>
              </td></tr>
            </template></tbody>
          </table>
        </div>
        <details><summary>Captured situation and player skills</summary>
          <p><span title="Shot-clock value at the start of every rollout, before the forced action.">Shot clock: {{ meta.situation?.shot_clock }}</span> · <span title="Game time remaining in seconds at the start of every rollout. Measured at the captured board before any simulated action.">Game clock: {{ meta.situation?.game_clock_remaining }} seconds</span> · <span title="Player holding the ball in the captured starting state.">Ball handler: {{ playerLabel(meta.situation?.ball_holder, meta) }}</span> · <span title="Whether the captured state has achieved ball clearance. This is the saved game-rule flag, not a rollout statistic.">Ball cleared: {{ meta.situation?.clearance_achieved ? 'yes' : 'no' }}</span></p>
          <p>{{ meta.constructed ? 'Edited situation: transient possession history was reset by Situation mode.' : 'Captured from the live situation with its possession history preserved.' }}</p>
          <p v-for="(policy, team) in meta.policies" :key="team" title="Saved checkpoint identity for the policy controlling this team’s unforced decisions during the comparison.">{{ teamName(team) }} · checkpoint {{ policy.checkpoint?.split('/').at(-1) || 'loaded policy' }}</p>
          <p v-if="!criticReport">{{ job.result?.policy_probability_method ? 'Raw % decodes each player first. Rollout % averages unforced autoregressive contexts.' : meta.policy_probability_context }}</p>
          <div class="analysis-scroll"><table><thead><tr><th title="Player identity from the roster captured for this comparison.">Player</th><th title="Starting axial hex coordinates (q, r) on the court.">Hex</th><th v-for="(_, skill) in meta.skills" :key="skill" class="has-help" :title="skillTooltip(skill)">{{ skill.replaceAll('_', ' ') }}</th></tr></thead><tbody>
            <tr v-for="(position, id) in meta.situation?.positions" :key="id"><td>{{ playerLabel(id, meta) }}</td><td title="Starting axial hex coordinates (q, r) on the court.">{{ position.join(', ') }}</td><td v-for="(values, skill) in meta.skills" :key="skill" :title="skillTooltip(skill)">{{ number(values[id], 2) }}</td></tr>
          </tbody></table></div>
        </details>
      </template>
    </details>
  </section>
</template>

<style scoped>
.situation-analysis { margin: 12px 0; padding: 12px; border: 1px solid #496375; border-radius: 8px; background: #152635; color: #e5edf5; }
summary { cursor: pointer; font-weight: 600; }
.analysis-controls { display: flex; gap: 12px; align-items: center; flex-wrap: wrap; margin: 12px 0; }
label { display: flex; align-items: center; gap: 6px; } input { width: 100px; } select { max-width: 440px; }
button, input, select { color: inherit; background: #243d50; border: 1px solid #647e92; padding: 5px 8px; border-radius: 4px; }
button { cursor: pointer; } button:disabled { opacity: .5; cursor: default; }
.action-row { cursor: pointer; }
.expand-arrow { display: inline-block; width: 1em; margin-right: 6px; font-size: .85em; }
.has-help { cursor: help; text-decoration: underline dotted; text-underline-offset: 4px; }
.help-hint { font-size: 12px; color: #b8cbdc; }
.analysis-scroll { overflow-x: auto; margin-top: 8px; } table { border-collapse: collapse; width: 100%; } th, td { text-align: left; white-space: nowrap; padding: 7px; border-bottom: 1px solid #39505e; }
small { display: block; opacity: .8; } .stale { color: #ffdc8c; } [role=alert] { color: #ffb3b3; } progress { width: 100%; } pre { max-height: 320px; overflow: auto; font-size: 11px; }
</style>
