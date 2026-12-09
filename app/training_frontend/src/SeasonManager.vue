<script setup>
import {computed, onBeforeUnmount, ref, watch} from 'vue'
import {api} from './api'
import SeasonBoxScore from './SeasonBoxScore.vue'
import SeasonSkillEffects from './SeasonSkillEffects.vue'
import SeasonThreeFactors from './SeasonThreeFactors.vue'
import SeasonScatter from './SeasonScatter.vue'
import SeasonSortHeader from './SeasonSortHeader.vue'
import {sortRows, toggleSort} from './seasonTableSort'
const props = defineProps({leagueId: String, versions: {type:Array, default:()=>[]}, archived: Boolean})
const seasons = ref([]), runs = ref([]), checkpoints = ref([]), selected = ref(null), error = ref(''), busy = ref(false)
const creating = ref(false), preview = ref(null), perGame = ref(false), filterTeam = ref(''), gamePage = ref(0), box = ref(null), deleteName = ref(''), deleting = ref(false)
const form = ref({name:'',version:0,source_run_id:'',checkpoint_path:'',seed:0,action_mode:'sampled'})
const standingsSort = ref({key:'win_percentage',direction:'desc'})
const standingsColumns = [['rank','Rank'],['name','Team'],['games','GP'],['wins','W'],['losses','L'],['ties','T'],['win_percentage','Win %'],['points_per_possession','PPP'],['points_allowed_per_possession','Allowed PPP'],['rating','Strength'],['interval','95% interval']]
const standings = computed(()=>sortRows(selected.value?.standings || [],standingsSort.value,(row,key)=>{
  if(key==='rating' || key==='interval') return selected.value?.ratings?.teams?.[row.team_id]?.[key==='rating'?'rating':'lower']
  return row[key]
}))
function sortStandings(key) {standingsSort.value=toggleSort(standingsSort.value,key,key==='name' || key==='rank')}
const active = computed(()=>['starting','running','stopping'].includes(selected.value?.status))
const availableVersions = computed(()=>props.versions.filter(v=>!v.archived))
const teamName = id => selected.value?.league.rosters.find(t=>t.id===id)?.name || id
const players = computed(()=>(selected.value?.players || []).filter(p=>!filterTeam.value || p.team_id===filterTeam.value))
const games = computed(()=>(selected.value?.games || []).slice(gamePage.value*25,gamePage.value*25+25))
const format = (v,d=1)=>v==null?'—':Number(v).toFixed(d)
let timer, generation=0
async function guarded(fn) {busy.value=true; error.value=''; try {await fn()} catch(e){error.value=e.message} finally{busy.value=false}}
async function refresh() {
  const id=props.leagueId, gen=generation
  const list=await api.listSeasons(id)
  if(gen!==generation)return
  seasons.value=list
  if(selected.value && (active.value || list.find(s=>s.id===selected.value.id)?.updated_at!==selected.value.updated_at)) {
    const sid=selected.value.id, detail=await api.getSeason(sid)
    if(gen===generation && selected.value?.id===sid)selected.value=detail
  }
}
async function open(id) {await guarded(async()=>{selected.value=await api.getSeason(id); creating.value=false; box.value=null; deleting.value=false; deleteName.value=''; gamePage.value=0;filterTeam.value=''})}
async function newSeason(rerun=false) {
  await guarded(async()=>{
    runs.value=await api.listRuns()
    const m=rerun?selected.value?.manifest:null
    form.value={name:m?`${m.name} rerun`:'',version:m?.league_reference.version || Math.max(0,...availableVersions.value.map(v=>v.version)),
      source_run_id:m?.checkpoint.source_run_id || '',checkpoint_path:m?.checkpoint.path || '',seed:m?.seed ?? crypto.getRandomValues(new Uint32Array(1))[0],action_mode:m?.action_mode || 'sampled'}
    creating.value=true;preview.value=null
    checkpoints.value=form.value.source_run_id?await api.seasonCheckpoints(form.value.source_run_id):[]
  })
}
async function chooseRun() {form.value.checkpoint_path=''; await guarded(async()=>{checkpoints.value=form.value.source_run_id?await api.seasonCheckpoints(form.value.source_run_id):[]})}
function request() {
  const version=props.versions.find(v=>v.version===form.value.version)
  return {name:form.value.name,league_reference:{league_id:props.leagueId,version:version?.version,sha256:version?.sha256},
    source_run_id:form.value.source_run_id,checkpoint_path:form.value.checkpoint_path,seed:form.value.seed,action_mode:form.value.action_mode}
}
async function check() {await guarded(async()=>{preview.value=await api.previewSeason(request())})}
async function create() {await guarded(async()=>{selected.value=await api.createSeason(request());creating.value=false;box.value=null; await refresh()})}
async function action(name) {await guarded(async()=>{selected.value=await api.seasonAction(selected.value.id,name); await refresh()})}
async function remove() {await guarded(async()=>{await api.deleteSeason(selected.value.id,deleteName.value);selected.value=null;deleting.value=false;await refresh()})}
async function showGame(game) {await guarded(async()=>{box.value=await api.seasonGame(selected.value.id,game.game_id)})}
function gameRows(team) {
  const roster=selected.value.league.rosters.find(t=>t.id===team.team_id)
  const rows=team.players.map(p=>({...p,name:selected.value.league.players.find(v=>v.id===p.player_id)?.name,
    jersey_number:roster?.members.find(m=>m.player_id===p.player_id)?.jersey_number}))
  const totals=Object.fromEntries(Object.keys(rows[0]?.stats || {}).map(key=>[key,rows.reduce((sum,p)=>sum+(p.stats[key]||0),0)]))
  totals.pts=team.points;totals.tov+=team.unattributed_turnovers
  return [...rows,{name:'Team total',team_id:team.team_id,stats:totals,isTotal:true}]
}
watch(form,()=>{preview.value=null},{deep:true})
watch(()=>props.leagueId,async()=>{
  generation++;clearInterval(timer);selected.value=null;seasons.value=[];creating.value=false;error.value=''
  await guarded(refresh)
  timer=setInterval(()=>{if(!busy.value)refresh().catch(e=>{error.value=e.message})},3000)
},{immediate:true})
onBeforeUnmount(()=>{generation++;clearInterval(timer)})
</script>
<template>
  <section class="season-manager" aria-label="League seasons">
    <div class="league-toolbar"><h3>Seasons</h3><button :disabled="busy || archived || !availableVersions.length" @click="newSeason(false)">New season</button><button :disabled="busy" @click="guarded(refresh)">Refresh seasons</button></div>
    <p>Evaluate a published league against one saved checkpoint. Each pair plays twice, swapping sides and the team with opening possession.</p>
    <p v-if="!versions.length">Publish a league version to create a season.</p>
    <p v-if="error" role="alert" class="error-banner">{{error}}</p>
    <form v-if="creating" class="season-create" @submit.prevent="check">
      <div class="league-fields">
        <label>Season name<input v-model="form.name" maxlength="120" required /></label>
        <label>Published league<select aria-label="Published league" v-model.number="form.version" required><option v-for="v in availableVersions" :key="v.version" :value="v.version">Version {{v.version}}</option></select></label>
        <label>Training run<select aria-label="Training run" v-model="form.source_run_id" required @change="chooseRun"><option value="" disabled>Select run</option><option v-for="r in runs" :key="r.id" :value="r.id">{{r.name}}{{r.mlflow_run_id ? ` (${r.mlflow_run_id.slice(0,8)})` : ''}}</option></select></label>
        <label>Checkpoint<select aria-label="Checkpoint" v-model="form.checkpoint_path" required><option value="" disabled>Select saved update</option><option v-for="c in checkpoints" :key="c.path" :value="c.path">Update {{c.update}}</option></select></label>
        <label>Action mode<select aria-label="Action mode" v-model="form.action_mode"><option value="sampled">Sampled</option><option value="argmax">Argmax</option></select></label>
        <label>Season seed<input v-model.number="form.seed" required type="number" min="0" max="4294967295" step="1" /></label>
      </div>
      <p v-if="form.source_run_id && !checkpoints.length">No local numbered checkpoints found for this run.</p>
      <button :disabled="busy">Preview season</button> <button type="button" @click="creating=false">Cancel</button>
      <div v-if="preview" class="season-preview" role="status">
        <p><strong>{{preview.total_games.toLocaleString()}} games</strong> · {{preview.games_per_team}} per team · {{preview.manifest.environment.players}}v{{preview.manifest.environment.players}} · update {{preview.manifest.checkpoint.update_index}}</p>
        <p>{{preview.manifest.environment.episode_end_mode==='game_clock'?'Game clock':'Possession limit'}} rules inherited from checkpoint. Policy: {{preview.manifest.policy_spec.team_action_mode || 'independent'}}; action order: {{preview.manifest.policy_spec.offense_action_order || 'random'}} / {{preview.manifest.policy_spec.defense_action_order || 'random'}}.</p>
        <p>Runs locally on CPU. Pause training before starting a season. Stop preserves completed games; Resume replays unfinished games.</p>
        <button type="button" class="primary" :disabled="busy" @click="create">Create season</button>
      </div>
    </form>
    <div class="season-list"><button v-for="s in seasons" :key="s.id" :class="{active:selected?.id===s.id}" :disabled="busy" @click="open(s.id)">{{s.name}} · {{s.status}} · {{s.completed_games}} / {{s.total_games}}</button><p v-if="!seasons.length">No seasons yet.</p></div>
    <article v-if="selected">
      <div class="league-toolbar"><h4>{{selected.name}}</h4><span role="status">{{selected.status}}<template v-if="active"> · {{selected.phase || 'starting'}}</template> · {{selected.completed_games}} / {{selected.total_games}} games</span>
        <button v-if="selected.status==='ready'" :disabled="busy" @click="action('start')">Start season</button>
        <button v-if="['stopped','failed'].includes(selected.status)" :disabled="busy" @click="action('resume')">Resume season</button>
        <button v-if="active" :disabled="busy || selected.status==='stopping'" @click="action('stop')">Stop season</button>
        <button :disabled="busy || archived" @click="newSeason(true)">Rerun as new season</button>
        <button :disabled="busy || active" @click="deleting=true">Delete season…</button>
      </div>
      <p>League v{{selected.manifest.league_reference.version}} · Checkpoint update {{selected.manifest.checkpoint.update_index}} · {{selected.manifest.action_mode}} · seed {{selected.manifest.seed}}</p>
      <details><summary>Checkpoint link</summary><p>{{selected.manifest.checkpoint.path}}</p><p>Source run: {{selected.manifest.checkpoint.source_run_id}}</p></details>
      <p v-if="selected.error_message" role="alert" class="error-banner">{{selected.error_message}}</p>
      <div v-if="deleting" class="league-delete"><p>Permanently delete this season and its results? The league and checkpoint remain.</p><label>Type season name<input v-model="deleteName" /></label><button :disabled="busy || active || deleteName!==selected.name" @click="remove">Permanently delete season</button><button @click="deleting=false">Cancel deletion</button></div>
      <p v-if="selected.status==='stopping'">Waiting for the current compilation or chunk to finish. Completed games are retained.</p>
      <progress :value="selected.completed_games" :max="selected.total_games"></progress>
      <h4>Standings</h4>
      <p v-if="!selected.ratings">Team strength and 95% intervals are calculated after every game finishes.</p>
      <p v-else-if="!selected.ratings.available">{{selected.ratings.reason}}</p>
      <p v-else>Strength is opponent-adjusted net points per 100 possessions, centered on zero. {{selected.ratings.interval_reason || '95% intervals resample both games of each matchup together.'}}</p>
      <div class="season-table-scroll"><table class="season-table"><thead><tr><SeasonSortHeader v-for="[key,label] in standingsColumns" :key="key" :column="key" :label="label" :sort="standingsSort" :description="key==='interval' ? 'Sort by the lower bound of the 95% interval' : undefined" @sort="sortStandings" /></tr></thead><tbody><tr v-for="t in standings" :key="t.team_id"><td>{{t.rank || '—'}}</td><th>{{t.name}}</th><td>{{t.games}}</td><td>{{t.wins}}</td><td>{{t.losses}}</td><td>{{t.ties}}</td><td>{{format(t.win_percentage)}}</td><td>{{format(t.points_per_possession,3)}}</td><td>{{format(t.points_allowed_per_possession,3)}}</td><td>{{format(selected.ratings?.teams?.[t.team_id]?.rating)}}</td><td>{{format(selected.ratings?.teams?.[t.team_id]?.lower)}} – {{format(selected.ratings?.teams?.[t.team_id]?.upper)}}</td></tr></tbody></table></div>
      <SeasonScatter :standings="selected.standings" :season-name="selected.name" />
      <SeasonThreeFactors :report="selected.three_factors" />
      <SeasonSkillEffects v-if="selected.skill_ratings" :ratings="selected.skill_ratings" />
      <div v-else><p>Skill effects and player rankings are calculated automatically after all season games finish.</p><button v-if="selected.status==='completed'" :disabled="busy" @click="action('skill-ratings')">{{busy?'Calculating skill ratings…':'Calculate skill ratings'}}</button></div>
      <SeasonSkillEffects v-if="selected.win_skill_ratings" :ratings="selected.win_skill_ratings" win-score />
      <div v-else><p>Win-score skill effects are calculated automatically for new completed seasons.</p><button v-if="selected.status==='completed'" :disabled="busy" @click="action('skill-win-ratings')">{{busy?'Calculating win-score effects…':'Calculate win-score effects'}}</button></div>
      <h4>Box scores</h4><label class="toggle"><input v-model="perGame" type="checkbox" /> Per game (percentages always use total makes / attempts)</label><p>PER CON = perimeter contests; RIM CON = rim contests. Team points and turnovers include unattributed team events. Click column headers to sort; FG, 2PT, 3PT, and DUNK sort by shooting percentage. Click a player’s name to see their saved skills.</p>
      <details><summary>Team statistics</summary><SeasonBoxScore :rows="selected.standings" :per-game="perGame" /></details>
      <label>Player team<select aria-label="Player team" v-model="filterTeam"><option value="">All teams</option><option v-for="t in selected.league.rosters" :key="t.id" :value="t.id">{{t.name}}</option></select></label>
      <SeasonBoxScore :key="selected.id" :rows="players" :league="selected.league" :skill-ratings="selected.skill_ratings" :per-game="perGame" :page-size="25" :page-key="filterTeam" />
      <h4>Completed games</h4><div class="season-list"><button v-for="g in games" :key="g.game_id" :disabled="busy" @click="showGame(g)">{{teamName(g.teams[0].team_id)}} {{g.teams[0].points}} – {{g.teams[1].points}} {{teamName(g.teams[1].team_id)}}</button></div>
      <div class="league-toolbar"><button :disabled="gamePage===0" @click="gamePage--">Previous games</button><span>{{gamePage+1}} / {{Math.max(1,Math.ceil(selected.games.length/25))}}</span><button :disabled="(gamePage+1)*25>=selected.games.length" @click="gamePage++">Next games</button></div>
      <section v-if="box" aria-label="Game box score"><h4>Game box score <button @click="box=null">Close</button></h4><div v-for="t in box.teams" :key="t.team_id"><h4>{{teamName(t.team_id)}} · {{t.points}} points</h4><SeasonBoxScore :rows="gameRows(t)" :league="selected.league" :skill-ratings="selected.skill_ratings" game /><p v-if="t.unattributed_points || t.unattributed_turnovers">Team-only events: {{t.unattributed_points}} points, {{t.unattributed_turnovers}} turnovers.</p></div></section>
    </article>
  </section>
</template>
<style>
.season-manager {border-top:1px solid #344158;margin-top:24px;padding-top:16px;min-width:0}
.season-manager h3 {margin:0;font-size:20px}
.season-manager h4 {margin:20px 0 10px}
.season-manager p {color:#b6c2d2;line-height:1.5;overflow-wrap:anywhere}
.season-manager .league-toolbar {display:flex;flex-wrap:wrap;align-items:center;gap:12px;margin:12px 0}
.season-manager .league-fields {display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:14px;margin:16px 0}
.season-manager label {display:flex;flex-direction:column;gap:6px}
.season-manager label.toggle {flex-direction:row;align-items:center}
.season-manager button:not(.primary) {background:#12213a;border:1px solid #304764;border-radius:8px;padding:8px 12px;color:#e6edf7;cursor:pointer}
.season-manager button:not(.primary):hover:not(:disabled) {background:#1c3454;border-color:#58ccec}
.season-manager button:disabled {opacity:.5;cursor:default}
.season-create {background:#0c172b;padding:16px;border:1px solid #344158;border-radius:10px}
.season-list {display:flex;flex-wrap:wrap;gap:8px;margin:16px 0;max-height:320px;overflow:auto}
.season-list .active {border-color:#f7994a !important}
.season-table-scroll {overflow:auto;max-width:100%;margin:12px 0}
.season-table {border-collapse:collapse;font-variant-numeric:tabular-nums;white-space:nowrap;width:100%;font-size:13px}
.season-table td,.season-table th {padding:8px;border-bottom:1px solid #344158;text-align:right}
.season-table th:first-child {text-align:left}
.season-percent {display:block;color:#9cacc7;font-size:11px;margin-top:3px}
.season-manager progress {width:100%;height:12px;accent-color:#48dcff}
.season-preview {margin-top:16px}
.season-manager details {margin:12px 0}
.season-manager summary {cursor:pointer;margin:12px 0}
.season-manager .league-delete {border:1px solid #9d4858;padding:16px;border-radius:10px;margin:12px 0}
</style>
