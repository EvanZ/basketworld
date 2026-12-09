<script setup>
import {computed, ref, watch} from 'vue'
import SeasonSortHeader from './SeasonSortHeader.vue'
import SeasonPlayerCard from './SeasonPlayerCard.vue'
import {sortRows, toggleSort} from './seasonTableSort'
const props = defineProps({rows: {type: Array, default: () => []}, perGame: Boolean, game: Boolean, pageSize: {type:Number, default:0}, pageKey: String, league:Object, skillRatings:Object})
const sort = ref({key:'name',direction:'asc'}), page = ref(0)
const expandedPlayer = ref(null)
const profiles = computed(()=>new Map((props.league?.players || []).map(p=>[p.id,p])))
const rosters = computed(()=>new Map((props.league?.rosters || []).flatMap(t=>t.members.map(m=>[m.player_id,t]))))
const showTeam = computed(()=>!props.game && !!props.league && props.rows.some(row=>row.player_id))
const teamName = row => rosters.value.get(row.player_id)?.name ?? null
function togglePlayer(id) {expandedPlayer.value=expandedPlayer.value===id?null:id}
const showRatings = computed(()=>props.skillRatings?.available && props.rows.some(row=>row.player_id))
const ratingFor = row => props.skillRatings?.players?.[row.player_id]
const ratingText = value => value == null ? '—' : Number(value).toFixed(2)
const columns = [['pts','PTS'],['fg','FG'],['two','2PT'],['three','3PT'],['dunk','DUNK'],['orb','ORB'],['drb','DRB'],['reb','REB'],['ast','AST'],['stl','STL'],['blk','BLK'],['tov','TOV'],['perimeter_contests','PER CON'],['rim_contests','RIM CON']]
const pairs = {fg:['fgm','fga'], two:['two_pm','two_pa'], three:['three_pm','three_pa'], dunk:['dunk_m','dunk_a']}
const fmt = value => value == null ? '—' : props.perGame && !props.game ? Number(value).toFixed(1) : String(value)
function values(row) { return props.perGame && !props.game ? row.per_game || {} : row.totals || row.stats || {} }
function stat(row, key) {
  const data = values(row)
  return pairs[key] ? pairs[key].map(k => fmt(data[k])).join(' / ') : fmt(data[key])
}
function percentage(row, key) {
  const data = row.totals || row.stats || {}, [made, attempted] = pairs[key]
  return data[attempted] ? `${(100 * data[made] / data[attempted]).toFixed(1)}%` : '—'
}
function sortValue(row, key) {
  if(key==='rating' || key==='rank') return ratingFor(row)?.[key]
  if(key==='team') return teamName(row)
  if(key==='name' || key==='games') return row[key]
  if(pairs[key]) {
    const data=row.totals || row.stats || {}, [made,attempted]=pairs[key]
    return data[attempted] ? data[made]/data[attempted] : null
  }
  return values(row)[key]
}
const sorted = computed(()=>[
  ...sortRows(props.rows.filter(row=>!row.isTotal),sort.value,sortValue),
  ...props.rows.filter(row=>row.isTotal),
])
const pageCount = computed(()=>props.pageSize ? Math.max(1,Math.ceil(sorted.value.length/props.pageSize)) : 1)
const visibleRows = computed(()=>props.pageSize ? sorted.value.slice(page.value*props.pageSize,(page.value+1)*props.pageSize) : sorted.value)
function changeSort(key) {sort.value=toggleSort(sort.value,key,key==='name' || key==='team' || key==='rank');page.value=0}
watch([()=>props.pageKey,()=>props.perGame],()=>{page.value=0})
watch(pageCount,count=>{page.value=Math.min(page.value,count-1)})
</script>
<template>
  <div class="season-table-scroll">
    <table class="season-table"><thead><tr><SeasonSortHeader column="name" label="Name" :sort="sort" @sort="changeSort" /><SeasonSortHeader v-if="showTeam" column="team" label="Team" :sort="sort" @sort="changeSort" /><template v-if="showRatings"><SeasonSortHeader column="rank" label="League rank" :sort="sort" @sort="changeSort" /><SeasonSortHeader column="rating" label="Skill rating" :sort="sort" description="Predicted net points per 100 possessions above an average league player; 95% interval below" @sort="changeSort" /></template><SeasonSortHeader v-if="!game" column="games" label="GP" :sort="sort" @sort="changeSort" /><SeasonSortHeader v-for="[key,label] in columns" :key="key" :column="key" :label="label" :sort="sort" :description="pairs[key] ? `Sort by ${label} percentage` : key === 'perimeter_contests' ? 'Sort by perimeter contests' : key === 'rim_contests' ? 'Sort by rim contests' : undefined" @sort="changeSort" /></tr></thead>
      <tbody><template v-for="row in visibleRows" :key="row.player_id || row.team_id || row.name">
        <tr><th scope="row"><button v-if="profiles.has(row.player_id)" type="button" class="season-player-toggle" :aria-expanded="expandedPlayer===row.player_id" @click="togglePlayer(row.player_id)"><span aria-hidden="true">{{expandedPlayer===row.player_id?'▾':'▸'}}</span> {{row.name}}<small v-if="row.jersey_number != null"> #{{row.jersey_number}}</small></button><template v-else>{{row.name}}<small v-if="row.jersey_number != null"> #{{row.jersey_number}}</small></template></th><td v-if="showTeam">{{ teamName(row) ?? '—' }}</td><template v-if="showRatings"><td>{{ratingFor(row)?.rank ?? '—'}}</td><td>{{ratingText(ratingFor(row)?.rating)}}<small v-if="ratingFor(row)" class="season-percent">95%: {{ratingText(ratingFor(row).lower)}} to {{ratingText(ratingFor(row).upper)}}</small></td></template><td v-if="!game">{{row.games}}</td><td v-for="[key] in columns" :key="key">{{stat(row,key)}}<small v-if="pairs[key]" class="season-percent">{{percentage(row,key)}}</small></td></tr>
        <tr v-if="profiles.has(row.player_id) && expandedPlayer===row.player_id"><td :colspan="columns.length+(game?1:2)+(showRatings?2:0)+(showTeam?1:0)"><SeasonPlayerCard :player="profiles.get(row.player_id)" :roster="rosters.get(row.player_id)" :descriptors="league.skill_descriptors" :rating="ratingFor(row)" :rating-reason="skillRatings?.reason || skillRatings?.uncertainty?.reason" /></td></tr>
      </template></tbody>
    </table>
  </div>
  <div v-if="pageSize" class="league-toolbar"><button :disabled="page===0" @click="page--">Previous players</button><span>{{page+1}} / {{pageCount}}</span><button :disabled="page+1>=pageCount" @click="page++">Next players</button></div>
</template>
<style scoped>
.season-table th .season-player-toggle {background:transparent;border:0;padding:0;text-align:left;color:#59d5fa;font:inherit}
.season-table th .season-player-toggle:hover {background:transparent;text-decoration:underline}
.season-table th .season-player-toggle:focus-visible {outline:2px solid #58ccec;outline-offset:4px}
</style>
