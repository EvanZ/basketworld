<script setup>
import {computed,ref} from 'vue'
import SeasonSortHeader from './SeasonSortHeader.vue'
import {sortRows,toggleSort} from './seasonTableSort'
const props=defineProps({ratings:Object, winScore:Boolean})
const sort=ref({key:'effect',direction:'desc'})
const columns=[['name','Skill'],['effect','Effect'],['lower','95% lower'],['upper','95% upper']]
const rows=computed(()=>sortRows(Object.entries(props.ratings.skills || {}).map(([key,value])=>({...value,key,name:value.label})),sort.value,(row,key)=>row[key]))
const fmt=v=>v==null?'—':Number(v).toFixed(2)
function changeSort(key) {sort.value=toggleSort(sort.value,key,key==='name')}
</script>
<template>
  <section :aria-label="winScore ? 'Season win-score skill effects' : 'Season skill effects'">
    <h4>{{ winScore ? 'Win-score skill effects' : 'Skill effects and player ratings' }}</h4>
    <p v-if="!ratings.available">{{ratings.reason}}</p>
    <template v-else>
      <p v-if="winScore">Estimated change in win score, in percentage points, from improving one player by one league-player standard deviation while holding teammates and opponent fixed. A win scores 100%, a tie 50%, and a loss 0%.</p>
      <p v-else>Effect of improving one player by one league-player standard deviation, holding teammates fixed, in net points per 100 possessions. Player ratings use these coefficients and are centered on the average league player.</p>
      <div class="season-table-scroll"><table class="season-table"><thead><tr><SeasonSortHeader v-for="[key,label] in columns" :key="key" :column="key" :label="label" :sort="sort" @sort="changeSort" /></tr></thead><tbody><tr v-for="row in rows" :key="row.key"><th scope="row">{{row.name}}<small v-if="!row.available" class="season-percent">{{row.reason}}</small></th><td>{{fmt(row.effect)}}</td><td>{{fmt(row.lower)}}</td><td>{{fmt(row.upper)}}</td></tr></tbody></table></div>
      <p>95% intervals resample teams and are conditional on the selected ridge penalty. {{ winScore ? 'The additive model is not bounded to 0–100%; these are associations for this checkpoint, not causal effects.' : 'Nearby ranks may be uncertain. These are skill-based predictions for this checkpoint, not player adjusted plus/minus.' }}</p>
      <p v-if="ratings.uncertainty && !ratings.uncertainty.available">{{ratings.uncertainty.reason}}</p>
      <p v-if="Object.keys(ratings.excluded_skills || {}).length">Ratings omit skills without between-roster variation; their effects are unavailable.</p>
      <details><summary>Skill regression evidence</summary>
        <p>{{ratings.evidence.teams}} roster compositions · {{ratings.evidence.players}} players · {{ratings.evidence.games}} games. More games do not create new roster compositions.</p>
        <p>Ridge penalty: {{ratings.selected_alpha}}. Nested validation holds out entire teams. Held-out matchup RMSE: {{fmt(ratings.validation.rmse)}} {{ winScore ? 'win-score percentage points' : 'points per 100 possessions' }}; R² versus zero: {{fmt(ratings.validation.r_squared_vs_zero)}} across {{ratings.validation.matchup_pairs}} matchup pairs.</p>
        <p>{{ratings.uncertainty.valid}} / {{ratings.uncertainty.requested}} valid team bootstrap draws. Estimator: {{ratings.estimator_version}}.</p>
      </details>
    </template>
  </section>
</template>
