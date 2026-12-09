<script setup>
import { computed, ref } from 'vue'
import { seasonScatterData } from './seasonScatter.js'
import { downloadChartPng } from './chartPng.js'
const props = defineProps({ standings: { type: Array, default: () => [] }, seasonName: { type: String, default: '' } })
const svg = ref(null), error = ref('')
const data = computed(() => seasonScatterData(props.standings))
const x = value => 80 + (value - data.value.xMin) / (data.value.xMax - data.value.xMin) * 600
const y = value => 320 - value / 100 * 270
const xTicks = computed(() => Array.from({length: 5}, (_, i) => data.value.xMin + (data.value.xMax - data.value.xMin) * i / 4))
async function download() {
  error.value = ''
  try { await downloadChartPng(svg.value, { title: 'Net points and win percentage', subtitle: props.seasonName,
    footer: 'Team win percentage counts ties as half a win.', filename: 'season-net-points-win-percentage' }) }
  catch (e) { error.value = e.message }
}
</script>

<template>
  <section class="season-scatter" aria-label="Net points and win percentage">
    <div class="scatter-heading"><h4>Net points and win percentage</h4><button v-if="data.points.length" type="button" @click="download">↓ PNG</button></div>
    <p>Each dot is a team. Net points per 100 possessions is its scoring rate minus its opponents’ scoring rate; win percentage counts ties as half a win. <span v-if="data.correlation != null">Pearson r = {{ data.correlation.toFixed(3) }} ({{ data.points.length }} teams).</span></p>
    <p v-if="error" role="alert">{{ error }}</p>
    <p v-if="!data.points.length">The plot appears when teams have completed games with possession counts.</p>
    <svg v-else ref="svg" viewBox="0 0 720 375" role="img" aria-label="Scatter plot of team net points per 100 possessions versus win percentage">
      <defs><clipPath id="season-scatter-clip"><rect x="80" y="50" width="600" height="270" /></clipPath></defs>
      <g v-for="tick in [0,25,50,75,100]" :key="tick"><line x1="80" x2="680" :y1="y(tick)" :y2="y(tick)" class="grid" /><text x="70" :y="y(tick) + 4" text-anchor="end">{{ tick }}%</text></g>
      <g v-for="tick in xTicks" :key="tick"><line :x1="x(tick)" :x2="x(tick)" y1="50" y2="320" class="grid" /><text :x="x(tick)" y="342" text-anchor="middle">{{ tick.toFixed(0) }}</text></g>
      <g clip-path="url(#season-scatter-clip)">
        <line v-if="data.line" :x1="x(data.xMin)" :y1="y(data.line.intercept + data.line.slope * data.xMin)" :x2="x(data.xMax)" :y2="y(data.line.intercept + data.line.slope * data.xMax)" class="trend" />
        <circle v-for="point in data.points" :key="point.id" :cx="x(point.x)" :cy="y(point.y)" r="5" tabindex="0" class="dot"><title>{{ point.name }} · {{ point.x.toFixed(1) }} net points per 100 · {{ point.y.toFixed(1) }}% · {{ point.games }} games</title></circle>
      </g>
      <text x="380" y="370" text-anchor="middle">Net points per 100 possessions</text>
      <text x="18" y="185" text-anchor="middle" transform="rotate(-90 18 185)">Win percentage</text>
    </svg>
  </section>
</template>

<style scoped>
.scatter-heading { display:flex; align-items:center; justify-content:space-between; gap:1rem; }
.season-scatter svg { display:block; width:min(100%, 850px); height:auto; background:#0c172b; border:1px solid #344158; }
svg text { fill:#c9d8e4; font:13px sans-serif; }
.grid { stroke:#344158; stroke-width:1; }
.trend { stroke:#ffca59; stroke-width:2; stroke-dasharray:7 5; }
.dot { fill:#5cbcff; stroke:#c9eeff; stroke-width:1; }
.dot:hover,.dot:focus { fill:#ffca59; stroke:#fff; outline:none; }
</style>
