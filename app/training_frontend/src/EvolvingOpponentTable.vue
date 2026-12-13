<script setup>
import { computed, ref } from 'vue'
const props = defineProps({ rows: { type: Array, default: () => [] } })
const sort = ref('source_update')
const descending = ref(false)
const columns = [
  ['identity', 'Opponent'], ['source_update', 'Branched at update'], ['games', 'Games'],
  ['win_pct', 'Win %'], ['training_steps', 'Training steps'],
  ['learning_updates', 'Learning updates'], ['last_trained_at', 'Last trained at'],
]
const sorted = computed(() => [...props.rows].sort((a, b) => {
  const key = sort.value === 'identity' ? 'source_update' : sort.value
  const av = a[key], bv = b[key]
  if (av == null) return bv == null ? 0 : 1
  if (bv == null) return -1
  return (typeof av === 'string' ? av.localeCompare(bv) : av - bv) * (descending.value ? -1 : 1)
}))
function order(key) {
  descending.value = sort.value === key ? !descending.value : false
  sort.value = key
}
function display(row, key) {
  if (key === 'identity') return row.name || `ckpt${row.source_update}`
  if (row[key] == null) return '—'
  if (key === 'win_pct') return `${row[key].toFixed(1)}%`
  return typeof row[key] === 'number' ? row[key].toLocaleString() : row[key]
}
</script>
<template>
  <section v-if="rows.length" class="panel evolving-pool">
    <h3>main's opponent pool</h3>
    <div class="table-scroll"><table>
      <thead><tr><th v-for="[key, label] in columns" :key="key" :aria-sort="sort === key ? (descending ? 'descending' : 'ascending') : 'none'">
        <button type="button" @click="order(key)">{{ label }} {{ sort === key ? (descending ? '▼' : '▲') : '↕' }}</button>
      </th></tr></thead>
      <tbody><tr v-for="row in sorted" :key="row.identity"><td v-for="[key] in columns" :key="key">
        {{ display(row, key) }}<small v-if="key === 'identity' && row.retiring"> (retiring)</small>
      </td></tr></tbody>
    </table></div>
  </section>
</template>
<style scoped>
.table-scroll { overflow-x: auto; }
th button { font: inherit; color: inherit; background: transparent; border: 0; padding: .4rem; cursor: pointer; }
td { padding: .4rem; white-space: nowrap; }
</style>
