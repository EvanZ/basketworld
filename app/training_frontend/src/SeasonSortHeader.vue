<script setup>
defineProps({column: String, label: String, sort: Object, description: String})
defineEmits(['sort'])
</script>
<template>
  <th scope="col" :aria-sort="sort.key === column ? (sort.direction === 'asc' ? 'ascending' : 'descending') : 'none'">
    <button type="button" class="season-sort" :aria-label="`Sort by ${label}`" :title="description || `Sort by ${label}`" @click="$emit('sort',column)">
      {{label}} <span aria-hidden="true">{{sort.key === column ? (sort.direction === 'asc' ? '↑' : '↓') : '↕'}}</span>
    </button>
  </th>
</template>
<style scoped>
.season-table th .season-sort {background:transparent;border:0;padding:0;color:inherit;font:inherit;font-weight:inherit;border-radius:2px}
.season-table th .season-sort:hover {background:transparent;color:#58ccec}
.season-table th .season-sort:focus-visible {outline:2px solid #58ccec;outline-offset:4px}
.season-sort span {font-size:11px;color:#9cacc7}
</style>
