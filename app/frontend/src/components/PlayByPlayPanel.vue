<script setup>
import { computed, onBeforeUnmount, ref } from 'vue';
import { teamDisplayNames } from '../utils/teamIdentity';
const props = defineProps({ rows: { type: Array, default: () => [] }, gameState: { type: Object, default: null } });
const teamNames = computed(() => teamDisplayNames(props.gameState));
const copyStatus = ref('');
const copying = ref(false);
let copyStatusTimer;

function teamNickname(team) {
  const name = team === 'Team A' ? teamNames.value.team_a : team === 'Team B' ? teamNames.value.team_b : team;
  return String(name || '').trim().split(/\s+/).at(-1);
}

const displayPeriod = period => period === 'Regulation' ? '' : period;

function markdownCell(value) {
  return String(value ?? '').replace(/\\/g, '\\\\').replace(/\|/g, '\\|').replace(/\r\n|\r|\n/g, '<br>');
}

async function copyMarkdown() {
  if (!props.rows.length || copying.value) return;
  clearTimeout(copyStatusTimer);
  copyStatus.value = '';
  copying.value = true;
  const lines = props.rows.map(row => [
    [displayPeriod(row.period), row.clock].filter(Boolean).join(' '), row.score, teamNickname(row.team), row.event,
  ].map(markdownCell).join(' | '));
  const markdown = ['| Clock | Score | Team | Event |', '| --- | --- | --- | --- |', ...lines.map(line => `| ${line} |`)].join('\n');
  try {
    await navigator.clipboard.writeText(markdown);
    copyStatus.value = 'Copied!';
  } catch {
    copyStatus.value = 'Could not copy. Please try again.';
  } finally {
    copying.value = false;
    copyStatusTimer = setTimeout(() => { copyStatus.value = ''; }, 3000);
  }
}

onBeforeUnmount(() => clearTimeout(copyStatusTimer));
</script>

<template>
  <section class="play-by-play" aria-labelledby="dev-play-by-play-title">
    <header>
      <h3 id="dev-play-by-play-title">Play-By-Play</h3>
      <span>Newest first · Latest 240 events</span>
      <div class="copy-controls">
        <span role="status" aria-live="polite">{{ copyStatus }}</span>
        <button type="button" :disabled="!rows.length || copying" @click="copyMarkdown" title="Copy the listed events as a Markdown table">
          {{ copying ? 'Copying…' : 'Copy Markdown' }}
        </button>
      </div>
    </header>
    <div class="event-scroll" tabindex="0" aria-label="Play-by-play events">
      <table>
        <thead><tr><th>Clock</th><th>Score</th><th>Team</th><th>Event</th></tr></thead>
        <tbody>
          <tr v-if="!rows.length"><td colspan="4" class="empty">No events yet. Shots, rebounds, blocks, turnovers, steals, and violations will appear here.</td></tr>
          <tr v-for="row in rows" :key="row.id">
            <td class="clock"><span v-if="displayPeriod(row.period)">{{ displayPeriod(row.period) }}</span>{{ row.clock }}</td>
            <td class="score">{{ row.score }}</td>
            <td class="team">{{ teamNickname(row.team) }}</td>
            <td>{{ row.event }}</td>
          </tr>
        </tbody>
      </table>
    </div>
  </section>
</template>

<style scoped>
.play-by-play { margin: 12px 0 0; padding: 0; background: rgba(255,255,255,.95); border: 1px solid #ddd; border-radius: 8px; color: #333; overflow: hidden; font-size: 12px; box-shadow: 0 2px 6px rgba(0,0,0,.1); }
header { padding: 10px; display: flex; flex-wrap: wrap; align-items: baseline; justify-content: space-between; gap: 4px 10px; }
h3 { margin: 0; color: #333; font-size: 14px; font-weight: 600; text-transform: none; letter-spacing: normal; }
header span { font-size: 11px; color: #666; }
.copy-controls { display: flex; align-items: center; gap: 8px; margin-left: auto; }
.copy-controls button { padding: 4px 8px; border: 1px solid #bbb; border-radius: 4px; background: #f9fafb; color: #333; font: inherit; cursor: pointer; }
.copy-controls button:hover:not(:disabled) { background: #e5e7eb; }
.copy-controls button:disabled { opacity: 0.5; cursor: default; }
.event-scroll { max-height: 340px; overflow: auto; }
table { border-collapse: collapse; width: 100%; text-align: left; }
th, td { padding: 8px; vertical-align: top; border-top: 1px solid #e5e7eb; }
th { position: sticky; top: 0; background: #f3f4f6; z-index: 1; font-weight: 600; }
tbody tr:nth-child(even) { background: #f9fafb; }
.clock, .score, .team { white-space: nowrap; }
.clock, .score { font-variant-numeric: tabular-nums; }
.clock span { display: block; font-size: 10px; color: #666; margin-bottom: 2px; }
.empty { color: #666; padding: 14px 10px; }
</style>
