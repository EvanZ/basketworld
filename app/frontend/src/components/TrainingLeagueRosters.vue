<script setup>
import { computed, ref, watch } from 'vue';
import { teamDisplayNames } from '../utils/teamIdentity';
import { getTrainingLeagueRosters } from '../services/api';

const props = defineProps({ gameState: Object, disabled: Boolean });
const teamNames = computed(() => teamDisplayNames(props.gameState));
const emit = defineEmits(['load']);
const catalog = ref(null);
const playerRoster = ref('');
const opponentRoster = ref('');
const error = ref('');
let generation = 0;
watch([() => props.gameState?.run_id, () => props.gameState?.unified_policy_name], async () => {
  const current = ++generation;
  catalog.value = null;
  error.value = '';
  try {
    const result = await getTrainingLeagueRosters();
    if (current !== generation) return;
    catalog.value = result;
    playerRoster.value = props.gameState?.league_rosters?.player_roster_id || result.rosters?.[0]?.id || '';
    opponentRoster.value = props.gameState?.league_rosters?.opponent_roster_id || result.rosters?.[1]?.id || playerRoster.value;
  } catch (err) {
    if (current === generation) error.value = err.message;
  }
}, { immediate: true });

function load(random = false) {
  emit('load', {
    run_id: props.gameState.run_id,
    policy_name: props.gameState.unified_policy_name,
    league_sha256: random ? null : catalog.value.sha256,
    player_roster_id: random ? null : playerRoster.value,
    opponent_roster_id: random ? null : opponentRoster.value,
  });
}
</script>

<template>
  <details class="league-rosters">
    <summary>Training league rosters</summary>
    <p v-if="error" role="alert">{{ error }}</p>
    <p v-else-if="!catalog">Loading training league…</p>
    <p v-else-if="!catalog.available">{{ catalog.reason }}</p>
    <template v-else>
      <p>{{ catalog.name }} · version {{ catalog.version }}</p>
      <label>{{ gameState.league_rosters?.teams ? teamNames.player : 'Player team' }}
        <select v-model="playerRoster" aria-label="Player team" :disabled="disabled">
          <option v-for="roster in catalog.rosters" :key="roster.id" :value="roster.id">{{ roster.name }}</option>
        </select>
      </label>
      <label>{{ gameState.league_rosters?.teams ? teamNames.ai : 'Opponent team' }}
        <select v-model="opponentRoster" aria-label="Opponent team" :disabled="disabled">
          <option v-for="roster in catalog.rosters" :key="roster.id" :value="roster.id">{{ roster.name }}</option>
        </select>
      </label>
      <p>Load starts a new game with the saved players and skills. New Game keeps these rosters.</p>
      <button :disabled="disabled || !playerRoster || !opponentRoster" @click="load()">Load rosters</button>
    </template>
    <template v-if="gameState.league_rosters?.teams">
      <p><strong>Loaded:</strong> {{ gameState.league_rosters.teams.team_a.name }} vs {{ gameState.league_rosters.teams.team_b.name }}</p>
      <button :disabled="disabled" @click="load(true)">New game with random players</button>
    </template>
  </details>
</template>

<style scoped>
.league-rosters { margin: 12px 0; padding: 12px; border: 1px solid #aaa6; border-radius: 6px; }
summary { cursor: pointer; font-weight: 600; }
p { font-size: 0.85rem; margin: 8px 0; }
label { display: block; margin: 8px 0; font-size: 0.9rem; }
select { display: block; width: 100%; padding: 6px; margin-top: 4px; }
button { padding: 6px 10px; cursor: pointer; }
button:disabled { cursor: default; opacity: 0.5; }
</style>
