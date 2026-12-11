<script setup>
import { computed } from 'vue';
import { teamDisplayNames } from '@/utils/teamIdentity';
const props = defineProps({ state: Object, draft: Object, busy: Boolean, updating: Boolean, error: String,
  disabled: Boolean, selected: Number, names: Object, numbers: Object, playing: Boolean, canPlay: Boolean });
const emit = defineEmits(['command', 'update:draft', 'select', 'step', 'play', 'pause']);
const status = computed(() => props.state?.situation || {});
const teams = computed(() => {
  const names = teamDisplayNames(props.state, { nicknameOnly: true });
  const userA = (props.state?.user_player_ids || props.state?.team_a_ids || []).includes(props.state?.team_a_ids?.[0] ?? 0);
  return [userA ? names.player : names.ai, userA ? names.ai : names.player];
});
const ids = computed(() => props.draft?.offense_team === 1 ? props.state.team_b_ids : props.state.team_a_ids);
const name = id => `${props.names?.[id] || `Player ${id}`} #${props.numbers?.[id] ?? id}`;
function update(key, value) {
  const next = { ...props.draft, [key]: value };
  if (key === 'offense_team') {
    const teamIds = value === 1 ? props.state.team_b_ids : props.state.team_a_ids;
    if (!teamIds.includes(next.ball_holder)) next.ball_holder = teamIds[0];
    next.offense_clearance = next.positions.map(() => false);
  }
  emit('update:draft', next);
}
function clearance(id, value) {
  const flags = [...props.draft.offense_clearance]; flags[id] = value; update('offense_clearance', flags);
}
</script>

<template>
  <section class="situation-panel" data-capture-hide aria-label="Situation mode">
    <div class="situation-bar">
      <button v-if="!status.active" :disabled="disabled || busy" @click="emit('command', 'begin')">Situation</button>
      <template v-else>
        <strong>{{ draft ? 'Editing situation' : 'Situation active' }}</strong>
        <template v-if="draft">
          <button :disabled="busy" @click="emit('command', 'apply')">Apply</button>
          <button :disabled="busy" @click="emit('command', 'cancel')">Cancel</button>
        </template>
        <template v-else>
          <button :disabled="busy || disabled" @click="emit('command', 'begin')">Edit</button>
          <button :disabled="busy || !status.can_reset" @click="emit('command', 'reset')">Reset situation</button>
          <button :disabled="busy" @click="emit('command', 'exit')">Exit</button>
          <button :disabled="busy || disabled || playing || state.done" @click="emit('step')">Step</button>
          <button :disabled="busy || disabled || state.done || (!canPlay && !playing)" :title="canPlay ? (playing ? 'Pause after any in-progress step; keep the current situation' : 'Play from the current situation') : 'Enable Player AI to play automatically'" @click="emit(playing ? 'pause' : 'play')"><font-awesome-icon :icon="['fas', playing ? 'pause' : 'play']" aria-hidden="true" /> {{ playing ? 'Pause' : 'Play' }}</button>
        </template>
      </template>
      <span v-if="busy">Updating situation…</span>
      <span v-else-if="!status.active">Arrange the current rosters on the 3D court.</span>
      <span v-else-if="!draft">Reset keeps the same players and skills; each attempt uses fresh randomness.</span>
    </div>
    <div v-if="draft" class="situation-editor">
      <label>Selected player <select :value="selected ?? ''" @change="emit('select', Number($event.target.value))">
        <option disabled value="">Click an avatar</option>
        <option v-for="(_, id) in draft.positions" :key="id" :value="id">{{ name(id) }}</option>
      </select></label>
      <label>Offense <select :value="draft.offense_team" :disabled="busy || !state.enable_multi_possession" @change="update('offense_team', Number($event.target.value))">
        <option :value="0">{{ teams[0] }}</option><option :value="1">{{ teams[1] }}</option>
      </select></label>
      <label>Ball handler <select :value="draft.ball_holder" :disabled="busy" @change="update('ball_holder', Number($event.target.value))">
        <option v-for="id in ids" :key="id" :value="id">{{ name(id) }}</option>
      </select></label>
      <label>Shot clock <input type="number" min="1" :max="state.shot_clock_steps" :value="draft.shot_clock" :disabled="busy" @input="update('shot_clock', Number($event.target.value))"></label>
      <label v-if="state.episode_end_mode === 'game_clock'">Game clock (seconds) <input type="number" min="1" :max="state.overtime_round ? state.overtime_seconds : state.game_clock_seconds" :value="draft.game_clock_remaining" :disabled="busy" @input="update('game_clock_remaining', Number($event.target.value))"></label>
      <label v-if="state.enable_multi_possession || state.require_all_offense_clear"><input type="checkbox" :checked="draft.clearance_achieved" :disabled="busy" @change="update('clearance_achieved', $event.target.checked)"> Ball cleared</label>
      <fieldset v-if="state.require_all_offense_clear"><legend>Players who have cleared</legend>
        <label v-for="id in ids" :key="id"><input type="checkbox" :checked="draft.offense_clearance[id]" :disabled="busy" @change="clearance(id, $event.target.checked)">{{ name(id) }}</label>
      </fieldset>
      <p>Click a player, then an empty hex to place them. Clicks work in both Orbit and Pan; drag to move the camera. A yellow arrow and ring mark the selected player; red marks an invalid destination.</p>
      <p class="draft-notice" role="status">{{ updating ? 'Updating policies and diagnostics…' : error ? 'Diagnostics unavailable for this edit.' : 'Policies and diagnostics update automatically. The selected player’s policy is shown on the court.' }} Compare actions uses this draft; no need to Apply first. Apply when ready to play; Cancel restores the original situation. Switching tabs keeps this draft.</p>
    </div>
    <p v-if="error" class="situation-error" role="alert">{{ error }}</p>
  </section>
</template>

<style scoped>
.situation-panel { margin: 8px 0; padding: 10px 12px; background: #14263b; border: 1px solid #36516b; border-radius: 8px; color: #e2e8f0; }
.situation-bar, .situation-editor { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
.situation-bar span { font-size: 12px; }
.situation-editor { padding-top: 12px; }
label { display: flex; align-items: center; gap: 5px; font-size: 13px; }
input[type=number] { width: 80px; }
button, select, input { padding: 5px 8px; border: 1px solid #9aafba; border-radius: 4px; }
button { background: #20344b; color: #f1f5f9; cursor: pointer; } button:disabled { opacity: .5; cursor: default; }
p { width: 100%; margin: 2px 0; font-size: 12px; color: #cbd5e1; }
.draft-notice { color: #f5cc82; } .situation-error { color: #fda4af; margin-top: 8px; }
fieldset { display: flex; flex-wrap: wrap; gap: 10px; }
</style>
