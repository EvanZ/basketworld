<script setup>
import { computed } from 'vue';
import { SKILLS, PHYSIQUE_FIELDS, BODY_FIELDS, DEFAULT_PHYSIQUE, validatePhysique } from '@/three/physique';
const props = defineProps({ settings: Object, samples: Array, state: Object, names: Object, numbers: Object, disabled: Boolean, samplingError: String });
const emit = defineEmits(['sample', 'update:settings']);
const error = computed(() => validatePhysique(props.settings));
const groups = computed(() => ['team_a', 'team_b'].map((key, index) => ({
  name: props.state?.league_rosters?.teams?.[key]?.name || (index ? 'Red team' : 'Blue team'),
  ids: props.state?.[`${key}_ids`] || (index ? props.state?.ai_player_ids : props.state?.user_player_ids)
    || (props.samples || []).map((_, i) => i).filter(i => (i < props.samples.length / 2) === !index),
})));
function updateField(key, value) { emit('update:settings', { ...props.settings, [key]: value }); }
function updateCorrelation(key, dim, value) {
  const correlations = JSON.parse(JSON.stringify(props.settings.correlations));
  correlations[key][dim] = value; emit('update:settings', { ...props.settings, correlations });
}
function inches(value) { const total = Math.round(value * 10) / 10; return `${Math.floor(total / 12)}′ ${(total % 12).toFixed(1)}″`; }
</script>

<template>
  <details class="physical-appearance" data-capture-hide>
    <summary>Player physiques · height, weight &amp; wingspan</summary>
    <p>Cosmetic only. Edit settings, then sample both teams. New rosters or random players sample automatically; measurements stay fixed during play and export.</p>
    <fieldset :disabled="disabled">
      <div class="physique-settings">
        <label v-for="[key, label, min, max, step] in PHYSIQUE_FIELDS" :key="key">{{ label }}
          <input type="number" :aria-label="label" :value="settings[key]" :min="min" :max="max" :step="step" @input="updateField(key, $event.target.value === '' ? '' : Number($event.target.value))">
        </label>
      </div>
      <details class="body-proportions">
        <summary>Body proportions and limits</summary>
        <p>Arm length (shoulder to fingertip) equals inseam. Wingspan sets limb length after shoulder width is accounted for; torso height fills the remaining height. Weight changes torso width; head size and torso depth stay fixed.</p>
        <div class="physique-settings">
          <label v-for="[key, label, min, max, step] in BODY_FIELDS" :key="key">{{ label }}
            <input type="number" :aria-label="label" :value="settings[key]" :min="min" :max="max" :step="step" @input="updateField(key, $event.target.value === '' ? '' : Number($event.target.value))">
          </label>
        </div>
        <p>Invalid body combinations are resampled, up to 128 attempts per player. Shoulder width is limited to 16–34% of height and inseam to 32–52%. Tight limits can change the resulting distributions.</p>
      </details>
      <p>Correlations: −1 to +1. Extra reach is wingspan beyond height; build is weight beyond the height adjustment. Each column’s squared correlations must total at most 1; the remainder supplies random variation.</p>
      <div class="physique-table-wrap"><table>
        <thead><tr><th>Skill</th><th>Height</th><th>Extra reach</th><th>Build</th></tr></thead>
        <tbody><tr v-for="[key, label] in SKILLS" :key="key"><th>{{ label }}</th>
          <td v-for="(dimension, dim) in ['Height', 'Extra reach', 'Build']" :key="dim"><input type="number" min="-1" max="1" step="0.05" :aria-label="`${label}: ${dimension} correlation`" :value="settings.correlations[key][dim]" @input="updateCorrelation(key, dim, $event.target.value === '' ? '' : Number($event.target.value))"></td>
        </tr></tbody>
      </table></div>
      <p v-if="error" class="physique-error" role="alert">{{ error }}</p>
      <p v-if="samplingError" class="physique-error" role="alert">{{ samplingError }}</p>
      <div class="physique-actions">
        <button type="button" :disabled="Boolean(error) || !samples?.length" @click="emit('sample')">Sample both rosters</button>
        <button type="button" @click="emit('update:settings', JSON.parse(JSON.stringify(DEFAULT_PHYSIQUE)))">Reset settings</button>
      </div>
    </fieldset>
    <p v-if="!state?.player_skill_distributions">This game lacks saved sampling metadata. Skill influences use percentile ranks across the loaded players, with tied skills treated equally.</p>
    <p>Display limits: height 5′0″–7′6″, weight 120–350 lb, wingspan from height −2″ to height +12″. Correlations are approximate after limits and when skills are correlated.</p>
    <div class="physique-table-wrap"><table class="physique-samples">
      <thead><tr><th>Player</th><th>Height</th><th>Weight</th><th>Wingspan</th><th>Arm / inseam</th><th>Torso height</th><th>Shoulder width</th></tr></thead>
      <tbody v-for="(group, index) in groups" :key="index">
        <tr><th colspan="7">{{ group.name }}</th></tr>
        <tr v-for="id in group.ids" :key="id">
          <td>{{ names?.[id] || `Player ${id}` }} #{{ numbers?.[id] ?? id }}</td>
          <template v-if="samples?.[id]"><td>{{ inches(samples[id].height) }}</td><td>{{ Math.round(samples[id].weight) }} lb</td><td>{{ inches(samples[id].wingspan) }}</td><td>{{ samples[id].armLength.toFixed(1) }}″</td><td>{{ samples[id].torsoHeight.toFixed(1) }}″</td><td>{{ samples[id].shoulderWidth.toFixed(1) }}″</td></template>
        </tr>
      </tbody>
    </table></div>
  </details>
</template>

<style scoped>
.physical-appearance { padding: 12px; color: #e3eeed; background: #1b303b; font-size: 13px; }
summary { cursor: pointer; font-weight: 700; }
p { margin: 10px 0; line-height: 1.4; }
fieldset { border: 0; padding: 0; margin: 0; min-width: 0; }
.physique-settings { display: grid; grid-template-columns: repeat(auto-fit,minmax(210px,1fr)); gap: 10px; }
label { display: flex; flex-direction: column; gap: 4px; }
input { width: 100%; max-width: 110px; box-sizing: border-box; background: #10222c; color: #fff; padding: 5px; border: 1px solid #66808d; border-radius: 4px; }
.physique-table-wrap { overflow-x: auto; }
table { width: 100%; border-collapse: collapse; margin: 8px 0; }
th,td { text-align: left; padding: 5px 8px; border-bottom: 1px solid #38515f; }
th[colspan] { background: #294552; }
.physique-actions { display: flex; gap: 10px; margin: 12px 0; flex-wrap: wrap; }
button { padding: 7px 12px; border-radius: 5px; border: 1px solid #66808d; background: #284149; color: white; cursor: pointer; }
button:disabled { opacity: .5; cursor: default; }
.physique-error { color: #ffb5b5; }
</style>
