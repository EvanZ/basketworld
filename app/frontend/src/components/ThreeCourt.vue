<script>
import { CourtScene } from '../three/courtScene.js';
// Register one module-level HMR handler. Registering it inside setup leaves
// callbacks tied to old component instances after Vue replaces the component.
const rendererSubscribers = new Set();
let CurrentCourtScene = CourtScene;
if (import.meta.hot) {
  import.meta.hot.accept('../three/courtScene.js', module => {
    if (!module) return;
    // Future mounts must use the same renderer as the patched live instances.
    CurrentCourtScene = module.CourtScene;
    for (const update of rendererSubscribers) update(CurrentCourtScene);
  });
}
</script>

<script setup>
import { ref, watch, onMounted, onBeforeUnmount } from 'vue';
import { buildTransition, canDribble, DEFAULT_3D_STEP_DURATION_MS, transitionDurationMs } from '@/three/presentation';
import { viewportOutcomeBanner } from '@/three/viewportOutcome';
import PhysicalAppearancePanel from './PhysicalAppearancePanel.vue';
import { DEFAULT_PHYSIQUE, migratePhysiqueSettings, validatePhysique, physiqueRosterKey, samplePhysiques } from '@/three/physique';

const props = defineProps({
  history: { type: Array, required: true }, active: Boolean, paused: Boolean,
  playbackRunning: Boolean,
  situationEditing: Boolean, situationSelected: { type: Number, default: null },
  duration: { type: Number, default: DEFAULT_3D_STEP_DURATION_MS }, captureMode: Boolean,
  captureProgress: { type: Number, default: 1 }, activePlayerId: Number,
  captureTimeMs: { type: Number, default: null },
  names: { type: Object, default: () => ({}) }, numbers: { type: Object, default: () => ({}) },
  skillMetadata: { type: Object, default: () => ({}) },
  policyLabels: { type: Array, default: () => ([]) },
});
const emit = defineEmits(['select', 'place', 'error']);
const canvas = ref(null), policyCanvas = ref(null), showGrid = ref(true), showNames = ref(true), viewportBanner = ref(null);
const cameraTool = ref('orbit');
const showJumbotron = ref(true);
const showCourtScore = ref(false);
// Reloading this component rebuilds the WebGL material after renderer edits.
const showSkillBoard = ref(true), pinnedSkillPlayer = ref(null);
watch(() => props.playbackRunning, running => { if (running) pinnedSkillPlayer.value = null; });
function selectPlayer(id) {
  if (!props.playbackRunning) pinnedSkillPlayer.value = id;
  emit('select', id);
}
function bannerPlayer(playerId) {
  if (playerId == null) return '';
  const number = props.numbers[playerId];
  const name = props.names[playerId];
  return `${number != null ? `#${number} ` : ''}${name ? String(name).trim().split(/\s+/).at(-1) : `Player ${playerId}`}`;
}
const storageKey = 'basketworld.3d.physique.v1';
function loadSettings() {
  try { const saved = JSON.parse(localStorage.getItem(storageKey)); const merged = migratePhysiqueSettings(saved || {}); if (!validatePhysique(merged)) return merged; } catch (_) { /* optional browser storage */ }
  return JSON.parse(JSON.stringify(DEFAULT_PHYSIQUE));
}
const physiqueSettings = ref(loadSettings()), physiques = ref([]), appearanceState = ref(null);
const samplingError = ref('');
let appliedSettings = JSON.parse(JSON.stringify(physiqueSettings.value));
const samplesByRoster = new Map();
let currentRosterKey = null;
function sampleRoster(state, force = false) {
  const key = physiqueRosterKey(state);
  if (!samplesByRoster.has(key) || force) {
    // A browser-only seed keeps appearance RNG separate from game/training RNG.
    const seed = crypto.getRandomValues(new Uint32Array(1))[0];
    try {
      samplesByRoster.set(key, samplePhysiques(state, appliedSettings, seed));
      samplingError.value = '';
    } catch (error) {
      samplingError.value = error.message;
      if (force) return false;
      // A new roster still needs drawable bodies if the experimental settings
      // cannot produce them. Keep the invalid experiment visible for editing.
      samplesByRoster.set(key, samplePhysiques(state, DEFAULT_PHYSIQUE, seed));
      samplingError.value = `${error.message.replace('Existing bodies were kept.', '')} The new roster is using default physique settings.`;
    }
  }
  currentRosterKey = key; physiques.value = samplesByRoster.get(key); appearanceState.value = state;
  return true;
}
function updatePhysiqueSettings(value) {
  physiqueSettings.value = value;
  samplingError.value = '';
  if (!validatePhysique(value)) {
    appliedSettings = JSON.parse(JSON.stringify(value));
    try { localStorage.setItem(storageKey, JSON.stringify(value)); } catch (_) { /* optional browser storage */ }
  }
}
function resamplePhysiques() {
  if (props.captureMode || validatePhysique(physiqueSettings.value) || !plans.length) return;
  if (!sampleRoster(plans.at(-1).state, true)) return;
  interruptedFrame = null;
  scene.setState(plans.at(-1), props.names, props.numbers, physiques.value); draw();
}
let scene, raf = 0, lastTime = null, progress = 1, plans = [], mounted = false, savedProgress = 1;
let interruptedFrame = null;
let visualTimeMs = 0;
// Apply renderer-only hot updates to this scene without dropping the loaded
// game, camera or sampled physiques. Invalidate painted textures as well.
function updateRenderer(Renderer) {
  if (!scene || !plans.length) return;
  Object.setPrototypeOf(scene, Renderer.prototype);
  scene.bindPointerHandlers({ onSelect: selectPlayer, onPlace: value => emit('place', value) });
  // A renderer edit can change clothing without changing roster inputs.
  delete scene.rosterKey;
  if (!scene.courtScoreboard) delete scene.layoutKey;
  if (scene.floorFg) delete scene.floorFg.userData.paintKey;
  scene.setState(plans.at(-1), props.names, props.numbers, physiques.value);
  scene.resize();
  draw();
}
rendererSubscribers.add(updateRenderer);
function cancel() { cancelAnimationFrame(raf); raf = 0; lastTime = null; }
function draw() {
  if (!scene || !props.active) return;
  try {
    scene.controls.enabled = !props.captureMode;
    scene.setCameraTool(cameraTool.value);
    scene.policyLabels = props.policyLabels;
    scene.situationEditing = props.situationEditing;
    scene.situationSelected = props.situationSelected;
    scene.skillBoardVisible = showSkillBoard.value;
    scene.courtScoreVisible = showCourtScore.value;
    scene.skillBoardMetadata = props.skillMetadata;
    const lastHolder = [...props.history].reverse().find(state => Number.isInteger(state.ball_holder) && state.ball_holder >= 0)?.ball_holder;
    scene.skillBoardPlayer = pinnedSkillPlayer.value ?? (props.situationEditing ? props.situationSelected : null) ?? plans.at(-1)?.state?.ball_holder ?? lastHolder;
    if (scene.situationMarker) scene.situationMarker.visible = props.situationEditing && scene.situationMarker.visible;
    const timeMs = props.captureMode ? props.captureTimeMs ?? plans.slice(0, -1).reduce((sum, plan) => sum + transitionDurationMs(plan.state, props.duration), 0) + props.captureProgress * transitionDurationMs(plans.at(-1)?.state, props.duration) : visualTimeMs;
    const banner = viewportOutcomeBanner(plans.at(-1), props.captureMode ? props.captureProgress : progress);
    if (banner?.kind !== viewportBanner.value?.kind || banner?.text !== viewportBanner.value?.text
      || banner?.playerId !== viewportBanner.value?.playerId) viewportBanner.value = banner;
    scene.draw(props.captureMode ? props.captureProgress : progress, { grid: showGrid.value, names: showNames.value, jumbotron: showJumbotron.value, activePlayerId: props.situationEditing ? props.situationSelected : props.activePlayerId, origin: props.captureMode ? null : interruptedFrame, timeMs });
  }
  catch (error) { cancel(); emit('error', error); }
}
function tick(time) {
  raf = 0;
  if (!props.active || props.paused || props.captureMode) { lastTime = null; return; }
  // Shader compilation or a background tab can delay a frame by seconds. Do
  // not turn that delay into an instant teleport through the whole action.
  if (lastTime !== null) {
    const elapsed = Math.min(100, Math.max(0, time - lastTime));
    visualTimeMs += elapsed;
    progress = Math.min(1, progress + elapsed / transitionDurationMs(plans.at(-1)?.state, props.duration));
  }
  lastTime = time; draw();
  if (progress < 1 || canDribble(plans.at(-1)?.state)) raf = requestAnimationFrame(tick); else lastTime = null;
}
function start() {
  if (!raf && (progress < 1 || canDribble(plans.at(-1)?.state)) && props.active && !props.paused && !props.captureMode) {
    lastTime = null; raf = requestAnimationFrame(tick);
  }
}
function sync(animate = true) {
  if (!scene || !props.history.length) return;
  let common = 0;
  while (common < plans.length && common < props.history.length && plans[common].state === props.history[common]) common++;
  const unchanged = common === plans.length && common === props.history.length;
  if (!unchanged) {
    interruptedFrame = animate && props.active && !props.captureMode && progress < 1
      && common === plans.length && props.history.length === plans.length + 1
      ? scene.frame : null;
  }
  plans.length = common;
  for (let i = common; i < props.history.length; i++) plans.push(buildTransition(props.history[i], props.history[i - 1], plans[i - 1], i));
  const state = plans.at(-1).state;
  if (physiqueRosterKey(state) !== currentRosterKey) sampleRoster(state);
  scene.setState(plans.at(-1), props.names, props.numbers, physiques.value);
  if (!unchanged) { cancel(); progress = animate && props.active && plans.length > 1 ? 0 : 1; }
  draw(); start();
}
// Live self-play appends to the same reactive array; replay/export replace it.
// Observe both without deep-watching every field in the recorded episode.
// App recomputes roster labels with every state. Process them together so a
// label watcher cannot consume the new step with animation disabled.
watch(() => [props.history, props.history.length, props.history.at(-1), props.names, props.numbers], () => sync(), { flush: 'post' });
watch(() => [props.captureProgress, props.captureTimeMs], draw, { flush: 'post' });
watch(() => props.captureMode, (value) => {
  if (value) { savedProgress = progress; cancel(); }
  else { sync(false); progress = savedProgress; draw(); start(); }
}, { flush: 'post' });
watch(() => props.paused, (value) => { if (value) cancel(); else start(); });
watch(() => props.active, (active) => {
  if (!mounted) return;
  if (active) { sync(false); progress = 1; scene.resize(); draw(); }
  else cancel();
}, { flush: 'post' });
watch([showGrid, showNames, showJumbotron, showSkillBoard, showCourtScore, pinnedSkillPlayer, () => props.activePlayerId, () => props.situationEditing, () => props.situationSelected], draw);
watch(cameraTool, draw);
watch(() => props.policyLabels, draw, { flush: 'post' });
watch(() => props.skillMetadata, draw, { flush: 'post' });
onMounted(() => {
  try {
    scene = new CurrentCourtScene(canvas.value, { policyCanvas: policyCanvas.value, onSelect: selectPlayer, onPlace: (value) => emit('place', value), onError: (error) => { cancel(); emit('error', error); } });
    mounted = true; sync(false);
  } catch (error) { scene?.dispose(); emit('error', error); }
});
onBeforeUnmount(() => { rendererSubscribers.delete(updateRenderer); cancel(); scene?.dispose(); });
defineExpose({
  prepareCapture({ pixelRatio } = {}) {
    if (!scene) throw new Error('3D court is not ready for capture');
    // A capture can follow a layout/viewport change before ResizeObserver runs.
    // Synchronize the drawing-buffer size and camera before increasing quality.
    scene.resize();
    const previous = scene.renderer.getPixelRatio();
    if (Number.isFinite(pixelRatio) && pixelRatio > 0) scene.renderer.setPixelRatio(pixelRatio);
    draw();
    return () => { scene.renderer.setPixelRatio(previous); draw(); };
  },
  // Read-only diagnostics are also useful for verifying exact endpoints and performance.
  snapshot() { return scene?.frame; },
});
</script>

<template>
  <div class="three-court">
    <div class="three-court-viewport">
      <canvas ref="canvas" class="three-court-canvas" :class="{ 'pan-active': cameraTool === 'pan' }" :aria-label="`3D basketball court. Drag to ${cameraTool}, scroll to zoom. ${situationEditing ? 'Click a player, then an empty hex to place them.' : 'Click a player to select them.'}`" />
      <canvas ref="policyCanvas" class="three-policy-canvas" :aria-label="policyLabels.length ? policyLabels.map(label => `${label.title}: ${label.rows.map(row => row.text).join(', ')}`).join('; ') : 'Policy labels hidden or unavailable'" />
      <div v-if="viewportBanner" class="three-outcome-banner" role="status" aria-live="polite">
        <div><strong>{{ viewportBanner.text }}</strong><span v-if="viewportBanner.playerId != null">{{ bannerPlayer(viewportBanner.playerId) }}</span></div>
      </div>
    </div>
    <div class="three-court-controls" data-capture-hide>
      <label><input v-model="showGrid" type="checkbox" :disabled="captureMode"> Hex grid</label>
      <label><input v-model="showNames" type="checkbox" :disabled="captureMode"> Names</label>
      <label><input v-model="showJumbotron" type="checkbox" :disabled="captureMode"> Jumbotron</label>
      <label><input v-model="showCourtScore" type="checkbox" :disabled="captureMode"> Court score &amp; clocks</label>
      <label><input v-model="showSkillBoard" type="checkbox" :disabled="captureMode"> Skill board</label>
      <button type="button" :disabled="captureMode" :aria-pressed="cameraTool === 'orbit'" @click="cameraTool = 'orbit'">Orbit</button>
      <button type="button" :disabled="captureMode" :aria-pressed="cameraTool === 'pan'" @click="cameraTool = 'pan'">Pan</button>
      <button type="button" :disabled="captureMode" @click="scene?.resetCamera()">Reset camera</button>
      <button type="button" :disabled="captureMode" @click="scene?.resetCamera(true)">Overhead</button>
      <span>Drag to {{ cameraTool }} · Right-drag to pan · Scroll to zoom</span>
      <span>FG% painted in front of the ball handler = current shot success chance</span>
      <span v-if="policyLabels.some(label => !label.floor)">Move / Pass / Shoot = player-first policy probability · Click a player to toggle their policy labels</span>
    </div>
    <PhysicalAppearancePanel :settings="physiqueSettings" :samples="physiques" :state="appearanceState"
      :names="names" :numbers="numbers" :disabled="captureMode" :sampling-error="samplingError" @update:settings="updatePhysiqueSettings" @sample="resamplePhysiques" />
  </div>
</template>

<style scoped>
.three-court { width: 100%; position: relative; background: #14232a; border-radius: 12px; overflow: hidden; }
.three-court-viewport { position: relative; }
.three-policy-canvas { position: absolute; inset: 0; width: 100%; height: 100%; pointer-events: none; }
.three-outcome-banner { position: absolute; top: 18px; left: 50%; transform: translateX(-50%); padding: 8px 16px; color: #fff; background: rgba(7, 25, 40, .9); border: 2px solid #ffca59; border-radius: 5px; font-size: clamp(16px, 2vw, 24px); text-shadow: 0 1px 2px #000; pointer-events: none; }
.three-outcome-banner > div { display: flex; gap: .65em; align-items: center; }
.three-outcome-banner strong { color: #ffca59; letter-spacing: .08em; text-transform: uppercase; }
.three-court-canvas { display: block; width: 100%; height: clamp(480px, 95vw, 1120px); touch-action: none; }
.three-court-canvas.pan-active { cursor: grab; }
.three-court-canvas.pan-active:active { cursor: grabbing; }
.three-court-controls { display: flex; gap: 12px; align-items: center; flex-wrap: wrap; padding: 9px 12px; color: #dae9e8; font-size: 12px; }
.three-court-controls label { display: flex; align-items: center; gap: 4px; }
.three-court-controls button { color: #e3eeed; background: #284149; border: 1px solid #45626a; border-radius: 5px; padding: 4px 8px; cursor: pointer; }
.three-court-controls button[aria-pressed="true"] { background: #386777; border-color: #a4dcea; }
.three-court-controls span { opacity: .7; }
</style>
