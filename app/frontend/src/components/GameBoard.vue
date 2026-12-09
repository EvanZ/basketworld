<script setup>
import { computed, ref, watch, onMounted, onBeforeUnmount, defineAsyncComponent } from 'vue';
import { getShotProbability, getPassStealProbabilities, renderGifFromPngs } from '@/services/api';
import { captureBoardPng, captureBoardPngBlob } from '@/utils/boardCapture';
import { actionAnimationTiming, hexDistance } from '@/utils/actionAnimationTiming';
import { basketballRotationDegrees } from '@/utils/basketballAnimation';
import {
  interactionHandDuration,
  interactionHandOpacity,
  interactionHandPairPose,
  shotReleaseGesture,
} from '@/utils/interactionHands';
import { nonShotOutcomeBannerPayload, reboundOutcomeBannerPayload } from '@/utils/outcomeBanners';
import { resolveRenderableState } from '@/utils/renderableState';
import { stableBoardViewBox } from '@/utils/boardViewBox';
import { resolveEpisodeSkillMetadata } from '@/utils/episodeSkillMetadata';
import { clockPresentation } from '@/utils/gameClockPresentation';
import { teamDisplayNames } from '@/utils/teamIdentity';
import { buildPolicyLabels } from '@/three/policyOverlay';
import basketworldLogo from '@/assets/basketworld-logo.jpg';

const ThreeCourt = defineAsyncComponent(() => import('./ThreeCourt.vue'));
const threeCourtRef = ref(null);
const boardRootRef = ref(null);
const threeError = ref('');
const props = defineProps({
  allow3d: { type: Boolean, default: false },
  situationEditing: Boolean, situationSelected: { type: Number, default: null },
  playbackRunning: Boolean,
  animationPaused: { type: Boolean, default: false },
  animationDuration: { type: Number, default: 900 },
  captureProgress: { type: Number, default: 1 },
  captureTimeMs: { type: Number, default: null },
  gameHistory: {
    type: Array,
    required: true,
  },
  showGhostTrails: {
    type: Boolean,
    default: true,
  },
  showEpisodeOutcome: {
    type: Boolean,
    default: true,
  },
  // During GIF capture, let the terminal action play before the final game
  // title replaces it for the held closing frame.
  showEndGameOutcome: {
    type: Boolean,
    default: true,
  },
  playbookOverlay: {
    type: Object,
    default: null,
  },
  activePlayerId: {
    type: Number,
    default: null,
  },
  policyProbabilities: {
    type: Object,
    default: null,
  },
  isManualStepping: {
    type: Boolean,
    default: false,
  },
  isShotClockUpdating: {
    type: Boolean,
    default: false,
  },
  selectedActions: {
    type: Object,
    default: () => ({}),
  },
  shotAccumulator: {
    type: Object,
    default: () => ({}),
  },
  shotCellsClickable: {
    type: Boolean,
    default: false,
  },
  shotChartCountOnly: {
    type: Boolean,
    default: false,
  },
  selectedShotCells: {
    type: Array,
    default: () => [],
  },
  hidePlayers: {
    type: Boolean,
    default: false,
  },
  hideClockOverlays: {
    type: Boolean,
    default: false,
  },
  showReboundSkills: {
    type: Boolean,
    default: false,
  },
  reboundSkillOverrides: {
    type: Object,
    default: () => ({}),
  },
  disableTransitions: {
    type: Boolean,
    default: false,
  },
  moveProgress: {
    type: Number,
    default: 1,
  },
  reboundProgress: {
    type: Number,
    default: null,
  },
  passAnimationStyle: {
    type: String,
    default: 'projectile',
  },
  shotChartLabel: {
    type: String,
    default: '',
  },
  reboundTargetOverlay: {
    type: Object,
    default: null,
  },
  showReboundDistribution: {
    type: Boolean,
    default: false,
  },
  hidePassRays: {
    type: Boolean,
    default: false,
  },
  showReboundPreviewShotTrajectory: {
    type: Boolean,
    default: false,
  },
  placementMode: {
    type: Boolean,
    default: false,
  },
  placementPositions: {
    type: Array,
    default: null,
  },
  placementBallHolder: {
    type: Number,
    default: null,
  },
  placementEditable: {
    type: Boolean,
    default: false,
  },
  placementPassProbs: {
    type: Object,
    default: () => ({}),
  },
  allowShotClockAdjustment: {
    type: Boolean,
    default: true,
  },
  disableBackendValueFetches: {
    type: Boolean,
    default: false,
  },
  allowPositionDrag: {
    type: Boolean,
    default: true,
  },
  minimalChrome: {
    type: Boolean,
    default: false,
  },
  showCoordinates: {
    type: Boolean,
    default: false,
  },
  playerDisplayNames: {
    type: Object,
    default: () => ({}),
  },
  playerJerseyNumbers: {
    type: Object,
    default: () => ({}),
  },
  playerAi: {
    type: Boolean,
    default: true,
  },
  playerDeterministic: {
    type: Boolean,
    default: false,
  },
  opponentDeterministic: {
    type: Boolean,
    default: true,
  },
  fastSelfPlayMode: {
    type: Boolean,
    default: false,
  },
  fastSelfPlayWarming: {
    type: Boolean,
    default: false,
  },
  fastModeLocked: {
    type: Boolean,
    default: false,
  },
  showOpponentActions: {
    type: Boolean,
    default: false,
  },
  showGhostTrailsControl: {
    type: Boolean,
    default: true,
  },
  musicEnabled: {
    type: Boolean,
    default: true,
  },
  musicVolume: {
    type: Number,
    default: 0.45,
  },
  forcedEpisodeOutcome: {
    type: Object,
    default: null,
  },
});

const courtView = ref(props.allow3d ? '3d' : '2d');
const threeLoaded = ref(props.allow3d);
watch(courtView, (view) => { if (view === '3d') threeLoaded.value = true; });
watch(() => props.situationEditing, editing => { if (editing) { courtView.value = '3d'; threeLoaded.value = true; } });

const emit = defineEmits([
  'situation-select', 'situation-place',
  'update:activePlayerId',
  'update-player-position',
  'adjust-shot-clock',
  'update-placement',
  'select-shot-cell',
  'toggle-player-ai',
  'toggle-player-deterministic',
  'toggle-opponent-deterministic',
  'toggle-fast-self-play',
  'toggle-show-opponent-actions',
  'toggle-show-ghost-trails',
  'toggle-music',
  'update-music-volume',
]);

// ------------------------------------------------------------
//  HEXAGON GEOMETRY — POINTY-TOP, ODD-R OFFSET  (matches Python)
// ------------------------------------------------------------

const HEX_RADIUS = 36;  // pixel radius of one hexagon corner-to-center
// The basketball artwork uses normalized unit coordinates. This one value
// scales the body, all three seams, and their strokes everywhere it appears.
const BASKETBALL_SCALE = 0.36;
const BASKETBALL_RADIUS = HEX_RADIUS * BASKETBALL_SCALE;
// Uniform artwork is authored against the whole normalized hex cell: the arms
// meet its side edges and the two shorts legs meet its lower sloped edges.
const PLAYER_UNIFORM_RADIUS = HEX_RADIUS;
const SQRT3 = Math.sqrt(3);
const HEX_HALF_WIDTH = HEX_RADIUS * SQRT3 * 0.5;
const PASS_COS_EPS = 1e-9;
// Axial direction vectors (q, r) aligned with ActionType ordering (E, NE, NW, W, SW, SE)
const HEX_DIRECTIONS = [
  [1, 0],
  [1, -1],
  [0, -1],
  [-1, 0],
  [-1, 1],
  [0, 1],
];
const PLAYBOOK_TRAJECTORY_COLORS = ['#38bdf8', '#34d399', '#f472b6', '#f59e0b', '#a78bfa', '#fb7185'];
const PASS_ACTION_TO_DIR = {
  PASS_E: 0,
  PASS_NE: 1,
  PASS_NW: 2,
  PASS_W: 3,
  PASS_SW: 4,
  PASS_SE: 5,
};

// Axial (q,r) → pixel cartesian (x,y) for pointy-topped hexes.
// Formula identical to the one in basketworld_env_v2.py:_render_visual.
function axialToCartesian(q, r) {
  const x = HEX_RADIUS * (Math.sqrt(3) * q + Math.sqrt(3) / 2 * r);
  // Positive Y increases downward, matching the environment's coordinate system
  const y = HEX_RADIUS * (1.5 * r);
  return { x, y };
}
// Helper function from Python environment to get axial coordinates for "odd-r"
function offsetToAxial(col, row) {
  const q = col - ((row - (row & 1)) >> 1);
  const r = row;
  return { q, r };
}

function toIdSet(values) {
  const out = new Set();
  if (!Array.isArray(values)) return out;
  for (const raw of values) {
    const pid = Number(raw);
    if (Number.isFinite(pid)) out.add(pid);
  }
  return out;
}

function getPlayableOwnershipSets(gameState) {
  // In continuous games Team A/B are stable blue/red rosters while
  // offense_ids/defense_ids change with possession. Prefer explicit owner
  // fields, with Team A/B as the multi-possession fallback—never the active
  // offense/defense role.
  const isMultiPossession = gameState?.enable_multi_possession === true;
  const userIds = toIdSet(
    gameState?.playable_user_ids
      ?? gameState?.user_player_ids
      ?? (isMultiPossession ? gameState?.team_a_ids : undefined),
  );
  const aiIds = toIdSet(
    gameState?.playable_ai_ids
      ?? gameState?.ai_player_ids
      ?? (isMultiPossession ? gameState?.team_b_ids : undefined),
  );
  return { userIds, aiIds };
}

function getPlayerOwner(gameState, playerId) {
  if (!gameState) return null;
  const { userIds, aiIds } = getPlayableOwnershipSets(gameState);
  if (userIds.has(playerId)) return 'user';
  if (aiIds.has(playerId)) return 'ai';
  return null;
}

const teamNames = computed(() => teamDisplayNames(currentGameState.value));

function getPlayerDisplayName(playerId) {
  const id = Number(playerId);
  if (!Number.isFinite(id)) return '';
  const map = props.playerDisplayNames && typeof props.playerDisplayNames === 'object'
    ? props.playerDisplayNames
    : {};
  const raw = map[id] ?? map[String(id)];
  if (typeof raw !== 'string') return '';
  return raw.trim().toUpperCase();
}

function getPlayerJerseyNumber(playerId) {
  const id = Number(playerId);
  if (!Number.isFinite(id)) return '';
  const map = props.playerJerseyNumbers && typeof props.playerJerseyNumbers === 'object'
    ? props.playerJerseyNumbers
    : {};
  const raw = map[id] ?? map[String(id)];
  const jersey = typeof raw === 'string' ? raw.trim() : String(raw ?? '').trim();
  if (!jersey) return String(id);
  return jersey;
}

function getOutcomePlayerLabel(playerId) {
  const id = Number(playerId);
  if (!Number.isFinite(id)) return 'Unknown';
  const displayName = getPlayerDisplayName(id);
  if (displayName) return displayName;
  return `Player ${id}`;
}

function hasOutcomePlayer(playerId) {
  return Number.isFinite(Number(playerId));
}

function getTurnoverOutcomeText(outcome) {
  const stolenBy = Number(outcome?.stolenBy);
  if (Number.isFinite(stolenBy)) {
    return `Stolen by ${getOutcomePlayerLabel(stolenBy)}!`;
  }
  return 'Turnover!';
}

function reboundSkillLabel(playerId) {
  if (!props.showReboundSkills) return '';
  const overrides = props.reboundSkillOverrides || {};
  const liveSkills = episodeSkillMetadata.value.player_rebound_skills || {};
  const raw = overrides[String(playerId)] ?? overrides[playerId] ?? liveSkills[String(playerId)] ?? liveSkills[playerId];
  const numeric = Number(raw);
  if (!Number.isFinite(numeric)) return '';
  const sign = numeric >= 0 ? '+' : '';
  return `REB ${sign}${numeric.toFixed(1)}`;
}

function normalizedLatentSkill(value) {
  const numeric = Number(value);
  if (!Number.isFinite(numeric)) return 0.5;
  return Math.max(0, Math.min(1, 1 / (1 + Math.exp(-numeric))));
}

function playerSkillGauges(player) {
  const metadata = episodeSkillMetadata.value;
  const raw = metadata.player_episode_skills?.[String(player.id)]
    ?? metadata.player_episode_skills?.[player.id];
  if (!raw || typeof raw !== 'object') return [];
  const reboundSkill = metadata.player_rebound_skills?.[String(player.id)]
    ?? metadata.player_rebound_skills?.[player.id];
  const reboundGauge = Number.isFinite(Number(reboundSkill))
    ? [{ key: 'rebound', label: 'R', value: normalizedLatentSkill(reboundSkill) }]
    : [];
  const contestGauge = Number.isFinite(Number(raw.shot_contest))
    ? [{ key: 'shot-contest', label: 'C', value: normalizedLatentSkill(raw.shot_contest) }]
    : [];
  if (player.isOffense) {
    const shooting = metadata.player_shooting_skills?.[String(player.id)]
      ?? metadata.player_shooting_skills?.[player.id]
      ?? {};
    return [
      { key: 'layup', label: 'L', value: Math.max(0, Math.min(1, Number(shooting.layup) || 0)) },
      { key: 'three', label: '3', value: Math.max(0, Math.min(1, Number(shooting.three_pt) || 0)) },
      { key: 'dunk', label: 'D', value: Math.max(0, Math.min(1, Number(shooting.dunk) || 0)) },
      { key: 'handling', label: 'H', value: normalizedLatentSkill(raw.ball_handling) },
      { key: 'passing', label: 'P', value: normalizedLatentSkill(raw.passing) },
      ...reboundGauge,
    ];
  }
  return [
    { key: 'pressure', label: 'P', value: normalizedLatentSkill(raw.pressure) },
    ...contestGauge,
    { key: 'steal', label: 'S', value: normalizedLatentSkill(raw.steal) },
    ...reboundGauge,
  ];
}

function playerSkillGaugeSpacing(player) {
  return playerSkillGauges(player).length > 5 ? 0.23 : 0.27;
}

function playerSkillGaugeTransform(player) {
  const center = draggedPlayerId === player.id ? draggedPlayerPos : player;
  return `translate(${center.x} ${center.y + (HEX_RADIUS * 0.34)})`;
}

function isPointerPassMode(gs) {
  return String(gs?.pass_mode || 'directional').toLowerCase() === 'pointer_targeted';
}

function getPointerPassTeammates(gs, passerId) {
  if (!gs || passerId === null || passerId === undefined) return [];
  const pid = Number(passerId);
  const offense = Array.isArray(gs.offense_ids) ? gs.offense_ids : [];
  const defense = Array.isArray(gs.defense_ids) ? gs.defense_ids : [];
  const team = offense.includes(pid) ? offense : defense.includes(pid) ? defense : [];
  return team
    .filter((tid) => Number(tid) !== pid)
    .map((tid) => Number(tid))
    .filter((tid) => Number.isFinite(tid))
    .sort((a, b) => a - b)
    .slice(0, 6);
}

function resolvePassTargetFromAction(gs, passerId, action) {
  if (!gs || !action || passerId === null || passerId === undefined) return null;

  const directMatch = String(action).match(/^PASS->(\d+)$/);
  if (directMatch) {
    const targetId = Number(directMatch[1]);
    return Number.isFinite(targetId) ? targetId : null;
  }

  if (!String(action).startsWith('PASS_')) return null;

  if (isPointerPassMode(gs)) {
    const slotIdx = PASS_ACTION_TO_DIR[action];
    if (slotIdx === undefined) return null;
    const teammates = getPointerPassTeammates(gs, passerId);
    if (slotIdx < 0 || slotIdx >= teammates.length) return null;
    return teammates[slotIdx];
  }

  return null;
}

function getRenderablePlayers(gameState) {
  if (!gameState || !gameState.positions) return [];
  // The state returned after a pass already belongs to its receiver.  The
  // pre-action snapshot is solely the origin for a transient trajectory; using
  // it as the board state makes the ball visibly snap back to the passer until
  // the following simulation tick arrives.
  const { positions, ballHolder } = resolveRenderableState(gameState);
  return positions.map((pos, index) => {
    const [q, r] = pos;
    const { x, y } = axialToCartesian(q, r);
    const isOffense = gameState.offense_ids.includes(index);
    const hasBall = ballHolder === index;
    const owner = getPlayerOwner(gameState, index);
    return { id: index, x, y, isOffense, hasBall, owner };
  });
}

const svgRef = ref(null);
const draggedPlayerId = ref(null);
const draggedPlayerPos = ref({ x: 0, y: 0 });
const isDragging = ref(false);
const passStealProbs = ref({});
const ballColor = '#ffa500';
const PASS_FLASH_BASE_DURATION_MS = 1100;
const SHOT_FLASH_BASE_DURATION_MS = 1100;
const REBOUND_FLASH_BASE_DURATION_MS = 650;
const REBOUND_OVERLAY_REVEAL_PROGRESS = 0.45;
const PROJECTILE_ARROW_LENGTH_SCALE = 0.5;
const passFlash = ref(null);
let passFlashSerial = 0;
const passFlashNowMs = ref(0);
const passFlashRaf = ref(null);
const passFlashTimeout = ref(null);
const liveInteractionHandFlashes = ref([]);
const liveInteractionHandNowMs = ref(0);
const liveInteractionHandRaf = ref(null);
let liveInteractionHandSerial = 0;
const reboundFlash = ref(null);
const reboundFlashNowMs = ref(0);
const reboundFlashRaf = ref(null);
const reboundFlashTimeout = ref(null);
const shotFlash = ref(null);
let shotFlashSerial = 0;
const shotFlashNowMs = ref(0);
const shotFlashRaf = ref(null);
const shotFlashTimeout = ref(null);
const shotAttemptBanner = ref(null);
let shotAttemptBannerSerial = 0;
let shotAttemptBannerTimeout = null;
const PLAY_CALL_BADGE_DURATION_MS = 1400;
const playCallBadge = ref(null);
let playCallBadgeSerial = 0;
let playCallBadgeTimeout = null;
let lastPlayCallKey = null;
const lastShotAnimationKey = ref(null);
const shotJumpPlayerId = ref(null);
const shotJumpTimeout = ref(null);
const shotJumpIsDunk = ref(false);
const shotInFlightPlayerId = computed(() => {
  const shots = currentGameState.value?.last_action_results?.shots;
  if (!shots || Object.keys(shots).length === 0) return null;
  const entry = Object.entries(shots)[0];
  if (!entry || entry.length < 2) return null;
  const shooterId = Number(entry[0]);
  return Number.isNaN(shooterId) ? null : shooterId;
});
const showShotPressureRing = ref(true);
const showDefenderPressureShake = ref(true);
// Pass-success rays add useful diagnostic context, but keep the court uncluttered
// until the player explicitly asks for them.
const showPassRays = ref(false);
const passRaysVisible = computed(() => showPassRays.value && !props.hidePassRays);
const policyVisibility = ref(new Set()); // Player IDs with policy overlays shown
const showDownloadMenu = ref(false);
const downloadMenuRef = ref(null);
const isDownloadRunning = ref(false);
const clickTimeout = ref(null);
const SINGLE_CLICK_DELAY = 220;
const DRIBBLE_PERIOD_SECONDS = 0.5;
const DRIBBLE_AMPLITUDE_PX = HEX_RADIUS * 0.33;
const SHOOT_JUMP_PERIOD_SECONDS = 2.0;
const SHOOT_JUMP_AMPLITUDE_PX = HEX_RADIUS * 1.0;
const SHOOT_DUNK_AMPLITUDE_PX = HEX_RADIUS * 1.33;
const SHOOT_JUMP_SCALE = 1.2;
const SHOT_ATTEMPT_BANNER_DURATION_MS = 2000;
const SHOOT_DUNK_SCALE = 1.5;

function clearClickTimeout() {
  if (clickTimeout.value) {
    clearTimeout(clickTimeout.value);
    clickTimeout.value = null;
  }
}

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function reboundBannerText(actionResults) {
  const rebound = actionResults?.rebound
    || (Array.isArray(actionResults?.rebounds) ? actionResults.rebounds[0] : null);
  if (!rebound || typeof rebound !== 'object') return null;
  if (rebound.defensive) return 'Defense Rebound';
  if (rebound.offensive) return 'Offense Rebound';
  return null;
}

function shotOutcomeEventKey(state, shooterId, shotResult) {
  return [
    'shot-outcome',
    props.gameHistory.length,
    Number(shooterId),
    shotResult?.success ? 1 : 0,
    (shotResult?.is_three ?? shotResult?.isThree) ? 1 : 0,
    Number(state?.user_score ?? -1),
    Number(state?.ai_score ?? -1),
    Number(state?.completed_possessions ?? -1),
  ].join('|');
}

function shotAttemptBannerPayload(
  shotResult,
  actionResults = null,
  scoringTeam = null,
  eventKey = null,
  shooterId = null,
) {
  if (!shotResult || typeof shotResult !== 'object') return null;
  const made = Boolean(shotResult.success);
  const isThree = Boolean(shotResult.is_three ?? shotResult.isThree);
  return {
    key: eventKey,
    text: shotResult.blocked ? `Blocked by #${shotResult.blocker_id}` : `${made ? 'Made' : 'Missed'} ${isThree ? '3PT' : '2PT'}`,
    made,
    kind: shotResult.blocked ? 'blocked' : made ? 'made' : 'missed',
    scoringTeam: made ? scoringTeam : null,
    reboundText: made ? null : reboundBannerText(actionResults),
    playerId: Number.isInteger(shooterId) ? shooterId : null,
    rebound: made ? null : reboundOutcomeBannerPayload(actionResults),
  };
}

function shotAttemptBannerPayloadForState(state) {
  const actionResults = state?.last_action_results;
  const shots = actionResults?.shots;
  const firstShotEntry = shots && typeof shots === 'object'
    ? Object.entries(shots).find(([, result]) => result && typeof result === 'object')
    : null;
  const shooterId = firstShotEntry ? Number(firstShotEntry[0]) : null;
  const scoringTeam = Number.isFinite(shooterId)
    ? getPlayerOwner(state, shooterId)
    : null;
  const eventKey = firstShotEntry
    ? shotOutcomeEventKey(state, shooterId, firstShotEntry[1])
    : null;
  return shotAttemptBannerPayload(
    firstShotEntry?.[1],
    actionResults,
    scoringTeam,
    eventKey,
    shooterId,
  )
    ?? nonShotOutcomeBannerPayload(actionResults)
    ?? reboundOutcomeBannerPayload(actionResults);
}

function clearShotAttemptBanner() {
  if (shotAttemptBannerTimeout) {
    clearTimeout(shotAttemptBannerTimeout);
    shotAttemptBannerTimeout = null;
  }
  shotAttemptBanner.value = null;
}

function triggerShotAttemptBanner(
  shotResult,
  actionResults = null,
  scoringTeam = null,
  eventKey = null,
  shooterId = null,
) {
  const payload = shotAttemptBannerPayload(
    shotResult,
    actionResults,
    scoringTeam,
    eventKey,
    shooterId,
  );
  if (!payload) return;
  triggerOutcomeBanner(payload);
}

function triggerOutcomeBanner(payload) {
  if (!payload) return;
  clearShotAttemptBanner();
  const serialKey = ++shotAttemptBannerSerial;
  shotAttemptBanner.value = {
    ...payload,
    key: payload.key ?? serialKey,
  };
  shotAttemptBannerTimeout = setTimeout(() => {
    shotAttemptBanner.value = null;
    shotAttemptBannerTimeout = null;
  }, SHOT_ATTEMPT_BANNER_DURATION_MS);
}

function closeDownloadMenu() {
  showDownloadMenu.value = false;
}

function toggleDownloadMenu() {
  if (isDownloadRunning.value) return;
  showDownloadMenu.value = !showDownloadMenu.value;
}

function onGlobalMouseDown(event) {
  if (!showDownloadMenu.value) return;
  const root = downloadMenuRef.value;
  if (!root) return;
  if (root.contains(event.target)) return;
  closeDownloadMenu();
}

async function downloadBoardAsGif() {
  if (isDownloadRunning.value) return;
  isDownloadRunning.value = true;

  try {
    const targetDurationMs = 840; // Keep similar overall speed as prior single-step GIF capture.
    const frameCount = 24;
    const targetStepDurationMs = targetDurationMs / Math.max(1, frameCount - 1);
    const capturedFrames = [];
    const durations = [];
    const captureStartMs = performance.now();

    for (let i = 0; i < frameCount; i += 1) {
      const targetCaptureMs = captureStartMs + (i * targetStepDurationMs);
      const waitMs = targetCaptureMs - performance.now();
      if (waitMs > 0) {
        // eslint-disable-next-line no-await-in-loop
        await sleep(waitMs);
      }

      const capturedAtMs = performance.now();
      // eslint-disable-next-line no-await-in-loop
      const pngDataUrl = await renderStateToPng();
      if (pngDataUrl) {
        capturedFrames.push({ pngDataUrl, capturedAtMs });
      }
    }

    if (capturedFrames.length < 2) {
      throw new Error('Not enough frames to build GIF');
    }

    const frames = capturedFrames.map((f) => f.pngDataUrl);
    for (let i = 0; i < capturedFrames.length - 1; i += 1) {
      const deltaMs = Math.max(
        10,
        Number(capturedFrames[i + 1].capturedAtMs) - Number(capturedFrames[i].capturedAtMs),
      );
      durations.push(deltaMs / 1000);
    }
    durations.push(durations.length > 0 ? durations[durations.length - 1] : (targetStepDurationMs / 1000));

    const gifBlob = await renderGifFromPngs(frames, durations, targetStepDurationMs);
    const url = URL.createObjectURL(gifBlob);
    const link = document.createElement('a');
    const timestamp = new Date().toISOString().replace(/[:.]/g, '-').slice(0, -5);
    link.download = `basketworld-board-${timestamp}.gif`;
    link.href = url;
    link.click();
    URL.revokeObjectURL(url);
  } catch (err) {
    console.error('[GameBoard] Failed to download GIF:', err);
    alert('Failed to download animated GIF');
  } finally {
    isDownloadRunning.value = false;
  }
}

async function handleDownloadChoice(format) {
  closeDownloadMenu();
  if (format === 'gif') {
    await downloadBoardAsGif();
    return;
  }
  await downloadBoardAsImage();
}

function togglePolicyVisibility(playerId) {
  const next = new Set(policyVisibility.value);
  if (next.has(playerId)) {
    next.delete(playerId);
  } else {
    next.add(playerId);
  }
  policyVisibility.value = next;
}

function onThreePlayerSelect(playerId) {
  if (props.situationEditing) { emit('situation-select', playerId); return; }
  togglePolicyVisibility(playerId);
  emit('update:activePlayerId', playerId);
}

function showPoliciesForAllPlayers() {
  const positions = currentGameState.value?.positions;
  if (!positions || positions.length === 0) {
    policyVisibility.value = new Set();
    return;
  }
  policyVisibility.value = new Set(positions.map((_, idx) => idx));
}

function hideAllPolicies() {
  policyVisibility.value = new Set();
}

function toggleAllPolicies() {
  if (allPoliciesVisible.value) {
    hideAllPolicies();
  } else {
    showPoliciesForAllPlayers();
  }
}

function isPolicyVisible(playerId) {
  return policyVisibility.value.has(playerId);
}

function onPlayerClick(_event, player) {
  // If dragging, don't trigger click
  if (isDragging.value) return;
  if (!player) return;

  clearClickTimeout();
  clickTimeout.value = setTimeout(() => {
    togglePolicyVisibility(player.id);
    clickTimeout.value = null;
  }, SINGLE_CLICK_DELAY);
}

function onPlayerDoubleClick(_event, player) {
  if (!player) return;
  clearClickTimeout();
  emit('update:activePlayerId', player.id);
}

function getSvgPoint(clientX, clientY) {
  if (!svgRef.value) return { x: 0, y: 0 };
  const pt = svgRef.value.createSVGPoint();
  pt.x = clientX;
  pt.y = clientY;
  return pt.matrixTransform(svgRef.value.getScreenCTM().inverse());
}

function onMouseDown(event, player) {
  if (!player) return;
  if (!props.allowPositionDrag) return;
  if (props.isManualStepping) return;
  event.preventDefault();
  
  draggedPlayerId.value = player.id;
  // Initialize drag position to player's current center
  draggedPlayerPos.value = { x: player.x, y: player.y };
  
  isDragging.value = false; // Not dragging yet until moved
  
  // Global listeners for drag/up to handle out-of-element movement
  window.addEventListener('mousemove', onGlobalMouseMove);
  window.addEventListener('mouseup', onGlobalMouseUp);
}

function onGlobalMouseMove(event) {
  if (draggedPlayerId.value !== null) {
    if (!isDragging.value) isDragging.value = true;
    const { x, y } = getSvgPoint(event.clientX, event.clientY);
    draggedPlayerPos.value = { x, y };
  }
}

function onGlobalMouseUp(event) {
  if (draggedPlayerId.value !== null && isDragging.value) {
    const { x, y } = getSvgPoint(event.clientX, event.clientY);
    
    // Find nearest hex
    let bestHex = null;
    let minDist = Infinity;
    
    for (const hex of courtLayout.value) {
      const dist = Math.sqrt((hex.x - x) ** 2 + (hex.y - y) ** 2);
      if (dist < minDist) {
        minDist = dist;
        bestHex = hex;
      }
    }
    
    if (bestHex && minDist < HEX_RADIUS * 1.5) { // Threshold to snap
      // Check if valid move
      const pid = draggedPlayerId.value;
      const currentPos = currentGameState.value.positions[pid];
      const newPos = [bestHex.q, bestHex.r];
      
      // Check occupancy (except self)
      const isOccupied = currentGameState.value.positions.some((p, idx) => 
        idx !== pid && p[0] === newPos[0] && p[1] === newPos[1]
      );
      
      if (!isOccupied && (currentPos[0] !== newPos[0] || currentPos[1] !== newPos[1])) {
         if (props.placementMode && props.placementEditable) {
           emit('update-placement', { playerId: pid, q: newPos[0], r: newPos[1] });
         } else if (!props.placementMode) {
           emit('update-player-position', { playerId: pid, q: newPos[0], r: newPos[1] });
         }
      }
    }
  }
  
  draggedPlayerId.value = null;
  isDragging.value = false;
  window.removeEventListener('mousemove', onGlobalMouseMove);
  window.removeEventListener('mouseup', onGlobalMouseUp);
}


const currentGameState = computed(() => {
  const base = props.gameHistory.length > 0 ? props.gameHistory[props.gameHistory.length - 1] : null;
  if (!base) return null;
  if (!props.placementMode) return base;
  const cloned = { ...base };
  if (Array.isArray(props.placementPositions) && props.placementPositions.length === (base.positions?.length || 0)) {
    cloned.positions = props.placementPositions.map((pos) => [pos[0], pos[1]]);
  }
  if (props.placementBallHolder !== null && props.placementBallHolder !== undefined) {
    cloned.ball_holder = props.placementBallHolder;
  }
  return cloned;
});

// Analysis and placement tools continue to use their existing 2D surface.
const threeActive = computed(() => props.allow3d && courtView.value === '3d'
  && Boolean(currentGameState.value) && !props.placementMode && !props.hidePlayers && !props.playbookOverlay && !threeError.value);
function handleThreeError(error) {
  threeError.value = error?.message || '3D graphics are unavailable';
}

const episodeSkillMetadata = computed(() => resolveEpisodeSkillMetadata(
  currentGameState.value,
  props.gameHistory,
));

function playCallName(state, intentIndex) {
  const explicit = typeof state?.current_play_name === 'string'
    ? state.current_play_name.trim()
    : '';
  if (explicit) return explicit;
  const map = state?.play_name_map;
  const mapped = map && typeof map === 'object'
    ? (map[String(intentIndex)] ?? map[intentIndex])
    : null;
  if (typeof mapped === 'string' && mapped.trim()) return mapped.trim();
  return `Play ${intentIndex}`;
}

function clearPlayCallBadge() {
  if (playCallBadgeTimeout !== null) {
    clearTimeout(playCallBadgeTimeout);
    playCallBadgeTimeout = null;
  }
  playCallBadge.value = null;
}

function showPlayCallBadge(state, intentIndex) {
  clearPlayCallBadge();
  const offense = String(state?.offense_label || '').toLowerCase();
  const team = offense === 'user' ? 'player' : (offense === 'ai' ? 'ai' : 'offense');
  const serial = ++playCallBadgeSerial;
  playCallBadge.value = {
    key: `play-call-${serial}`,
    team,
    teamLabel: team === 'player' ? `${teamNames.value.player} Play` : (team === 'ai' ? `${teamNames.value.ai} Play` : 'Offense Play'),
    name: playCallName(state, intentIndex),
  };
  playCallBadgeTimeout = setTimeout(() => {
    if (playCallBadge.value?.key === `play-call-${serial}`) {
      playCallBadge.value = null;
    }
    playCallBadgeTimeout = null;
  }, PLAY_CALL_BADGE_DURATION_MS);
}

watch(
  () => ({
    active: Boolean(currentGameState.value?.intent_active_current),
    intentIndex: Number(currentGameState.value?.intent_index_current),
    segmentIndex: Number(currentGameState.value?.selector_segment_index_current ?? 0),
    transition: currentGameState.value?.selector_transition ?? null,
    offenseTeam: currentGameState.value?.offense_team ?? null,
    episodeKey: currentGameState.value?.replay_session_id ?? 'episode',
    state: currentGameState.value,
  }),
  (call) => {
    const transitionIntent = Number(call.transition?.intent_index);
    const intentIndex = Number.isFinite(transitionIntent)
      ? transitionIntent
      : call.intentIndex;
    const hasTransition = Boolean(call.transition)
      && Number.isFinite(transitionIntent);
    if ((!call.active && !hasTransition) || !Number.isFinite(intentIndex)) {
      lastPlayCallKey = null;
      clearPlayCallBadge();
      return;
    }
    const reason = call.transition?.reason || 'active';
    const key = `${call.episodeKey}:${call.offenseTeam || 'offense'}:${call.segmentIndex}:${intentIndex}:${reason}`;
    if (key === lastPlayCallKey) return;
    lastPlayCallKey = key;
    showPlayCallBadge(call.state, intentIndex);
  },
  { immediate: true },
);

watch(
  () => props.gameHistory.length,
  (length) => {
    if (length === 0) {
      lastPlayCallKey = null;
      clearPlayCallBadge();
    }
  },
);

// Derive directly from the visible state as well as the timed latch below.
// That makes the result readable on the shot frame even if a rapid self-play
// update arrives before the watcher has had a chance to display its flash.
const visibleShotAttemptBanner = computed(() =>
  shotAttemptBanner.value ?? shotAttemptBannerPayloadForState(currentGameState.value),
);

const scoreboardScoreCelebration = computed(() => {
  const banner = visibleShotAttemptBanner.value;
  if (!multiPossessionScoreboard.value || !banner?.made) return null;
  if (banner.scoringTeam !== 'user' && banner.scoringTeam !== 'ai') return null;
  return { team: banner.scoringTeam };
});

const allPoliciesVisible = computed(() => {
  const positions = currentGameState.value?.positions;
  if (!positions || positions.length === 0) return false;
  return policyVisibility.value.size === positions.length;
});

const blueHasPossession = computed(() => {
  const state = currentGameState.value;
  if (!state) return null;
  if (state.offense_label === 'user') return true;
  if (state.offense_label === 'ai') return false;
  const offenseOwner = state.team_ownership?.[state.offense_team];
  if (offenseOwner === 'user') return true;
  if (offenseOwner === 'ai') return false;
  return null;
});

const blueStateValue = computed(() => {
  const state = currentGameState.value;
  if (!state?.state_values || blueHasPossession.value === null) return null;
  const val = blueHasPossession.value
    ? state.state_values.offensive_value
    : state.state_values.defensive_value;
  return typeof val === 'number' ? val : null;
});

const redStateValue = computed(() => {
  const state = currentGameState.value;
  if (!state?.state_values || blueHasPossession.value === null) return null;
  const val = blueHasPossession.value
    ? state.state_values.defensive_value
    : state.state_values.offensive_value;
  return typeof val === 'number' ? val : null;
});

const sortedPlayers = computed(() => {
  const gs = currentGameState.value;
  if (!gs) return [];
  const players = getRenderablePlayers(gs);
  const activeId = props.activePlayerId;
  const ballHolderId = Number(gs.ball_holder);

  const others = players.filter(
    (p) => p.id !== activeId && p.id !== ballHolderId
  );
  const ballHolderPlayer =
    ballHolderId !== undefined && ballHolderId !== null && ballHolderId !== activeId
      ? players.find((p) => p.id === ballHolderId)
      : null;
  const activePlayer = activeId !== null ? players.find((p) => p.id === activeId) : null;

  return [
    ...others,
    ...(ballHolderPlayer ? [ballHolderPlayer] : []),
    ...(activePlayer ? [activePlayer] : []),
  ];
});

function dribbleDelay(playerId) {
  return `${(playerId % 3) * 0.08}s`;
}

// no-op

const courtLayout = computed(() => {
    const hexes = [];
    if (!currentGameState.value) return [];
    for (let r_off = 0; r_off < currentGameState.value.court_height; r_off++) {
        for (let c_off = 0; c_off < currentGameState.value.court_width; c_off++) {
            const { q, r } = offsetToAxial(c_off, r_off);
            const { x, y } = axialToCartesian(q, r);
            hexes.push({ q, r, x, y, key: `${q},${r}` });
        }
    }
    return hexes;
});

const courtHexPolygons = computed(() =>
  courtLayout.value.map((hex) => ({
    ...hex,
    points: hexPointsFor(hex.x, hex.y, HEX_RADIUS),
  }))
);

const shotCountsMap = computed(() => props.shotAccumulator || {});
const shotChartLabel = computed(() => props.shotChartLabel || '');
const shotChartTitlePos = computed(() => {
  const vbString = viewBox.value;
  if (!vbString) return { x: 0, y: 0 };
  const parts = vbString.split(' ').map((val) => Number(val));
  if (parts.length !== 4 || parts.some((n) => Number.isNaN(n))) {
    return { x: 0, y: 0 };
  }
  const [minX, minY, width, height] = parts;
  const paddingX = HEX_RADIUS * 1.5;
  const paddingY = HEX_RADIUS * 0.8;
  return {
    x: minX + width - paddingX,
    y: minY + height - paddingY,
  };
});

const shotCountsNormalized = computed(() => {
  const out = {};
  const src = shotCountsMap.value || {};
  for (const [rawKey, val] of Object.entries(src)) {
    if (!Array.isArray(val) || val.length < 2) continue;
    const attempts = Number(val[0]) || 0;
    const makes = Number(val[1]) || 0;
    if (attempts <= 0 && makes <= 0) continue;
    const key = String(rawKey || '').trim();
    const [qStr, rStr] = key.split(',');
    const q = Number(qStr);
    const r = Number(rStr);
    if (Number.isNaN(q) || Number.isNaN(r)) continue;
    const normalizedKey = `${q},${r}`;
    out[normalizedKey] = { attempts, makes };
  }
  return out;
});

function getShotCount(q, r) {
  if (q === undefined || r === undefined || q === null || r === null) return null;
  const key = `${q},${r}`;
  return shotCountsNormalized.value[key] || null;
}

const shotCountList = computed(() => {
  const entries = Object.entries(shotCountsNormalized.value || {});
  entries.sort((a, b) => a[0].localeCompare(b[0]));
  return entries.map(([key, val]) => ({
    key,
    q: Number(key.split(',')[0]),
    r: Number(key.split(',')[1]),
    attempts: val.attempts,
    makes: val.makes,
  }));
});

const hasShotCounts = computed(() => !props.placementMode && shotCountList.value.length > 0);

const shotOverlayPoints = computed(() => {
  if (!hasShotCounts.value) return [];
  return shotCountList.value.map((entry) => {
    const { x, y } = axialToCartesian(entry.q, entry.r);
    return {
      key: entry.key,
      x,
      y,
      attempts: entry.attempts,
      makes: entry.makes,
    };
  });
});

const maxShotAttempts = computed(() => {
  let max = 0;
  for (const pt of shotOverlayPoints.value) {
    if (pt.attempts > max) max = pt.attempts;
  }
  return max || 1;
});

const currentActionResults = computed(() => currentGameState.value?.last_action_results || null);

function actionResultsHaveShot(results) {
  const shots = results?.shots;
  return Boolean(shots && typeof shots === 'object' && Object.keys(shots).length > 0);
}

function actionResultsHaveRebound(results) {
  if (!results || typeof results !== 'object') return false;
  if (results.rebound && typeof results.rebound === 'object') return true;
  return Boolean(Array.isArray(results.rebounds) && results.rebounds.length > 0);
}

function actionResultsHaveShotForPlayer(results, playerId) {
  const shots = results?.shots;
  if (!shots || typeof shots !== 'object') return false;
  const pid = Number(playerId);
  if (!Number.isFinite(pid)) return false;
  return Object.prototype.hasOwnProperty.call(shots, String(pid))
    || Object.prototype.hasOwnProperty.call(shots, pid);
}

const isLiveReboundStepOverlay = computed(() =>
  props.reboundTargetOverlay?.source === 'live_rebound_step'
);

const shouldDelayLiveReboundOverlay = computed(() => (
  isLiveReboundStepOverlay.value
  && actionResultsHaveShot(currentActionResults.value)
  && actionResultsHaveRebound(currentActionResults.value)
));

const reboundOverlayRevealProgress = computed(() => {
  if (!shouldDelayLiveReboundOverlay.value) return 1;
  if (props.disableTransitions) {
    const progress = props.reboundProgress === null || props.reboundProgress === undefined
      ? props.moveProgress
      : props.reboundProgress;
    return Math.max(0, Math.min(1, Number(progress ?? 1)));
  }
  const flash = reboundFlash.value;
  if (!flash) return 1;
  const elapsed = Math.max(0, Number(reboundFlashNowMs.value ?? performance.now()) - Number(flash.startedAtMs));
  return Math.max(0, Math.min(1, elapsed / Number(flash.durationMs || REBOUND_FLASH_BASE_DURATION_MS)));
});

const showReboundTargetOverlay = computed(() => (
  !shouldDelayLiveReboundOverlay.value
  || reboundOverlayRevealProgress.value > 0
));

// The live rebound animation is an outcome visualization, not part of the
// optional probability distribution. Keep the ball flight and winner marker
// visible after every rebound while allowing the dense cell distribution to
// remain off by default.
const shouldShowReboundDistribution = computed(() => (
  props.showReboundDistribution || !isLiveReboundStepOverlay.value
));

const reboundTargetCells = computed(() => {
  if (!showReboundTargetOverlay.value) return [];
  if (props.placementMode) return [];
  const rawCells = props.reboundTargetOverlay?.target_cells;
  if (!Array.isArray(rawCells)) return [];
  return rawCells
    .map((cell) => {
      const q = Number(cell?.q);
      const r = Number(cell?.r);
      const prob = Number(cell?.prob);
      const index = Number(cell?.index);
      if (!Number.isFinite(q) || !Number.isFinite(r) || !Number.isFinite(prob) || prob <= 0) {
        return null;
      }
      const count = Number(cell?.count ?? cell?.total ?? 0);
      const chanceCount = Number(cell?.chance_count ?? cell?.chanceCount);
      const offensiveCount = Number(cell?.offensive_count ?? cell?.offensiveCount ?? 0);
      const orbPctRaw = Number(cell?.orb_pct ?? cell?.orbPct);
      const signedProbRaw = Number(cell?.signed_prob ?? cell?.signedProb);
      const explicitLabel = typeof cell?.label === 'string' ? cell.label : '';
      const reboundRateLabel = typeof cell?.rebound_rate_label === 'string'
        ? cell.rebound_rate_label
        : (typeof cell?.reboundRateLabel === 'string' ? cell.reboundRateLabel : '');
      return {
        key: `${q},${r}`,
        q,
        r,
        index: Number.isFinite(index) ? index : null,
        prob,
        count: Number.isFinite(count) ? count : 0,
        chanceCount: Number.isFinite(chanceCount) ? chanceCount : null,
        offensiveCount: Number.isFinite(offensiveCount) ? offensiveCount : 0,
        orbPct: Number.isFinite(orbPctRaw) ? orbPctRaw : null,
        signedProb: Number.isFinite(signedProbRaw) ? signedProbRaw : null,
        label: explicitLabel,
        reboundRateLabel,
      };
    })
    .filter(Boolean);
});

const hasReboundTargetOverlay = computed(() => {
  if (!shouldShowReboundDistribution.value) return false;
  if (!showReboundTargetOverlay.value) return false;
  if (reboundTargetCells.value.length > 0) return true;
  return Boolean(sampledReboundTargetKey.value && props.reboundTargetOverlay?.sampled_winner);
});

const reboundTargetOverlayPoints = computed(() => {
  if (reboundTargetCells.value.length === 0) return [];
  return reboundTargetCells.value.map((entry) => {
    const { x, y } = axialToCartesian(entry.q, entry.r);
    return {
      ...entry,
      x,
      y,
    };
  });
});

const maxReboundTargetProb = computed(() => {
  let max = 0;
  for (const pt of reboundTargetOverlayPoints.value) {
    if (pt.prob > max) max = pt.prob;
  }
  return max || 1;
});

const selectedShotCellPoints = computed(() => {
  const keys = Array.isArray(props.selectedShotCells) ? props.selectedShotCells : [];
  return keys
    .map((key) => {
      const [qStr, rStr] = String(key || '').split(',');
      const q = Number(qStr);
      const r = Number(rStr);
      if (!Number.isFinite(q) || !Number.isFinite(r)) return null;
      const { x, y } = axialToCartesian(q, r);
      return { key: `${q},${r}`, q, r, x, y };
    })
    .filter(Boolean);
});

const sampledReboundTargetKey = computed(() => {
  const target = props.reboundTargetOverlay?.sampled_target;
  if (!target) return '';
  const q = Number(target.q);
  const r = Number(target.r);
  if (!Number.isFinite(q) || !Number.isFinite(r)) return '';
  return `${q},${r}`;
});

const reboundTargetLabelPoints = computed(() => {
  const sampledKey = sampledReboundTargetKey.value;
  return reboundTargetOverlayPoints.value.filter((pt) => pt.prob >= 0.01 || pt.key === sampledKey);
});

const reboundOverlayTitle = computed(() => {
  if (!hasReboundTargetOverlay.value) return '';
  const explicitTitle = props.reboundTargetOverlay?.title;
  if (typeof explicitTitle === 'string' && explicitTitle.trim()) return explicitTitle.trim();
  const shot = props.reboundTargetOverlay?.shot || {};
  const isLiveRebound = props.reboundTargetOverlay?.source === 'live_rebound_step';
  const winner = props.reboundTargetOverlay?.sampled_winner || {};
  const pid = isLiveRebound
    ? (winner.player_id ?? winner.playerId ?? shot.player_id ?? shot.playerId)
    : (shot.player_id ?? shot.playerId);
  const shotType = shot.shot_type || shot.shotType || 'miss';
  const prefix = pid === undefined || pid === null ? 'Rebound target P' : `Rebound target P | P${pid}`;
  return `${prefix} ${shotType}`;
});

const reboundOverlaySummary = computed(() => {
  if (!hasReboundTargetOverlay.value) return '';
  const summary = props.reboundTargetOverlay?.summary;
  return typeof summary === 'string' ? summary.trim() : '';
});

function reboundTargetFill(input) {
  const pt = input && typeof input === 'object' ? input : null;
  const prob = pt ? Number(pt.prob || 0) : Number(input || 0);
  const denom = Math.max(1e-9, maxReboundTargetProb.value);
  const t = Math.max(0, Math.min(1, prob / denom));
  const alpha = 0.10 + 0.72 * Math.sqrt(t);
  const signedProb = Number(pt?.signedProb);
  if (Number.isFinite(signedProb)) {
    if (signedProb >= 0) {
      const r = Math.round(30 + (251 - 30) * t);
      const g = Math.round(64 + (146 - 64) * t);
      const b = Math.round(175 + (60 - 175) * t);
      return `rgba(${r}, ${g}, ${b}, ${alpha})`;
    }
    const r = Math.round(15 + (56 - 15) * t);
    const g = Math.round(118 + (189 - 118) * t);
    const b = Math.round(110 + (248 - 110) * t);
    return `rgba(${r}, ${g}, ${b}, ${alpha})`;
  }
  const r = Math.round(14 + (251 - 14) * t);
  const g = Math.round(165 + (191 - 165) * t);
  const b = Math.round(233 + (36 - 233) * t);
  return `rgba(${r}, ${g}, ${b}, ${alpha})`;
}

function reboundTargetStroke(pt) {
  if (pt?.key === sampledReboundTargetKey.value) {
    return 'rgba(251, 191, 36, 0.98)';
  }
  const denom = Math.max(1e-9, maxReboundTargetProb.value);
  const t = Math.max(0, Math.min(1, Number(pt?.prob || 0) / denom));
  const signedProb = Number(pt?.signedProb);
  if (Number.isFinite(signedProb)) {
    return signedProb >= 0
      ? `rgba(251, 146, 60, ${0.36 + 0.5 * t})`
      : `rgba(56, 189, 248, ${0.36 + 0.5 * t})`;
  }
  return `rgba(103, 232, 249, ${0.28 + 0.5 * t})`;
}

function reboundTargetStrokeWidth(pt) {
  return pt?.key === sampledReboundTargetKey.value ? 2.4 : 1.1;
}

function reboundTargetPctLabel(input) {
  const pt = input && typeof input === 'object' ? input : null;
  if (typeof pt?.label === 'string' && pt.label.trim()) return pt.label.trim();
  const prob = pt ? Number(pt.prob || 0) : Number(input || 0);
  const pct = prob * 100;
  if (pct >= 10) return `${pct.toFixed(0)}%`;
  if (pct >= 1) return `${pct.toFixed(1)}%`;
  return `${pct.toFixed(2)}%`;
}

function reboundTargetCountLabel(pt) {
  const count = Number(pt?.count || 0);
  const chanceCount = Number(pt?.chanceCount);
  if (count <= 0) return "";
  if (Number.isFinite(chanceCount) && chanceCount > 0) {
    return `n=${Math.round(count)}/${Math.round(chanceCount)}`;
  }
  return `n=${Math.round(count)}`;
}

function reboundTargetReboundRateLabel(pt) {
  if (typeof pt?.reboundRateLabel === 'string' && pt.reboundRateLabel.trim()) {
    return pt.reboundRateLabel.trim();
  }
  if (pt?.orbPct === null || pt?.orbPct === undefined) return "";
  const pct = Number(pt.orbPct) * 100;
  if (!Number.isFinite(pct)) return "";
  return `ORB ${pct.toFixed(0)}%`;
}

function handleShotCellClick(key, event = null) {
  if (!props.shotCellsClickable) return;
  emit('select-shot-cell', key, { shiftKey: Boolean(event?.shiftKey) });
}

function volumeFill(att) {
  return volumeFillFor(att, maxShotAttempts.value, 0.75);
}

function volumeFillFor(att, maxAttempts, alpha = 0.75) {
  const denom = Number(maxAttempts) > 0 ? Number(maxAttempts) : 1;
  const t = Math.max(0, Math.min(1, att / denom));
  // Lerp from deep navy to accent orange
  const start = [15, 23, 42];     // dark base
  const end = [251, 146, 60];     // warm accent
  const r = Math.round(start[0] + (end[0] - start[0]) * t);
  const g = Math.round(start[1] + (end[1] - start[1]) * t);
  const b = Math.round(start[2] + (end[2] - start[2]) * t);
  return `rgba(${r}, ${g}, ${b}, ${alpha})`;
}

function volumeStroke(att) {
  return volumeStrokeFor(att, maxShotAttempts.value, 0.9);
}

function volumeStrokeFor(att, maxAttempts, alpha = 0.9) {
  const denom = Number(maxAttempts) > 0 ? Number(maxAttempts) : 1;
  const t = Math.max(0, Math.min(1, att / denom));
  // Slightly brighter stroke
  const start = [56, 189, 248];
  const end = [251, 191, 36];
  const r = Math.round(start[0] + (end[0] - start[0]) * t);
  const g = Math.round(start[1] + (end[1] - start[1]) * t);
  const b = Math.round(start[2] + (end[2] - start[2]) * t);
  return `rgba(${r}, ${g}, ${b}, ${alpha})`;
}

function hexPointsFor(x, y, radius = HEX_RADIUS) {
  const pts = [];
  for (let i = 0; i < 6; i += 1) {
    const angleDeg = 60 * i + 30;
    const angleRad = (Math.PI / 180) * angleDeg;
    const px = x + radius * Math.cos(angleRad);
    const py = y + radius * Math.sin(angleRad);
    pts.push(`${px},${py}`);
  }
  return pts.join(' ');
}

function normalizeTrajectorySegment(rawSegment) {
  if (!rawSegment || typeof rawSegment !== 'object') return null;
  const start = Array.isArray(rawSegment.from) ? rawSegment.from : null;
  const end = Array.isArray(rawSegment.to) ? rawSegment.to : null;
  if (!start || !end || start.length < 2 || end.length < 2) return null;
  const startQ = Number(start[0]);
  const startR = Number(start[1]);
  const endQ = Number(end[0]);
  const endR = Number(end[1]);
  const count = Number(rawSegment.count || 0);
  if (
    [startQ, startR, endQ, endR, count].some((value) => Number.isNaN(value))
    || count <= 0
  ) {
    return null;
  }
  return {
    from: [startQ, startR],
    to: [endQ, endR],
    count,
  };
}

function buildArrowheadPoints(tipX, tipY, dirX, dirY, length, width) {
  const norm = Math.hypot(dirX, dirY) || 1;
  const ux = dirX / norm;
  const uy = dirY / norm;
  const px = -uy;
  const py = ux;
  const baseX = tipX - (ux * length);
  const baseY = tipY - (uy * length);
  const leftX = baseX + (px * width * 0.5);
  const leftY = baseY + (py * width * 0.5);
  const rightX = baseX - (px * width * 0.5);
  const rightY = baseY - (py * width * 0.5);
  return `${tipX},${tipY} ${leftX},${leftY} ${rightX},${rightY}`;
}

const hasPlaybookOverlay = computed(() => {
  const overlay = props.playbookOverlay;
  if (!overlay || typeof overlay !== 'object') return false;
  if (overlay.base_state) return true;
  const hasBallSegments = Array.isArray(overlay.ball_path_segments) && overlay.ball_path_segments.length > 0;
  const byPlayer = overlay.player_path_segments && typeof overlay.player_path_segments === 'object'
    ? Object.values(overlay.player_path_segments)
    : [];
  const hasPlayerSegments = byPlayer.some((segments) => Array.isArray(segments) && segments.length > 0);
  return hasBallSegments || hasPlayerSegments;
});

const showPlayers = computed(() => !props.hidePlayers && !hasShotCounts.value && !hasPlaybookOverlay.value);
const showValueAnnotations = computed(() => !hasShotCounts.value && !hasPlaybookOverlay.value && !hasReboundTargetOverlay.value);

const playbookPlayerColorMap = computed(() => {
  const gs = currentGameState.value;
  const offenseIds = Array.isArray(gs?.offense_ids) ? gs.offense_ids : [];
  const colorMap = {};
  offenseIds.forEach((rawId, idx) => {
    const pid = Number(rawId);
    if (!Number.isFinite(pid)) return;
    colorMap[pid] = PLAYBOOK_TRAJECTORY_COLORS[idx % PLAYBOOK_TRAJECTORY_COLORS.length];
  });
  return colorMap;
});

const playbookSelectedPlayerId = computed(() => {
  const raw = String(props.playbookOverlay?.display?.playerFilter || 'all');
  if (raw === 'all') return null;
  const pid = Number(raw);
  return Number.isFinite(pid) ? pid : null;
});

const playbookShowPlayerPaths = computed(() =>
  hasPlaybookOverlay.value && props.playbookOverlay?.display?.showPlayerPaths !== false
);

const playbookShowBallPaths = computed(() =>
  hasPlaybookOverlay.value && props.playbookOverlay?.display?.showBallPaths !== false
);

const playbookShowPassPaths = computed(() =>
  hasPlaybookOverlay.value && props.playbookOverlay?.display?.showPassPaths === true
);

const playbookShowShotHeatmap = computed(() =>
  hasPlaybookOverlay.value && props.playbookOverlay?.display?.showShotHeatmap === true
);

const playbookMaxPlayerSegmentCount = computed(() => {
  if (!hasPlaybookOverlay.value) return 1;
  let maxCount = 1;
  const byPlayer = props.playbookOverlay?.player_path_segments || {};
  for (const segments of Object.values(byPlayer)) {
    if (!Array.isArray(segments)) continue;
    for (const segment of segments) {
      const normalized = normalizeTrajectorySegment(segment);
      if (normalized && normalized.count > maxCount) {
        maxCount = normalized.count;
      }
    }
  }
  return maxCount;
});

const playbookMaxBallSegmentCount = computed(() => {
  if (!hasPlaybookOverlay.value) return 1;
  let maxCount = 1;
  const segments = Array.isArray(props.playbookOverlay?.ball_path_segments)
    ? props.playbookOverlay.ball_path_segments
    : [];
  for (const segment of segments) {
    const normalized = normalizeTrajectorySegment(segment);
    if (normalized && normalized.count > maxCount) {
      maxCount = normalized.count;
    }
  }
  return maxCount;
});

const playbookPlayerPathSegments = computed(() => {
  if (!playbookShowPlayerPaths.value) return [];
  const byPlayer = props.playbookOverlay?.player_path_segments || {};
  const segments = [];
  const colorMap = playbookPlayerColorMap.value;
  const selectedPid = playbookSelectedPlayerId.value;

  for (const [rawPid, rawSegments] of Object.entries(byPlayer)) {
    const pid = Number(rawPid);
    if (selectedPid !== null && pid !== selectedPid) continue;
    const color = colorMap[pid] || PLAYBOOK_TRAJECTORY_COLORS[Math.abs(pid) % PLAYBOOK_TRAJECTORY_COLORS.length];
    if (!Array.isArray(rawSegments)) continue;
    for (const rawSegment of rawSegments) {
      const normalized = normalizeTrajectorySegment(rawSegment);
      if (!normalized) continue;
      const start = axialToCartesian(normalized.from[0], normalized.from[1]);
      const end = axialToCartesian(normalized.to[0], normalized.to[1]);
      const ratio = Math.max(0, Math.min(1, normalized.count / playbookMaxPlayerSegmentCount.value));
      segments.push({
        key: `playbook-player-${pid}-${normalized.from.join(',')}-${normalized.to.join(',')}`,
        playerId: pid,
        color,
        count: normalized.count,
        x1: start.x,
        y1: start.y,
        x2: end.x,
        y2: end.y,
        strokeWidth: 1.5 + (6 * Math.sqrt(ratio)),
        opacity: 0.14 + (0.72 * Math.sqrt(ratio)),
      });
    }
  }

  segments.sort((a, b) => a.count - b.count);
  return segments;
});

const playbookBallPathSegments = computed(() => {
  if (!playbookShowBallPaths.value) return [];
  const rawSegments = Array.isArray(props.playbookOverlay?.ball_path_segments)
    ? props.playbookOverlay.ball_path_segments
    : [];
  const segments = [];
  for (const rawSegment of rawSegments) {
    const normalized = normalizeTrajectorySegment(rawSegment);
    if (!normalized) continue;
    const start = axialToCartesian(normalized.from[0], normalized.from[1]);
    const end = axialToCartesian(normalized.to[0], normalized.to[1]);
    const ratio = Math.max(0, Math.min(1, normalized.count / playbookMaxBallSegmentCount.value));
    segments.push({
      key: `playbook-ball-${normalized.from.join(',')}-${normalized.to.join(',')}`,
      count: normalized.count,
      x1: start.x,
      y1: start.y,
      x2: end.x,
      y2: end.y,
      strokeWidth: 2 + (7 * Math.sqrt(ratio)),
      opacity: 0.16 + (0.7 * Math.sqrt(ratio)),
    });
  }
  segments.sort((a, b) => a.count - b.count);
  return segments;
});

const playbookMaxPassSegmentCount = computed(() => {
  if (!hasPlaybookOverlay.value) return 1;
  let maxCount = 1;
  const segments = Array.isArray(props.playbookOverlay?.pass_path_segments)
    ? props.playbookOverlay.pass_path_segments
    : [];
  for (const segment of segments) {
    const normalized = normalizeTrajectorySegment(segment);
    if (normalized && normalized.count > maxCount) {
      maxCount = normalized.count;
    }
  }
  return maxCount;
});

const playbookPassPathSegments = computed(() => {
  if (!playbookShowPassPaths.value) return [];
  const rawSegments = Array.isArray(props.playbookOverlay?.pass_path_segments)
    ? props.playbookOverlay.pass_path_segments
    : [];
  const segments = [];
  for (const rawSegment of rawSegments) {
    const normalized = normalizeTrajectorySegment(rawSegment);
    if (!normalized) continue;
    const passerId = Number(rawSegment?.passer_id);
    const receiverId = Number(rawSegment?.receiver_id);
    if (
      playbookSelectedPlayerId.value !== null
      && Number.isFinite(passerId)
      && passerId !== playbookSelectedPlayerId.value
    ) {
      continue;
    }
    const start = axialToCartesian(normalized.from[0], normalized.from[1]);
    const end = axialToCartesian(normalized.to[0], normalized.to[1]);
    const dx = end.x - start.x;
    const dy = end.y - start.y;
    const norm = Math.hypot(dx, dy);
    if (norm <= 1e-6) continue;
    const hexDist = Math.max(1, hexDistance(normalized.from, normalized.to));
    const distanceScale = Math.pow(hexDist, 0.8);
    const ratio = Math.max(0, Math.min(1, normalized.count / playbookMaxPassSegmentCount.value));
    const startOffset = HEX_RADIUS * 0.45;
    const endOffset = HEX_RADIUS * 0.7;
    const headLength = HEX_RADIUS * (0.12 + (0.10 * distanceScale));
    const headWidth = HEX_RADIUS * (0.10 + (0.08 * distanceScale));
    const barHalfWidth = HEX_RADIUS * 0.21;
    const barStrokeWidth = 1.6 + (1.0 * distanceScale);
    const ux = dx / norm;
    const uy = dy / norm;
    const nx = -uy;
    const ny = ux;
    const startTipX = start.x + ((dx / norm) * startOffset);
    const startTipY = start.y + ((dy / norm) * startOffset);
    const endBarX = end.x - (ux * endOffset);
    const endBarY = end.y - (uy * endOffset);
    segments.push({
      key: `playbook-pass-${normalized.from.join(',')}-${normalized.to.join(',')}`,
      passerColor: playbookPlayerColorMap.value[passerId] || '#fbbf24',
      receiverColor: playbookPlayerColorMap.value[receiverId] || '#fbbf24',
      count: normalized.count,
      opacity: 0.18 + (0.5 * Math.sqrt(ratio)),
      startPoints: buildArrowheadPoints(startTipX, startTipY, dx, dy, headLength, headWidth),
      receiveBarX1: endBarX + (nx * barHalfWidth),
      receiveBarY1: endBarY + (ny * barHalfWidth),
      receiveBarX2: endBarX - (nx * barHalfWidth),
      receiveBarY2: endBarY - (ny * barHalfWidth),
      receiveBarStrokeWidth: barStrokeWidth,
    });
  }
  segments.sort((a, b) => a.count - b.count);
  return segments;
});

const playbookStartMarkers = computed(() => {
  if (!playbookShowPlayerPaths.value) return [];
  const gs = currentGameState.value;
  if (!gs || !Array.isArray(gs.positions)) return [];
  const offenseIds = Array.isArray(gs.offense_ids) ? gs.offense_ids : [];
  const ballHolder = Number(gs.ball_holder);
  const selectedPid = playbookSelectedPlayerId.value;
  return offenseIds
    .map((rawPid) => {
      const pid = Number(rawPid);
      if (selectedPid !== null && pid !== selectedPid) return null;
      const pos = gs.positions?.[pid];
      if (!Number.isFinite(pid) || !Array.isArray(pos) || pos.length < 2) return null;
      const point = axialToCartesian(Number(pos[0]), Number(pos[1]));
      return {
        key: `playbook-start-${pid}`,
        id: pid,
        x: point.x,
        y: point.y,
        color: playbookPlayerColorMap.value[pid] || PLAYBOOK_TRAJECTORY_COLORS[Math.abs(pid) % PLAYBOOK_TRAJECTORY_COLORS.length],
        hasBall: pid === ballHolder,
        label: getPlayerJerseyNumber(pid),
      };
    })
    .filter(Boolean);
});

const playbookShotHeatmapCounts = computed(() => {
  if (!playbookShowShotHeatmap.value) return {};
  const selectedPid = playbookSelectedPlayerId.value;
  const src = selectedPid === null
    ? (props.playbookOverlay?.shot_heatmap || {})
    : (props.playbookOverlay?.player_shot_heatmaps?.[String(selectedPid)] || {});
  const out = {};
  for (const [rawKey, val] of Object.entries(src)) {
    if (!Array.isArray(val) || val.length < 1) continue;
    const attempts = Number(val[0]) || 0;
    if (attempts <= 0) continue;
    const key = String(rawKey || '').trim();
    const [qStr, rStr] = key.split(',');
    const q = Number(qStr);
    const r = Number(rStr);
    if (Number.isNaN(q) || Number.isNaN(r)) continue;
    out[`${q},${r}`] = { attempts };
  }
  return out;
});

const playbookShotOverlayPoints = computed(() => {
  if (!playbookShowShotHeatmap.value) return [];
  const entries = Object.entries(playbookShotHeatmapCounts.value || {});
  entries.sort((a, b) => a[0].localeCompare(b[0]));
  return entries.map(([key, value]) => {
    const q = Number(key.split(',')[0]);
    const r = Number(key.split(',')[1]);
    const { x, y } = axialToCartesian(q, r);
    return {
      key,
      x,
      y,
      attempts: Number(value.attempts || 0),
    };
  });
});

const playbookMaxShotAttempts = computed(() => {
  let max = 0;
  for (const pt of playbookShotOverlayPoints.value) {
    if (pt.attempts > max) max = pt.attempts;
  }
  return max || 1;
});

const shotLegendConfig = computed(() => {
  if (!hasShotCounts.value || courtLayout.value.length === 0) return null;
  const parts = viewBox.value.split(' ').map((v) => Number(v));
  if (parts.length !== 4 || parts.some((n) => Number.isNaN(n))) return null;
  const [minX, minY, width, height] = parts;
  const legendWidth = HEX_RADIUS * 10;
  const legendHeight = HEX_RADIUS * 1.5;
  const margin = HEX_RADIUS * 0.1;
  const x = minX + (width - legendWidth) / 2;
  const y = minY + height - legendHeight - margin;
  return { x, y, width: legendWidth, height: legendHeight };
});

watch(
  () => props.shotAccumulator,
  (val) => {
    try {
      const keys = val ? Object.keys(val) : [];
      console.log('[GameBoard] shotAccumulator updated, keys=', keys.length);
    } catch (_) { /* ignore */ }
  },
  { deep: true }
);

watch(
  () => shotCountList.value,
  (list) => {
    try {
      console.log('[GameBoard] shotCountList size=', list.length, 'sample=', list.slice(0, 3));
    } catch (_) { /* ignore */ }
  },
  { deep: true }
);

const basketPosition = computed(() => {
    if (!currentGameState.value) return { x: 0, y: 0 };
    const [q, r] = currentGameState.value.basket_position;
    // The basket axial coordinates already match the environment; no offset needed.
    return axialToCartesian(q, r);
});
const reboundPreviewShotTrajectory = computed(() => {
  if (!props.showReboundPreviewShotTrajectory || !hasReboundTargetOverlay.value) return null;
  const source = props.reboundTargetOverlay?.shot?.source;
  if (source !== 'current_ball_holder' && source !== 'terminal_missed_shot') return null;
  const shooterId = Number(props.reboundTargetOverlay?.shot?.player_id);
  const position = currentGameState.value?.positions?.[shooterId];
  if (!Number.isFinite(shooterId) || !Array.isArray(position) || position.length < 2) return null;
  const start = axialToCartesian(Number(position[0]), Number(position[1]));
  const end = basketPosition.value;
  return { start, end, ...buildShotArcGeometry(start, end) };
});


const sampledReboundTargetPoint = computed(() => {
  if (!showReboundTargetOverlay.value) return null;
  const target = props.reboundTargetOverlay?.sampled_target;
  const q = Number(target?.q);
  const r = Number(target?.r);
  if (!Number.isFinite(q) || !Number.isFinite(r)) return null;
  return axialToCartesian(q, r);
});

const reboundWinnerPoint = computed(() => {
  if (!showReboundTargetOverlay.value) return null;
  const winner = props.reboundTargetOverlay?.sampled_winner;
  const playerId = Number(winner?.player_id ?? winner?.playerId);
  const pos = currentGameState.value?.positions?.[playerId];
  if (!Number.isFinite(playerId) || !Array.isArray(pos) || pos.length < 2) return null;
  const point = axialToCartesian(Number(pos[0]), Number(pos[1]));
  return {
    ...point,
    playerId,
    team: winner?.team || null,
  };
});

const reboundResultOverlay = computed(() => {
  const winner = reboundWinnerPoint.value;
  if (!winner) return null;
  const start = basketPosition.value;
  const end = { x: winner.x, y: winner.y };
  const target = sampledReboundTargetPoint.value || {
    x: (start.x + end.x) / 2,
    y: (start.y + end.y) / 2,
  };
  const dx = end.x - start.x;
  const dy = end.y - start.y;
  const dist = Math.sqrt(dx * dx + dy * dy) || 1;
  const nx = -dy / dist;
  const ny = dx / dist;
  const bend = Math.min(HEX_RADIUS * 1.8, Math.max(HEX_RADIUS * 0.55, dist * 0.18));
  const control = {
    x: target.x + nx * bend,
    y: target.y + ny * bend - HEX_RADIUS * 0.35,
  };
  const path = `M ${start.x.toFixed(2)} ${start.y.toFixed(2)} Q ${control.x.toFixed(2)} ${control.y.toFixed(2)} ${end.x.toFixed(2)} ${end.y.toFixed(2)}`;
  return {
    start,
    control,
    end,
    path,
    playerId: winner.playerId,
    team: winner.team,
    color: "#fbbf24",
    distance: reboundDistanceForState(currentGameState.value),
  };
});

const reboundProjectileProgress = computed(() => {
  if (!reboundResultOverlay.value) return 0;
  if (!shouldDelayLiveReboundOverlay.value) return 1;
  return reboundOverlayRevealProgress.value;
});

const reboundProjectile = computed(() => {
  const overlay = reboundResultOverlay.value;
  if (!overlay) return null;

  const start = overlay.start;
  const control = overlay.control;
  const end = overlay.end;
  const t = reboundProjectileProgress.value;
  const eased = 1 - ((1 - t) * (1 - t));

  const tip = quadraticBezierPoint(start, control, end, eased);
  const tangent = quadraticBezierTangent(start, control, end, eased);
  const tangentNorm = Math.hypot(tangent.x, tangent.y) || 1;
  const ux = tangent.x / tangentNorm;
  const uy = tangent.y / tangentNorm;
  const px = -uy;
  const py = ux;

  const totalDist = Math.hypot(end.x - start.x, end.y - start.y);
  const headLength = Math.min(HEX_RADIUS * 0.95, totalDist * 0.18) * PROJECTILE_ARROW_LENGTH_SCALE;
  const headHalfWidth = headLength * 0.56;
  const headBaseX = tip.x - ux * headLength;
  const headBaseY = tip.y - uy * headLength;
  const leftX = headBaseX + px * headHalfWidth;
  const leftY = headBaseY + py * headHalfWidth;
  const rightX = headBaseX - px * headHalfWidth;
  const rightY = headBaseY - py * headHalfWidth;

  const shaftLength = Math.min(HEX_RADIUS * 1.5, totalDist * 0.28) * PROJECTILE_ARROW_LENGTH_SCALE;
  const shaftX1 = headBaseX;
  const shaftY1 = headBaseY;
  const shaftX2 = headBaseX - ux * shaftLength;
  const shaftY2 = headBaseY - uy * shaftLength;

  const impactPhase = Math.max(0, Math.min(1, (eased - 0.82) / 0.18));
  const impactOpacity = impactPhase > 0 ? (1 - impactPhase) * (0.35 + t * 0.65) : 0;
  const impactRadius = HEX_RADIUS * (0.35 + impactPhase * 1.0);

  return {
    laneOpacity: 0.22 + (0.35 + t * 0.65) * 0.28,
    projectileOpacity: 0.35 + t * 0.65,
    shaftX1,
    shaftY1,
    shaftX2,
    shaftY2,
    headPoints: `${tip.x},${tip.y} ${leftX},${leftY} ${rightX},${rightY}`,
    impactX: end.x,
    impactY: end.y,
    impactOpacity,
    impactRadius,
  };
});

const reboundBallOutline = computed(() => {
  const overlay = reboundResultOverlay.value;
  if (!overlay) return null;

  const t = reboundProjectileProgress.value;
  const eased = 1 - ((1 - t) * (1 - t));
  const point = quadraticBezierPoint(overlay.start, overlay.control, overlay.end, eased);
  const edgeFade = Math.max(0, Math.min(1, t / 0.12, (1 - t) / 0.12));
  const opacity = edgeFade * (0.6 + 0.4 * (0.35 + t * 0.65));

  return {
    x: point.x,
    y: point.y,
    radius: BASKETBALL_RADIUS,
    opacity,
    rotationDeg: basketballRotationDegrees(
      t,
      overlay.distance,
      'rebound',
      overlay.end.x >= overlay.start.x ? 1 : -1,
    ),
  };
});

const localReboundContestEligiblePlayerIds = computed(() => {
  if (!showReboundTargetOverlay.value || !hasReboundTargetOverlay.value) return new Set();
  const rows = Array.isArray(props.reboundTargetOverlay?.winner_probs)
    ? props.reboundTargetOverlay.winner_probs
    : [];
  const localRows = rows.filter((row) =>
    String(row?.contest_mode || '').toLowerCase() === 'local_contest'
  );
  if (localRows.length === 0) return new Set();
  const fellBackToGlobal = localRows.some((row) =>
    row?.contest_fallback_global === true || row?.contest_fallback_global === 'true'
  );
  if (fellBackToGlobal) return new Set();

  const ids = new Set();
  for (const row of localRows) {
    const eligible = row?.eligible === true || row?.eligible === 1 || row?.eligible === 'true';
    if (!eligible) continue;
    const playerId = Number(row?.player_id ?? row?.playerId);
    if (Number.isFinite(playerId)) ids.add(playerId);
  }
  return ids;
});

function isLocalReboundContestEligiblePlayer(playerId) {
  const numericId = Number(playerId);
  return Number.isFinite(numericId) && localReboundContestEligiblePlayerIds.value.has(numericId);
}

// Action indicator configuration
// Position angles for hex faces (pointy-top hex)
// These are the angles from center to each hex face
const POSITION_ANGLES = {
  'MOVE_E':  0,      // Right
  'MOVE_NE': -60,    // Upper-right
  'MOVE_NW': -120,   // Upper-left
  'MOVE_W':  180,    // Left
  'MOVE_SW': 120,    // Lower-left
  'MOVE_SE': 60,     // Lower-right
  'PASS_E':  0,
  'PASS_NE': -60,
  'PASS_NW': -120,
  'PASS_W':  180,
  'PASS_SW': 120,
  'PASS_SE': 60,
};

// Icon rotation angles (matching HexagonControlPad)
const ICON_ROTATIONS = {
  'MOVE_E':  0 + 90,
  'MOVE_NE': -60 + 90,
  'MOVE_NW': -120 + 90,
  'MOVE_W':  180 + 90,
  'MOVE_SW': 120 + 90,
  'MOVE_SE': 60 + 90,
  'PASS_E':  0 + 90,
  'PASS_NE': -60 + 90,
  'PASS_NW': -120 + 90,
  'PASS_W':  180 + 90,
  'PASS_SW': 120 + 90,
  'PASS_SE': 60 + 90,
};

// Get action indicator data for a player
function getActionIndicator(playerId, playerX, playerY, hasBall) {
  const rawAction = props.selectedActions[playerId];
  const action = typeof rawAction === 'string' ? rawAction : null;
  if (!action || action === 'NOOP') return null;

  if (action === 'SHOOT' && actionResultsHaveShotForPlayer(currentActionResults.value, playerId)) {
    return null;
  }
  
  const indicatorRadius = HEX_RADIUS * 0.55; // Distance from player center to indicator

  const gs = currentGameState.value;
  const resolvedTargetId = resolvePassTargetFromAction(gs, playerId, action);
  if (resolvedTargetId !== null && (hasBall || props.disableTransitions)) {
    const targetId = Number(resolvedTargetId);
    const targetPos = currentGameState.value?.positions?.[targetId];
    if (targetPos) {
      const target = axialToCartesian(targetPos[0], targetPos[1]);
      const dx = target.x - playerX;
      const dy = target.y - playerY;
      const rad = Math.atan2(dy, dx);
      const angleDeg = Math.atan2(dy, dx) * 180 / Math.PI;
      return {
        type: 'pass',
        x: playerX + indicatorRadius * Math.cos(rad),
        y: playerY + indicatorRadius * Math.sin(rad),
        rotation: angleDeg + 90,
      };
    }
  }
  
  if (action.startsWith('MOVE_')) {
    const posAngle = POSITION_ANGLES[action];
    const rad = posAngle * Math.PI / 180;
    return {
      type: 'move',
      x: playerX + indicatorRadius * Math.cos(rad),
      y: playerY + indicatorRadius * Math.sin(rad),
      rotation: ICON_ROTATIONS[action],
    };
  }
  
  if (action.startsWith('PASS_') && (hasBall || props.disableTransitions)) {
    const posAngle = POSITION_ANGLES[action];
    const rad = posAngle * Math.PI / 180;
    return {
      type: 'pass',
      x: playerX + indicatorRadius * Math.cos(rad),
      y: playerY + indicatorRadius * Math.sin(rad),
      rotation: ICON_ROTATIONS[action],
    };
  }
  
  return null;
}

// Board transform - no flip needed, render as-is
const boardTransform = computed(() => {
  return '';
});

const threePointQualifiedSet = computed(() => {
  const gs = currentGameState.value;
  if (!gs || !gs.three_point_hexes) return new Set();
  return new Set(gs.three_point_hexes.map(([q, r]) => `${q},${r}`));
});

const buildArcPoints = (hoop, radius, startAngle, endAngle, steps = 160) => {
  const pts = [];
  const dir = endAngle >= startAngle ? 1 : -1;
  const total = Math.abs(endAngle - startAngle);
  for (let i = 0; i <= steps; i += 1) {
    const t = startAngle + dir * (i / steps) * total;
    const x = hoop.x + radius * Math.cos(t);
    const y = hoop.y + radius * Math.sin(t);
    pts.push({ x, y });
  }
  return pts;
};

const threePointArcPath = computed(() => {
  const gs = currentGameState.value;
  const hoop = basketPosition.value;
  if (!gs || !hoop) return '';
  const radiusPx = (gs.three_point_distance ?? 5) * HEX_RADIUS * SQRT3;
  if (radiusPx <= 0) return '';

  const segs = [];
  const shortDist = gs.three_point_short_distance;

  if (shortDist === null || shortDist === undefined) {
    const pts = buildArcPoints(hoop, radiusPx, Math.PI / 2, -Math.PI / 2, 240);
    pts.forEach((pt, idx) => {
      segs.push(`${idx === 0 ? 'M' : 'L'} ${pt.x} ${pt.y}`);
    });
    return segs.join(' ');
  }

  const shortPxRaw = shortDist * HEX_RADIUS * SQRT3;
  const shortPx = Math.min(shortPxRaw, radiusPx * 0.999);
  const connectX = Math.sqrt(Math.max(radiusPx * radiusPx - shortPx * shortPx, 0));
  const theta = Math.asin(shortPx / radiusPx);

  segs.push(`M ${hoop.x} ${hoop.y - shortPx}`);
  segs.push(`L ${hoop.x + connectX} ${hoop.y - shortPx}`);

  const arcPts = buildArcPoints(hoop, radiusPx, -theta, theta, 200);
  arcPts.forEach((pt) => segs.push(`L ${pt.x} ${pt.y}`));

  segs.push(`L ${hoop.x} ${hoop.y + shortPx}`);

  return segs.join(' ');
});

const clearanceArcPath = computed(() => {
  const gs = currentGameState.value;
  const hoop = basketPosition.value;
  if (!gs || !hoop) return '';
  const radiusPx = (gs.three_point_distance ?? 5) * HEX_RADIUS * SQRT3;
  if (radiusPx <= 0) return '';

  const shortDist = gs.three_point_short_distance;
  const theta = shortDist === null || shortDist === undefined
    ? Math.PI / 2
    : Math.asin(Math.min((shortDist * HEX_RADIUS * SQRT3) / radiusPx, 0.999));
  const points = buildArcPoints(hoop, radiusPx, -theta, theta, 200);
  return points
    .map((point, index) => `${index === 0 ? 'M' : 'L'} ${point.x} ${point.y}`)
    .join(' ');
});

const offensiveLaneHexes = computed(() => {
  const gs = currentGameState.value;
  if (!gs || !gs.offensive_three_seconds_enabled || !gs.offensive_lane_hexes) return [];
  
  return gs.offensive_lane_hexes.map(([q, r]) => {
    const { x, y } = axialToCartesian(q, r);
    return { x, y, key: `lane-${q},${r}` };
  });
});

function toFiniteInt(value, fallback = 0) {
  const parsed = Number(value);
  if (!Number.isFinite(parsed)) return fallback;
  return Math.trunc(parsed);
}

function laneStepMapValue(map, playerId) {
  if (!map || typeof map !== 'object') return 0;
  const direct = map[playerId];
  if (direct !== undefined) return toFiniteInt(direct, 0);
  const byString = map[String(playerId)];
  return toFiniteInt(byString, 0);
}

function sideLaneStepsMax(map, sideIds) {
  if (!Array.isArray(sideIds) || sideIds.length === 0) return 0;
  let maxValue = 0;
  for (const rawId of sideIds) {
    const pid = toFiniteInt(rawId, Number.NaN);
    if (!Number.isFinite(pid)) continue;
    const value = laneStepMapValue(map, pid);
    if (value > maxValue) {
      maxValue = value;
    }
  }
  return Math.max(0, maxValue);
}

const laneStepIndicatorStacks = computed(() => {
  const gs = currentGameState.value;
  if (!gs || !basketPosition.value) return [];

  const offenseIds = Array.isArray(gs.offense_ids) ? gs.offense_ids : [];
  const defenseIds = Array.isArray(gs.defense_ids) ? gs.defense_ids : [];
  if (offenseIds.length === 0 && defenseIds.length === 0) return [];

  const maxSteps = Math.max(1, toFiniteInt(gs.three_second_max_steps, 3));
  const offenseSteps = sideLaneStepsMax(gs.offensive_lane_steps, offenseIds);
  const defenseSteps = sideLaneStepsMax(gs.defensive_lane_steps, defenseIds);

  const resolveSideColor = (sideIds, fallbackColor) => {
    if (!Array.isArray(sideIds)) return fallbackColor;
    for (const rawId of sideIds) {
      const pid = toFiniteInt(rawId, Number.NaN);
      if (!Number.isFinite(pid)) continue;
      const owner = getPlayerOwner(gs, pid);
      if (owner === 'user') return '#007bff';
      if (owner === 'ai') return '#dc3545';
    }
    return fallbackColor;
  };

  const offenseColor = resolveSideColor(offenseIds, '#007bff');
  const defenseColor = resolveSideColor(defenseIds, '#dc3545');

  const radius = HEX_RADIUS * 0.14;
  const spacing = HEX_RADIUS * 0.48;
  const topY = basketPosition.value.y - ((maxSteps - 1) * spacing) / 2;
  const columnGap = HEX_RADIUS * 0.62;
  const desiredDefenseX = basketPosition.value.x - HEX_RADIUS * 1.55;
  const desiredOffenseX = desiredDefenseX + columnGap;
  const minCenterX = courtBounds.value.minX + (HEX_RADIUS * 0.28);
  const shiftRight = Math.max(0, minCenterX - desiredDefenseX);
  const defenseX = desiredDefenseX + shiftRight;
  const offenseX = desiredOffenseX + shiftRight;

  const buildStack = (key, label, shortLabel, steps, color, x) => {
    const clamped = Math.max(0, Math.min(maxSteps, steps));
    const lights = [];
    for (let i = 0; i < maxSteps; i += 1) {
      lights.push({
        key: `${key}-light-${i}`,
        x,
        y: topY + (i * spacing),
        radius,
        lit: i < clamped,
        color,
        violation: steps > maxSteps,
      });
    }
    return {
      key,
      label,
      shortLabel,
      color,
      steps: Math.max(0, steps),
      maxSteps,
      labelX: x,
      labelY: topY - (radius * 2.4),
      lights,
    };
  };

  return [
    buildStack('offense', 'Offense', 'O', offenseSteps, offenseColor, offenseX),
    buildStack('defense', 'Defense', 'D', defenseSteps, defenseColor, defenseX),
  ];
});

const shotClockValue = computed(() => currentGameState.value?.shot_clock ?? 0);
const multiPossessionScoreboard = computed(() => {
  const state = currentGameState.value;
  if (!state?.enable_multi_possession) return null;
  const toScore = (value) => {
    const number = Number(value);
    return Number.isFinite(number) ? Math.round(number) : 0;
  };
  const stacksByRole = Object.fromEntries(
    laneStepIndicatorStacks.value.map((stack) => [stack.key, stack]),
  );
  const offenseStack = stacksByRole.offense;
  const defenseStack = stacksByRole.defense;
  const compactLaneLights = (stack) => {
    const steps = Math.max(0, Number(stack?.steps ?? 0));
    const maxSteps = Math.max(1, Number(stack?.maxSteps ?? 3));
    return {
      title: `${stack?.label || 'Team'} lane steps: ${steps}/${maxSteps}`,
      lights: Array.from({ length: 3 }, (_, index) => ({
        key: `${stack?.key || 'team'}-score-light-${index}`,
        lit: index < Math.min(steps, 3),
        violation: steps > maxSteps && index === 2,
      })),
    };
  };
  const userOnOffense = state.offense_label === 'user';
  const clock = clockPresentation(state);
  return {
    ...clock,
    completedPossessions: Number(state.completed_possessions ?? 0),
    userCompletedPossessions: Number(state.user_completed_possessions ?? 0),
    aiCompletedPossessions: Number(state.ai_completed_possessions ?? 0),
    possessionLimit: Number(state.multi_possession_limit ?? 0),
    inOvertime: state.in_overtime === true || Number(state.overtime_round ?? 0) > 0,
    overtimeRound: Math.max(0, Number(state.overtime_round ?? 0)),
    overtimeRoundCap: Math.max(
      1,
      Number(
        state.multi_possession_overtime_round_cap
          ?? state.multi_possession_limit
          ?? 1,
      ),
    ),
    overtimePossessionsCompleted: Math.max(
      0,
      Math.min(2, Number(state.overtime_possessions_completed ?? 0)),
    ),
    userScore: toScore(state.user_score),
    aiScore: toScore(state.ai_score),
    userHasPossession: userOnOffense,
    aiHasPossession: !userOnOffense,
    userLane: compactLaneLights(userOnOffense ? offenseStack : defenseStack),
    aiLane: compactLaneLights(userOnOffense ? defenseStack : offenseStack),
    inboundActive: state.game_phase === 'awaiting_inbound',
    inboundStepsRemaining: Math.max(0, Number(state.inbound_steps_remaining ?? 0)),
    inboundDeadlineSteps: Math.max(1, Number(state.inbound_deadline_steps ?? 5)),
    checkActive: state.game_phase === 'awaiting_check',
    checkSetupActive: state.game_phase === 'check_setup',
    checkSetupStepsRemaining: Math.max(0, Number(state.check_setup_steps_remaining ?? 0)),
    checkSetupSteps: Math.max(0, Number(state.check_setup_steps ?? 0)),
    checkStepsRemaining: Math.max(0, Number(state.check_steps_remaining ?? 0)),
    checkDeadlineSteps: Math.max(1, Number(state.check_deadline_steps ?? 5)),
  };
});
// This is deliberately derived from the visible state rather than latched for
// a fixed duration: it remains on every live step until the ball is cleared.
const clearanceRequiredBannerVisible = computed(() => {
  const state = currentGameState.value;
  return Boolean(
    multiPossessionScoreboard.value
    && (state?.clearance_required || state?.team_clearance_required)
    && state?.game_phase === 'live',
  );
});
const checkSetupBannerVisible = computed(() => (
  currentGameState.value?.game_phase === 'check_setup'
));
const heldBallHorizontalOffset = computed(() => (
  clearanceRequiredBannerVisible.value ? HEX_RADIUS * 0.57 : -HEX_RADIUS * 0.57
));
const endGameResultText = computed(() => {
  const state = currentGameState.value;
  const playerScore = Number(state?.user_score ?? 0);
  const aiScore = Number(state?.ai_score ?? 0);
  if (playerScore > aiScore) return `${currentGameState.value?.league_rosters?.teams ? teamNames.value.player : 'Blue'} Wins`;
  if (aiScore > playerScore) return `${currentGameState.value?.league_rosters?.teams ? teamNames.value.ai : 'Red'} Wins`;
  return 'Tie Game';
});
const shotClockMax = computed(() => {
  const state = currentGameState.value;
  if (!state) return 24;
  const candidates = [24];
  const maxParam = Number(state.shot_clock_steps);
  const current = Number(state.shot_clock);
  if (!Number.isNaN(maxParam)) candidates.push(maxParam);
  if (!Number.isNaN(current)) candidates.push(current);
  return Math.max(...candidates);
});
const isShotClockEditable = computed(
  () => !!props.allowShotClockAdjustment && !!currentGameState.value && !currentGameState.value.done
);
const canIncrementShotClock = computed(
  () => isShotClockEditable.value && !props.isShotClockUpdating && shotClockValue.value < shotClockMax.value
);
const canDecrementShotClock = computed(
  () => isShotClockEditable.value && !props.isShotClockUpdating && shotClockValue.value > 0
);
const pendingShotClock = ref(null);
const displayedShotClockValue = computed(() => {
  if (props.isShotClockUpdating && pendingShotClock.value !== null) {
    return pendingShotClock.value;
  }
  return shotClockValue.value;
});

watch(shotClockValue, (newVal) => {
  if (!props.isShotClockUpdating) {
    pendingShotClock.value = null;
  }
});

watch(() => props.isShotClockUpdating, (updating) => {
  if (!updating) {
    pendingShotClock.value = null;
  }
});

// Fetch pass steal probabilities when game state changes
watch(currentGameState, async (newState) => {
  if (!newState || newState.ball_holder === null || newState.ball_holder === undefined) {
    passStealProbs.value = {};
    return;
  }
  
  // If the state has stored pass steal probabilities (from replay or recorded episode), use those
  if (newState.pass_steal_probabilities) {
    passStealProbs.value = newState.pass_steal_probabilities;
    console.log('[GameBoard] Using stored pass steal probabilities from state:', newState.pass_steal_probabilities);
    return;
  }

  if (props.disableBackendValueFetches) {
    passStealProbs.value = {};
    return;
  }
  
  // During manual stepping without stored probs, keep existing values (don't fetch)
  if (props.isManualStepping) {
    return;
  }
  
  // During live gameplay, fetch from API
  try {
    const probs = await getPassStealProbabilities();
    passStealProbs.value = probs || {};
  } catch (err) {
    console.error('[GameBoard] Failed to fetch pass steal probabilities:', err);
    passStealProbs.value = {};
  }
}, { immediate: true });

// Reset policy visibility when the game history is cleared (new game)
watch(
  () => props.gameHistory.length,
  (len) => {
    if (len === 0) {
      policyVisibility.value = new Set();
    }
  }
);

// Keep policy visibility aligned to existing player IDs
watch(
  () => currentGameState.value?.positions?.length,
  () => {
    const positions = currentGameState.value?.positions;
    if (!positions || positions.length === 0) {
      policyVisibility.value = new Set();
      return;
    }
    const validIds = new Set(positions.map((_, idx) => idx));
    const filtered = new Set([...policyVisibility.value].filter((id) => validIds.has(id)));
    if (filtered.size !== policyVisibility.value.size) {
      policyVisibility.value = filtered;
    }
  }
);

function adjustShotClock(delta) {
  if (!isShotClockEditable.value) return;
  const minClock = 0;
  const maxClock = shotClockMax.value;
  const baseValue = pendingShotClock.value !== null ? pendingShotClock.value : shotClockValue.value;
  const newValue = Math.max(minClock, Math.min(maxClock, baseValue + delta));
  if (newValue === baseValue) return;
  pendingShotClock.value = newValue;
  emit('adjust-shot-clock', delta);
}

const viewBox = computed(() => {
  return stableBoardViewBox({
    courtLayout: courtLayout.value,
    minimalChrome: props.minimalChrome,
    hexRadius: HEX_RADIUS,
    multiPossession: Boolean(currentGameState.value?.enable_multi_possession),
  });
});

const inboundMarker = computed(() => {
  const state = currentGameState.value;
  if (
    !state?.enable_multi_possession
    || state?.game_phase !== 'awaiting_inbound'
    || state?.inbound_player === null
    || state?.inbound_player === undefined
  ) {
    return null;
  }
  const pos = state.inbound_position;
  if (!Array.isArray(pos) || pos.length < 2) return null;
  return axialToCartesian(Number(pos[0]), Number(pos[1]));
});

const checkBallMarker = computed(() => {
  const state = currentGameState.value;
  if (
    !state?.enable_multi_possession
    || !['awaiting_check', 'check_setup'].includes(state?.game_phase)
  ) return null;
  const pos = state.check_position;
  if (!Array.isArray(pos) || pos.length < 2) return null;
  return axialToCartesian(Number(pos[0]), Number(pos[1]));
});

const checkClearanceMarkers = computed(() => {
  const state = currentGameState.value;
  const checkPosition = state?.check_position;
  const clearance = Math.max(0, Number(state?.check_clearance ?? 0));
  if (
    !checkBallMarker.value
    || clearance < 1
    || !Array.isArray(checkPosition)
    || checkPosition.length < 2
  ) return [];

  return courtLayout.value.filter((hex) => (
    hexDistance([hex.q, hex.r], checkPosition) <= clearance
  ));
});

const legalInboundEntryMarkers = computed(() => {
  const entries = currentGameState.value?.legal_inbound_entry_positions;
  if (!Array.isArray(entries)) return [];
  return entries
    .filter((pos) => Array.isArray(pos) && pos.length >= 2)
    .map((pos) => {
      const { x, y } = axialToCartesian(Number(pos[0]), Number(pos[1]));
      return { key: `${pos[0]},${pos[1]}`, x, y };
    });
});

function actionOriginPositions(state) {
  const results = state?.last_action_results;
  const hasEvent = Boolean(
    Object.keys(results?.shots || {}).length
    || Object.keys(results?.passes || {}).length
    || (Array.isArray(results?.rebounds) && results.rebounds.length)
    || (Array.isArray(results?.turnovers) && results.turnovers.length)
  );
  const positions = results?.pre_action_positions;
  return hasEvent && Array.isArray(positions) ? positions : state?.positions;
}

const courtCenter = computed(() => {
  if (courtLayout.value.length === 0) return { x: 0, y: 0 };
  const xs = courtLayout.value.map((h) => h.x);
  const ys = courtLayout.value.map((h) => h.y);
  return {
    x: (Math.min(...xs) + Math.max(...xs)) / 2,
    y: (Math.min(...ys) + Math.max(...ys)) / 2,
  };
});

const courtBounds = computed(() => {
  if (courtLayout.value.length === 0) return { minX: 0, maxX: 0, minY: 0, maxY: 0 };
  const xs = courtLayout.value.map((h) => h.x);
  const ys = courtLayout.value.map((h) => h.y);
  return {
    minX: Math.min(...xs),
    maxX: Math.max(...xs),
    minY: Math.min(...ys),
    maxY: Math.max(...ys),
  };
});

const courtBackdropRect = computed(() => {
  if (courtLayout.value.length === 0) return null;
  const { minX, maxX, minY, maxY } = courtBounds.value;
  const epsilon = 0.75;
  return {
    x: minX - HEX_HALF_WIDTH - epsilon,
    y: minY - HEX_RADIUS - epsilon,
    width: (maxX - minX) + (2 * HEX_HALF_WIDTH) + (2 * epsilon),
    height: (maxY - minY) + (2 * HEX_RADIUS) + (2 * epsilon),
  };
});

const basketMarkerPosition = computed(() => {
  const basket = basketPosition.value;
  return {
    x: basket.x - HEX_RADIUS * 1.4,
    y: basket.y,
  };
});

const halfcourtMarkerPosition = computed(() => {
  return {
    x: courtBounds.value.maxX + HEX_RADIUS * 1.4,
    y: courtCenter.value.y,
  };
});

const rightSidelineMarkerPosition = computed(() => {
  return {
    x: courtCenter.value.x,
    y: courtBounds.value.minY - HEX_RADIUS * 1.6,
  };
});

const leftSidelineMarkerPosition = computed(() => {
  return {
    x: courtCenter.value.x,
    y: courtBounds.value.maxY + HEX_RADIUS * 1.6,
  };
});

const stateValueBoxWidth = HEX_RADIUS * 4.6;
const stateValueBoxBaseHeight = HEX_RADIUS * 1.3;
const stateValueBoxHeight = computed(() =>
  redStateValue.value !== null ? stateValueBoxBaseHeight * 2 : stateValueBoxBaseHeight
);

const stateValueAnchor = computed(() => {
  const vbString = viewBox.value;
  if (!vbString) return { x: 0, y: 0 };
  const parts = vbString.split(' ').map((val) => Number(val));
  if (parts.length !== 4 || parts.some((n) => Number.isNaN(n))) {
    return { x: 0, y: 0 };
  }
  const [minX, minY, width, height] = parts;
  const padding = HEX_RADIUS * 0.75;
  return {
    x: minX + width - stateValueBoxWidth - padding,
    // push it even lower to avoid overlapping the court area
    y: minY + height - stateValueBoxHeight.value - padding - HEX_RADIUS * 0.3,
  };
});

// This is a direct mapping from our ActionType enum for moves
const moveActionIndices = {
    MOVE_E: 1, MOVE_NE: 2, MOVE_NW: 3, MOVE_W: 4, MOVE_SW: 5, MOVE_SE: 6
};
const hexDirections = [
    {q: +1, r:  0}, {q: +1, r: -1}, {q:  0, r: -1}, 
    {q: -1, r:  0}, {q: -1, r: +1}, {q:  0, r: +1}
];

const policyProbsForDisplay = computed(() => {
  const gs = currentGameState.value;
  if (props.isManualStepping && gs?.raw_policy_probabilities) {
    return gs.raw_policy_probabilities;
  }
  return props.policyProbabilities;
});

function getPolicyProbsForPlayer(playerId) {
  const probs = policyProbsForDisplay.value;
  return probs?.[playerId] ?? probs?.[String(playerId)] ?? null;
}

function playerLabelTransform(player) {
  const isDragged = draggedPlayerId.value === player.id;
  const x = isDragged ? draggedPlayerPos.value.x : player.x;
  const y = isDragged ? draggedPlayerPos.value.y : player.y;
  return `translate(${x}, ${y})`;
}

function probToAlpha(prob) {
  const val = Number(prob);
  if (Number.isNaN(val)) return 0;
  // Keep very small probabilities faint but still visible
  return Math.max(0.2, Math.min(1, val));
}

function probToStealAlpha(prob) {
  const val = Number(prob);
  if (Number.isNaN(val)) return 0;
  // Accept values as fractions (0-1) or percents (0-100)
  const normalized = Math.max(0, Math.min(1, val > 1 ? val / 100 : val));
  // Slight gamma curve to widen contrast while keeping a visible floor
  const scaled = Math.pow(normalized, 0.7);
  return Math.max(0.1, Math.min(1, scaled));
}

const policySuggestions = computed(() => {
  const gs = currentGameState.value;
  if (!gs) return [];

  const visibleIds = Array.from(policyVisibility.value);
  if (visibleIds.length === 0) return [];

  const probsByPlayer = policyProbsForDisplay.value;
  if (!probsByPlayer) return [];

  const suggestions = [];

  for (const pid of visibleIds) {
    const probs = getPolicyProbsForPlayer(pid);
    const currentPlayerPos = gs.positions?.[pid];
    const mask = gs.action_mask?.[pid];
    if (!probs || !currentPlayerPos) continue;

    for (let i = 0; i < hexDirections.length; i++) {
      const dir = hexDirections[i];
      const moveActionIndex = i + 1; // MOVE_E .. MOVE_SE
      const passActionIndex = 8 + i; // PASS_E .. PASS_SE

      const targetPos = { q: currentPlayerPos[0] + dir.q, r: currentPlayerPos[1] + dir.r };
      const cartesianPos = axialToCartesian(targetPos.q, targetPos.r);
      const moveAllowed = Array.isArray(mask) ? mask[moveActionIndex] > 0 : true;
      const passAllowed = Array.isArray(mask) ? mask[passActionIndex] > 0 : true;
      const moveProb = moveAllowed ? (probs[moveActionIndex] ?? 0) : null;
      const passProb = passAllowed ? (probs[passActionIndex] ?? 0) : null;
      const moveOpacity = moveProb !== null ? probToAlpha(moveProb) : 0;
      const passOpacity = passProb !== null ? probToAlpha(passProb) : 0;

      suggestions.push({
        x: cartesianPos.x,
        y: cartesianPos.y,
        moveProb,
        passProb,
        moveOpacity,
        passOpacity,
        key: `sugg-${pid}-${i}`
      });
    }
  }

  return suggestions;
});

const ballHandlerShotProb = computed(() => {
    if (!currentGameState.value || currentGameState.value.ball_holder === null || !policyProbsForDisplay.value) {
        return null;
    }
    const ballHolderId = currentGameState.value.ball_holder;
    const probs = getPolicyProbsForPlayer(ballHolderId);
    if (!probs) {
        return null;
    }
    // From ActionType enum in the backend, SHOOT is at index 7
    return probs[7];
});

// Backend-calculated conditional make probability for the ball handler (pressure-adjusted)
const ballHandlerMakeProb = ref(null);
const ballHandlerBaseProb = ref(null);
const threePolicyLabels = computed(() => buildPolicyLabels({
  state: currentGameState.value, probabilities: policyProbsForDisplay.value,
  visibleIds: props.situationEditing && props.situationSelected !== null
    ? [...new Set([...policyVisibility.value, props.situationSelected])] : [...policyVisibility.value], makeProbability: ballHandlerMakeProb.value,
  showShotValues: showValueAnnotations.value, names: props.playerDisplayNames, numbers: props.playerJerseyNumbers,
}));
const DEFENDER_PRESSURE_SHAKE_EPS = 0.001;
const OFFENSE_SHELL_LOW = [17, 60, 131];
const OFFENSE_SHELL_HIGH = [30, 192, 30];
const OFFENSE_EP_COLOR_MIN = 0.5;
const OFFENSE_EP_COLOR_MAX = 2;

function clamp01(value) {
  const num = Number(value);
  if (!Number.isFinite(num)) return 0;
  return Math.max(0, Math.min(1, num));
}

function lerpChannel(a, b, t) {
  return Math.round(a + ((b - a) * t));
}

function offenseShellColor(playerId) {
  const epRaw = Number(currentGameState.value?.ep_by_player?.[playerId]);
  const ep = Number.isFinite(epRaw) ? epRaw : 0;
  const epRange = Math.max(1e-9, OFFENSE_EP_COLOR_MAX - OFFENSE_EP_COLOR_MIN);
  const t = clamp01((ep - OFFENSE_EP_COLOR_MIN) / epRange);
  const r = lerpChannel(OFFENSE_SHELL_LOW[0], OFFENSE_SHELL_HIGH[0], t);
  const g = lerpChannel(OFFENSE_SHELL_LOW[1], OFFENSE_SHELL_HIGH[1], t);
  const b = lerpChannel(OFFENSE_SHELL_LOW[2], OFFENSE_SHELL_HIGH[2], t);
  return `rgb(${r}, ${g}, ${b})`;
}

function playerTeamClass(player) {
  if (player?.owner === 'user') return 'player-user';
  if (player?.owner === 'ai') return 'player-ai';
  return player?.isOffense ? 'player-offense' : 'player-defense';
}

function playerUniformColor(player) {
  if (player?.owner === 'user') return '#007bff';
  if (player?.owner === 'ai') return '#dc3545';
  return player?.isOffense ? offenseShellColor(player.id) : '#dc3545';
}

function playerCircleStyle(player) {
  const style = { cursor: 'grab' };
  if (player?.owner === 'user' || player?.owner === 'ai') {
    return style;
  }
  if (player?.isOffense) {
    style.fill = offenseShellColor(player.id);
  }
  return style;
}

function shotPressureColor(pressureReduction, maxReduction = 1) {
  const denom = Number.isFinite(Number(maxReduction)) && Number(maxReduction) > 0
    ? Number(maxReduction)
    : 1;
  const p = clamp01(Number(pressureReduction) / denom);
  // 0.0 => orange (low pressure), 1.0 => red (high pressure)
  const hue = 28 * (1 - p);
  return `hsl(${hue}, 92%, 54%)`;
}

const dominantShotPressureDefender = computed(() => {
  const gs = currentGameState.value;
  if (!gs || gs.ball_holder === null || gs.ball_holder === undefined) return null;

  const shooterId = Number(gs.ball_holder);
  if (!Number.isFinite(shooterId)) return null;

  const positions = Array.isArray(gs.positions) ? gs.positions : null;
  const shooterPos = positions?.[shooterId];
  const basketPos = Array.isArray(gs.basket_position) ? gs.basket_position : null;
  if (!Array.isArray(shooterPos) || !Array.isArray(basketPos)) return null;

  const dir = axialToCartesian(
    Number(basketPos[0]) - Number(shooterPos[0]),
    Number(basketPos[1]) - Number(shooterPos[1]),
  );
  const dirNorm = Math.hypot(dir.x, dir.y) || 1;
  const arcDegRaw = Number(gs.shot_pressure_arc_degrees ?? 60);
  const arcDeg = Number.isFinite(arcDegRaw) ? Math.max(1, Math.min(360, arcDegRaw)) : 60;
  const cosThreshold = Math.cos((arcDeg * Math.PI) / 360);
  const distanceToBasket = hexDistance(shooterPos, basketPos);

  const offenseIds = Array.isArray(gs.offense_ids) ? gs.offense_ids : [];
  const defenseIds = Array.isArray(gs.defense_ids) ? gs.defense_ids : [];
  const opponentIds = offenseIds.includes(shooterId) ? defenseIds : offenseIds;

  const maxRaw = Number(gs.shot_pressure_max ?? 0.5);
  const shotPressureMax = Number.isFinite(maxRaw) ? Math.max(0, maxRaw) : 0.5;
  const lambdaRaw = Number(gs.shot_pressure_lambda ?? 1.0);
  const shotPressureLambda = Number.isFinite(lambdaRaw) ? Math.max(0, lambdaRaw) : 1.0;

  let best = null;
  for (const rawDefenderId of opponentIds) {
    const defenderId = Number(rawDefenderId);
    if (!Number.isFinite(defenderId)) continue;
    const defenderPos = positions?.[defenderId];
    if (!Array.isArray(defenderPos)) continue;

    const dq = Number(defenderPos[0]) - Number(shooterPos[0]);
    const dr = Number(defenderPos[1]) - Number(shooterPos[1]);
    const v = axialToCartesian(dq, dr);
    const vNorm = Math.hypot(v.x, v.y);
    if (vNorm === 0) continue;

    const cosang = (v.x * dir.x + v.y * dir.y) / (vNorm * dirNorm);
    const dDef = hexDistance(shooterPos, defenderPos);
    if (cosang < cosThreshold || dDef > distanceToBasket) continue;

    const angleFactor = cosThreshold < 1 ? (cosang - cosThreshold) / (1 - cosThreshold) : 1;
    const distanceReduction = shotPressureMax * Math.exp(-shotPressureLambda * (dDef - 1));
    const reduction = clamp01(distanceReduction * (angleFactor ** 2));

    if (!best || reduction > best.reduction) {
      best = { defenderId, reduction };
    }
  }
  return best;
});

const ballHandlerPressureReduction = computed(() => {
  const rawReduction = clamp01(Number(dominantShotPressureDefender.value?.reduction ?? 0));
  // Treat tiny numeric noise as no pressure so the ring disappears cleanly.
  return rawReduction <= 0.01 ? 0 : rawReduction;
});

const ballHandlerShotPressureRing = computed(() => {
  const gs = currentGameState.value;
  if (!gs || !showShotPressureRing.value) return null;
  if (!gs.shot_pressure_enabled) return null;
  if (gs.ball_holder === null || gs.ball_holder === undefined) return null;

  const pressureReduction = Number(ballHandlerPressureReduction.value);
  if (!Number.isFinite(pressureReduction) || pressureReduction <= 0) return null;

  const pid = Number(dominantShotPressureDefender.value?.defenderId);
  if (!Number.isFinite(pid)) return null;

  const scaleDenom = Number(gs.shot_pressure_max);
  const normalizedPressure = clamp01(
    pressureReduction / (Number.isFinite(scaleDenom) && scaleDenom > 0 ? scaleDenom : 1),
  );
  const opacity = 0.35 + (0.55 * normalizedPressure);
  const strokeWidth = HEX_RADIUS * (0.065 + 0.1 * normalizedPressure);
  const playerMarkerRadius = HEX_RADIUS * 0.8;
  const ringGapPx = 1.0;
  const ringRadius = playerMarkerRadius + ringGapPx + (strokeWidth / 2);
  const pressurePct = pressureReduction * 100;
  const pulseEnabled = normalizedPressure >= 0.2;
  const pulseDurationSec = 1.7 - (0.9 * normalizedPressure);
  const pulseScale = 1.0 + (0.02 + 0.05 * normalizedPressure);
  const basePct = Number.isFinite(Number(ballHandlerBaseProb.value))
    ? Number(ballHandlerBaseProb.value) * 100
    : null;
  const finalPct = Number.isFinite(Number(ballHandlerMakeProb.value))
    ? Number(ballHandlerMakeProb.value) * 100
    : null;

  return {
    playerId: pid,
    color: shotPressureColor(pressureReduction, scaleDenom),
    opacity,
    strokeWidth,
    radius: ringRadius,
    normalizedPressure,
    pulseEnabled,
    pulseDurationSec,
    pulseScale,
    pressurePct,
    basePct,
    finalPct,
  };
});

const defenderTurnoverPressureById = computed(() => {
  const out = {};
  const gs = currentGameState.value;
  if (!gs) return out;

  const setPressure = (defenderId, turnoverProb) => {
    const did = Number(defenderId);
    const prob = clamp01(Number(turnoverProb));
    if (!Number.isFinite(did) || prob <= DEFENDER_PRESSURE_SHAKE_EPS) return;
    const existing = Number(out[did] || 0);
    out[did] = Math.max(existing, prob);
  };

  // Primary source: backend's per-step defender pressure diagnostics.
  const pressureByBallHandler = gs.last_action_results?.defender_pressure;
  if (pressureByBallHandler && typeof pressureByBallHandler === 'object') {
    const ballHolderId = gs.ball_holder;
    const ballHolderNum = Number(ballHolderId);
    const ballHandlerPressure = pressureByBallHandler[ballHolderId]
      ?? pressureByBallHandler[String(ballHolderId)]
      ?? (Number.isFinite(ballHolderNum) ? pressureByBallHandler[ballHolderNum] : null);
    const defenders = Array.isArray(ballHandlerPressure?.defenders) ? ballHandlerPressure.defenders : [];
    for (const defenderInfo of defenders) {
      setPressure(defenderInfo?.defender_id, defenderInfo?.turnover_prob);
    }
  }

  // Fallback source: replicate backend geometry so pressure is still visible
  // if last_action_results is stale or missing in the current render frame.
  const ballHolderId = Number(gs.ball_holder);
  const offenseIds = Array.isArray(gs.offense_ids) ? gs.offense_ids.map(Number) : [];
  const defenseIds = Array.isArray(gs.defense_ids) ? gs.defense_ids.map(Number) : [];
  const positions = Array.isArray(gs.positions) ? gs.positions : null;
  const basketPos = Array.isArray(gs.basket_position) ? gs.basket_position : null;
  if (!Number.isFinite(ballHolderId) || !positions || !Array.isArray(basketPos)) return out;
  if (!offenseIds.includes(ballHolderId)) return out;
  const ballPos = positions?.[ballHolderId];
  if (!Array.isArray(ballPos)) return out;

  const toBasket = axialToCartesian(
    Number(basketPos[0]) - Number(ballPos[0]),
    Number(basketPos[1]) - Number(ballPos[1]),
  );
  const basketNorm = Math.hypot(toBasket.x, toBasket.y);
  if (basketNorm <= 0) return out;

  const distLimitRaw = Number(gs.defender_pressure_distance ?? 1);
  const distLimit = Number.isFinite(distLimitRaw) ? Math.max(0, distLimitRaw) : 1;
  const baseTurnoverRaw = Number(gs.defender_pressure_turnover_chance ?? 0.05);
  const baseTurnover = Number.isFinite(baseTurnoverRaw) ? Math.max(0, baseTurnoverRaw) : 0.05;
  const decayRaw = Number(gs.defender_pressure_decay_lambda ?? 1.0);
  const decayLambda = Number.isFinite(decayRaw) ? Math.max(0, decayRaw) : 1.0;

  for (const defenderIdRaw of defenseIds) {
    const defenderId = Number(defenderIdRaw);
    if (!Number.isFinite(defenderId)) continue;
    const defenderPos = positions?.[defenderId];
    if (!Array.isArray(defenderPos)) continue;

    const dDef = hexDistance(ballPos, defenderPos);
    if (!Number.isFinite(dDef) || dDef > distLimit) continue;

    const toDefender = axialToCartesian(
      Number(defenderPos[0]) - Number(ballPos[0]),
      Number(defenderPos[1]) - Number(ballPos[1]),
    );
    const defenderNorm = Math.hypot(toDefender.x, toDefender.y);
    if (defenderNorm <= 0) continue;

    const cosAngle = ((toBasket.x * toDefender.x) + (toBasket.y * toDefender.y)) / (basketNorm * defenderNorm);
    if (!Number.isFinite(cosAngle) || cosAngle < 0) continue;

    const turnoverProb = baseTurnover * Math.exp(-decayLambda * Math.max(0, dDef - 1));
    setPressure(defenderId, turnoverProb);
  }

  return out;
});

const ballHandlerTurnoverPressureMeter = computed(() => {
  const gs = currentGameState.value;
  const ballHolderId = Number(gs?.ball_holder);
  if (!gs || !Number.isFinite(ballHolderId)) {
    return {
      actualProb: 0,
      normalized: 0,
      maxPossible: 0,
      color: '#f59e0b',
      title: 'Turnover pressure 0.0%',
    };
  }

  const offenseIds = Array.isArray(gs.offense_ids) ? gs.offense_ids.map(Number).filter((id) => Number.isFinite(id)) : [];
  const defenseIds = Array.isArray(gs.defense_ids) ? gs.defense_ids.map(Number).filter((id) => Number.isFinite(id)) : [];
  const defenderIds = offenseIds.includes(ballHolderId) ? defenseIds : offenseIds;

  const perDefenderMap = defenderTurnoverPressureById.value || {};
  let complement = 1.0;
  for (const defenderId of defenderIds) {
    const p = clamp01(
      Number(
        perDefenderMap[defenderId]
        ?? perDefenderMap[String(defenderId)]
        ?? 0,
      ),
    );
    complement *= (1.0 - p);
  }
  const actualProb = clamp01(1.0 - complement);

  const baseChance = clamp01(Number(gs.defender_pressure_turnover_chance ?? 0.05));
  const maxPossible = defenderIds.length > 0
    ? clamp01(1.0 - Math.pow(1.0 - baseChance, defenderIds.length))
    : 0;
  const normalized = maxPossible > 1e-6 ? clamp01(actualProb / maxPossible) : 0;

  const hue = Math.round(48 * (1 - normalized)); // yellow -> red as pressure rises
  const color = `hsl(${hue}, 100%, 58%)`;
  const title = `Turnover pressure ${(actualProb * 100).toFixed(1)}% (meter ${(normalized * 100).toFixed(1)}% of max ${(maxPossible * 100).toFixed(1)}%)`;

  return {
    actualProb,
    normalized,
    maxPossible,
    color,
    title,
  };
});

function getDefenderTurnoverPressure(playerId) {
  const pressure = Number(
    defenderTurnoverPressureById.value[playerId]
      ?? defenderTurnoverPressureById.value[String(playerId)]
      ?? 0,
  );
  return Number.isFinite(pressure) ? Math.max(0, pressure) : 0;
}

function getDefenderPressureNormalized(turnoverPressure) {
  const gs = currentGameState.value;
  const base = Number(gs?.defender_pressure_turnover_chance);
  const denom = Number.isFinite(base) && base > 0 ? base : 0.05;
  return clamp01(Number(turnoverPressure) / denom);
}

function getDefenderPressureShakeStyle(playerId) {
  const turnoverPressure = getDefenderTurnoverPressure(playerId);
  if (turnoverPressure <= DEFENDER_PRESSURE_SHAKE_EPS) return {};

  const normalized = getDefenderPressureNormalized(turnoverPressure);
  const ampPx = 0.55 + (2.4 * normalized);
  const durationSec = 0.40 - (0.12 * normalized);
  const rotDeg = 0.18 + (0.95 * normalized);

  return {
    '--defender-pressure-shake-amp': `${ampPx.toFixed(2)}px`,
    '--defender-pressure-shake-duration': `${Math.max(0.20, durationSec).toFixed(3)}s`,
    '--defender-pressure-shake-rot': `${rotDeg.toFixed(2)}deg`,
  };
}

function formatShotPressureRingTitle(ring) {
  if (!ring) return '';
  const pressure = Number(ring.pressurePct);
  const basePct = Number(ring.basePct);
  const finalPct = Number(ring.finalPct);
  const defenderLabel = `Defender ${Number(ring.playerId)}`;
  if (Number.isFinite(basePct) && Number.isFinite(finalPct)) {
    return `${defenderLabel} pressure ${pressure.toFixed(1)}% (${basePct.toFixed(1)}% -> ${finalPct.toFixed(1)}%)`;
  }
  return `${defenderLabel} pressure ${pressure.toFixed(1)}%`;
}

function formatDefenderTurnoverPressureTitle(playerId) {
  const pressure = getDefenderTurnoverPressure(playerId);
  if (!Number.isFinite(pressure) || pressure <= DEFENDER_PRESSURE_SHAKE_EPS) return '';
  return `Turnover pressure ${(pressure * 100).toFixed(1)}%`;
}

function getPlayerRenderCenter(player) {
  if (!player) return { x: 0, y: 0 };
  if (draggedPlayerId.value === player.id) {
    return { x: draggedPlayerPos.x, y: draggedPlayerPos.y };
  }
  return { x: player.x, y: player.y };
}

function getBallPressureMeterPath(player) {
  const center = getPlayerRenderCenter(player);
  const r = HEX_RADIUS * 0.9;
  const x = Number(center.x || 0);
  const y = Number(center.y || 0);
  return `M ${x} ${y - r} A ${r} ${r} 0 0 1 ${x} ${y + r}`;
}

function getBallPressureSeamPath(player) {
  const center = getPlayerRenderCenter(player);
  const r = HEX_RADIUS * 0.9;
  const x = Number(center.x || 0);
  const y = Number(center.y || 0);
  // Left-side seam from 6 -> 12 o'clock (opposite the TO meter arc).
  return `M ${x} ${y + r} A ${r} ${r} 0 0 1 ${x} ${y - r}`;
}

function getBallPressureMeterStyle() {
  const meter = ballHandlerTurnoverPressureMeter.value;
  const r = HEX_RADIUS * 0.9;
  const halfCircumference = Math.PI * r;
  const filled = Math.max(0, Math.min(halfCircumference, halfCircumference * Number(meter?.normalized || 0)));
  return {
    stroke: meter?.color || '#f59e0b',
    strokeDasharray: `${filled.toFixed(2)} ${halfCircumference.toFixed(2)}`,
  };
}

function formatBallPressureMeterLabel() {
  const meter = ballHandlerTurnoverPressureMeter.value;
  const pct = Math.max(0, Math.min(100, Number(meter?.actualProb || 0) * 100));
  return `TO ${pct.toFixed(1)}%`;
}

function formatPlayerTooltipTitle(playerId) {
  const parts = [];
  const ring = ballHandlerShotPressureRing.value;
  if (ring && Number(ring.playerId) === Number(playerId)) {
    parts.push(formatShotPressureRingTitle(ring));
  }
  const turnoverLabel = formatDefenderTurnoverPressureTitle(playerId);
  if (turnoverLabel) parts.push(turnoverLabel);
  return parts.join(' | ');
}

async function fetchBallHandlerMakeProb() {
  const gs = currentGameState.value;
  if (!gs || gs.ball_holder === null) {
    ballHandlerMakeProb.value = null;
    ballHandlerBaseProb.value = null;
    return;
  }
  
  // Prefer the backend-provided state value when available.
  if (typeof gs.ball_handler_shot_probability === 'number') {
    ballHandlerMakeProb.value = gs.ball_handler_shot_probability;
    // Replay snapshots currently store final probability only.
    ballHandlerBaseProb.value = null;
    console.log('[GameBoard] Using stored shot probability from state:', gs.ball_handler_shot_probability);
    return;
  }

  if (props.disableBackendValueFetches) {
    ballHandlerMakeProb.value = null;
    ballHandlerBaseProb.value = null;
    return;
  }
  
  // Otherwise, fetch from API (live gameplay)
  try {
    const resp = await getShotProbability(gs.ball_holder);
    const base = resp?.shot_probability ?? null;
    const p = resp?.shot_probability_final ?? resp?.shot_probability ?? null;
    ballHandlerBaseProb.value = typeof base === 'number' ? base : null;
    ballHandlerMakeProb.value = typeof p === 'number' ? p : null;
  } catch (e) {
    console.warn('[GameBoard] Failed to fetch ball-handler make prob', e);
    ballHandlerMakeProb.value = null;
    ballHandlerBaseProb.value = null;
  }
}

onMounted(() => {
  fetchBallHandlerMakeProb();
  window.addEventListener('mousedown', onGlobalMouseDown);
});

watch(
  () => ({
    ball_holder: currentGameState.value?.ball_holder,
    positions: currentGameState.value?.positions,
    shot_clock: currentGameState.value?.shot_clock,
    isManualStepping: props.isManualStepping,
  }),
  () => {
    fetchBallHandlerMakeProb();
  },
  { deep: true }
);

function resolveOutcomePointForPlayer(playerId) {
    const pid = Number(playerId);
    if (!Number.isFinite(pid)) return null;
    const playerPos = currentGameState.value?.positions?.[pid];
    if (!Array.isArray(playerPos) || playerPos.length < 2) return null;
    const [pq, pr] = playerPos;
    return axialToCartesian(pq, pr);
}

function normalizeForcedEpisodeOutcome(rawOutcome) {
    if (!rawOutcome || typeof rawOutcome !== 'object' || !currentGameState.value) return null;
    const type = String(rawOutcome.type || '').trim().toUpperCase();
    if (!type) return null;

    const allowedTypes = new Set([
        'DEFENSIVE_VIOLATION',
        'OFFENSIVE_VIOLATION',
        'TURNOVER',
        'SHOT_CLOCK_VIOLATION',
        'MADE_SHOT',
        'MISSED_SHOT',
        'DEFENSIVE_REBOUND',
    ]);
    if (!allowedTypes.has(type)) return null;

    const outcome = { type };
    const forcedPlayerId = Number(rawOutcome.playerId ?? rawOutcome.player_id);
    if (Number.isFinite(forcedPlayerId)) {
        outcome.playerId = forcedPlayerId;
    }

    const forcedX = Number(rawOutcome.x);
    const forcedY = Number(rawOutcome.y);
    if (Number.isFinite(forcedX) && Number.isFinite(forcedY)) {
        outcome.x = forcedX;
        outcome.y = forcedY;
    } else if (Number.isFinite(forcedPlayerId)) {
        const point = resolveOutcomePointForPlayer(forcedPlayerId);
        if (point) {
            outcome.x = point.x;
            outcome.y = point.y;
        }
    }

    if (type === 'MADE_SHOT' || type === 'MISSED_SHOT') {
        outcome.isThree = Boolean(rawOutcome.isThree ?? rawOutcome.is_three ?? false);
        outcome.isDunk = Boolean(rawOutcome.isDunk ?? rawOutcome.is_dunk ?? false);
    }

    return outcome;
}

const episodeOutcome = computed(() => {
    // A completed multi-possession episode takes precedence over the final
    // possession event (for example, a defensive rebound) so the board makes
    // it clear that play is over.
    if (currentGameState.value?.enable_multi_possession && currentGameState.value.done) {
        // GIF capture first renders the terminal action (whose compact banner
        // remains visible), then holds the game title on its own final frame.
        // Do not fall through to the legacy oversized made/missed overlay
        // while the action itself is being captured.
        return props.showEndGameOutcome ? { type: 'END_GAME' } : null;
    }

    const forcedOutcome = normalizeForcedEpisodeOutcome(props.forcedEpisodeOutcome);
    if (forcedOutcome) return forcedOutcome;

    if (!currentGameState.value || !currentGameState.value.done) {
        return null; // Game is not over
    }

    const results = currentGameState.value.last_action_results;
    if (!results) return null;

    const resolveViolationPosition = (violation) => {
        if (!violation || typeof violation !== 'object') return null;
        if (Array.isArray(violation.position) && violation.position.length >= 2) {
            const [vq, vr] = violation.position;
            return axialToCartesian(vq, vr);
        }
        return resolveOutcomePointForPlayer(violation.player_id);
    };

    const rebound = results.rebound || (Array.isArray(results.rebounds) ? results.rebounds[0] : null);
    if (rebound?.defensive) {
        return {
            type: 'DEFENSIVE_REBOUND',
            playerId: rebound.winner,
            shotShooter: rebound.shot_shooter,
        };
    }

    // Check for shot results
    if (results.shots && Object.keys(results.shots).length > 0) {
        const shooterId = Object.keys(results.shots)[0];
        const shotResult = results.shots[shooterId];
        const pid = parseInt(shooterId, 10);
        const pos = currentGameState.value.positions[pid];
        // isThree comes directly from the backend shot result
        const isThree = shotResult.is_three;
        const [q, r] = pos;
        const bq = currentGameState.value.basket_position[0];
        const br = currentGameState.value.basket_position[1];
        // Older replays lack the selected shot type; retain their legacy label.
        const dist = (Math.abs(q - bq) + Math.abs((q + r) - (bq + br)) + Math.abs(r - br)) / 2;
        const isDunk = Boolean(shotResult.is_dunk ?? (dist === 0));
        return {
            type: shotResult.success ? 'MADE_SHOT' : 'MISSED_SHOT',
            isThree,
            isDunk,
            playerId: pid,
        };
    }

    // Check for defensive lane violations
    if (results.defensive_lane_violations && results.defensive_lane_violations.length > 0) {
        const violation = results.defensive_lane_violations[0];
        const point = resolveViolationPosition(violation);
        if (point) {
            return { type: 'DEFENSIVE_VIOLATION', x: point.x, y: point.y, playerId: violation.player_id };
        }
        return { type: 'DEFENSIVE_VIOLATION', playerId: violation?.player_id };
    }

    // Check for offensive lane violations
    if (results.offensive_lane_violations && results.offensive_lane_violations.length > 0) {
        const violation = results.offensive_lane_violations[0];
        const point = resolveViolationPosition(violation);
        if (point) {
            return { type: 'OFFENSIVE_VIOLATION', x: point.x, y: point.y, playerId: violation.player_id };
        }
        return { type: 'OFFENSIVE_VIOLATION', playerId: violation?.player_id };
    }

    // Check for turnover results
    let allTurnovers = results.turnovers ? [...results.turnovers] : [];
    if (results.passes) {
        for (const pass_res of Object.values(results.passes)) {
            if (pass_res.turnover) {
                allTurnovers.push(pass_res);
            }
        }
    }

    if (allTurnovers.length > 0) {
        const turnover = allTurnovers[0] && typeof allTurnovers[0] === 'object' ? allTurnovers[0] : {};
        const outcome = {
            type: 'TURNOVER',
            playerId: turnover.player_id,
            stolenBy: turnover.stolen_by,
            reason: turnover.reason,
        };
        if (Array.isArray(turnover.turnover_pos) && turnover.turnover_pos.length >= 2) {
            const { x, y } = axialToCartesian(turnover.turnover_pos[0], turnover.turnover_pos[1]);
            outcome.x = x;
            outcome.y = y;
        }
        return outcome;
    }

    // Check for shot clock violation
    if (currentGameState.value.shot_clock <= 0) {
        return { type: 'SHOT_CLOCK_VIOLATION' };
    }

    return null; // No definitive outcome found
});

const playerTransitions = computed(() => {
  if (props.gameHistory.length < 2) {
    return [];
  }
  const transitions = [];
  const progress = Math.max(0, Math.min(1, Number(props.moveProgress ?? 1)));
  // Start from the second state, as moves happen between states.
  for (let step = 1; step < props.gameHistory.length; step++) {
    const previousGameState = props.gameHistory[step - 1];
    const currentGameState = props.gameHistory[step];
    const isLastStep = step === props.gameHistory.length - 1;
    // Opacity should match the destination ghost cell's opacity.
    const opacity = 0.1 + (0.2 * (step - 1) / (props.gameHistory.length - 1));

    for (let playerId = 0; playerId < currentGameState.positions.length; playerId++) {
      const prevPos = previousGameState.positions[playerId];
      const currentPos = currentGameState.positions[playerId];

      // Check if the position has changed
      if (prevPos[0] !== currentPos[0] || prevPos[1] !== currentPos[1]) {
        const { x: startX, y: startY } = axialToCartesian(prevPos[0], prevPos[1]);
        const { x: fullEndX, y: fullEndY } = axialToCartesian(currentPos[0], currentPos[1]);
        const endX = isLastStep && progress < 1 ? startX + (fullEndX - startX) * progress : fullEndX;
        const endY = isLastStep && progress < 1 ? startY + (fullEndY - startY) * progress : fullEndY;
        
        const isOffense = currentGameState.offense_ids.includes(playerId);
        const owner = getPlayerOwner(currentGameState, playerId);
        const arrowTone = owner === 'user' || owner === 'ai'
          ? owner
          : (isOffense ? 'user' : 'ai');

        transitions.push({
          key: `arrow-${step}-${playerId}`,
          startX,
          startY,
          endX,
          endY,
          opacity,
          isOffense,
          arrowTone,
        });
      }
    }
  }
  return transitions;
});

// Compute pass rays from ball handler to teammates with pass success probabilities
const passRays = computed(() => {
  const gs = currentGameState.value;
  if (!passRaysVisible.value) return [];
  if (!gs || gs.ball_holder === null || gs.ball_holder === undefined) return [];
  
  const ballHandlerId = gs.ball_holder;
  const ballHandlerPos = gs.positions[ballHandlerId];
  if (!ballHandlerPos) return [];
  
  const [bhQ, bhR] = ballHandlerPos;
  const bhCoords = axialToCartesian(bhQ, bhR);
  
  const isOffense = gs.offense_ids.includes(ballHandlerId);
  const teamIds = isOffense ? gs.offense_ids : gs.defense_ids;
  
  const rays = [];
  const usePlacementPreview = !!(props.placementMode && props.placementEditable && props.placementPassProbs && Object.keys(props.placementPassProbs || {}).length);
  const stealMap = usePlacementPreview ? props.placementPassProbs : (passStealProbs.value || {});
  for (const teammateId of teamIds) {
    if (teammateId === ballHandlerId) continue;
    
    const teammatePos = gs.positions[teammateId];
    if (!teammatePos) continue;
    
    const [tmQ, tmR] = teammatePos;
    const tmCoords = axialToCartesian(tmQ, tmR);
    
    const stealProbRaw = stealMap ? stealMap[teammateId] : null;
    const hasProb = stealProbRaw !== null && stealProbRaw !== undefined && !Number.isNaN(Number(stealProbRaw));
    // In live mode, if no probability is available, skip drawing this ray (preserves old behavior)
    if (!hasProb && !usePlacementPreview) continue;
    const stealProb = hasProb ? Number(stealProbRaw) : 0;
    const stealFraction = Math.max(0, Math.min(1, stealProb > 1 ? stealProb / 100 : stealProb));
    const passSuccessFraction = 1 - stealFraction;
    const passSuccessPercent = hasProb ? passSuccessFraction * 100 : null;
    const passSuccessLabel = hasProb ? `${passSuccessPercent.toFixed(1)}%` : '—';
    // Keep original visual emphasis behavior (based on steal probability),
    // while displaying pass-success percentage text.
    const passSuccessOpacity = hasProb ? probToStealAlpha(stealFraction) : 0.3;
    
    // Calculate midpoint for label placement
    const midX = (bhCoords.x + tmCoords.x) / 2;
    const midY = (bhCoords.y + tmCoords.y) / 2;
    
    rays.push({
      x1: bhCoords.x,
      y1: bhCoords.y,
      x2: tmCoords.x,
      y2: tmCoords.y,
      midX,
      midY,
      passSuccessProb: passSuccessPercent, // Rounded to nearest percent (nullable)
      passSuccessLabel,
      passSuccessOpacity,
      teammateId,
    });
  }
  
  return rays;
});

// Preview which teammate will receive a pass based on current selection/strategy
const passTargetPreview = computed(() => {
  const gs = currentGameState.value;
  if (!passRaysVisible.value) return null;
  if (!gs || gs.ball_holder === null || gs.ball_holder === undefined) return null;

  let passerId = gs.ball_holder;
  let action = props.selectedActions?.[passerId];
  // During capture, selected actions are historical actions_taken for the rendered step.
  // A successful pass changes ball_holder, so recover passer from selected actions.
  if (props.disableTransitions && props.selectedActions) {
    const passEntries = Object.entries(props.selectedActions).filter(
      ([, act]) => typeof act === 'string' && /^PASS(?:_|->)/.test(act)
    );
    if (passEntries.length === 1) {
      passerId = Number(passEntries[0][0]);
      action = passEntries[0][1];
    }
  }
  if (!action || !/^PASS(?:_|->)/.test(action)) return null;

  const pointerTargetId = resolvePassTargetFromAction(gs, passerId, action);
  if (pointerTargetId !== null) {
    const passerPos = gs.positions?.[passerId];
    const recvPos = gs.positions?.[pointerTargetId];
    if (!passerPos || !recvPos) return null;
    const passerCoords = axialToCartesian(passerPos[0], passerPos[1]);
    const recvCoords = axialToCartesian(recvPos[0], recvPos[1]);
    return {
      passerId,
      receiverId: pointerTargetId,
      start: passerCoords,
      end: recvCoords,
      strategy: 'pointer_targeted',
      distance: hexDistance(passerPos, recvPos),
      value: null,
      stealProb: (passStealProbs.value?.[pointerTargetId] ?? null),
      ep: (gs.ep_by_player && gs.ep_by_player[pointerTargetId] !== undefined)
        ? Number(gs.ep_by_player[pointerTargetId])
        : null,
    };
  }

  if (!action.startsWith('PASS_')) return null;

  const dirIdx = PASS_ACTION_TO_DIR[action];
  if (dirIdx === undefined) return null;

  const passerPos = gs.positions?.[passerId];
  if (!passerPos) return null;

  const arcDegrees = gs.pass_arc_degrees ?? 60;
  const halfAngleRad = (Math.max(1, Math.min(360, arcDegrees)) * Math.PI) / 360;
  const dirVec = HEX_DIRECTIONS[dirIdx];
  const dirCart = axialToCartesian(dirVec[0], dirVec[1]);
  const dirNorm = Math.hypot(dirCart.x, dirCart.y) || 1;
  const cosThreshold = Math.cos(halfAngleRad) - PASS_COS_EPS;

  const inArc = (targetPos) => {
    const [tq, tr] = targetPos;
    const vx = tq - passerPos[0];
    const vy = tr - passerPos[1];
    const vCart = axialToCartesian(vx, vy);
    const vNorm = Math.hypot(vCart.x, vCart.y);
    if (vNorm === 0) return false;
    const cosang = (vCart.x * dirCart.x + vCart.y * dirCart.y) / (vNorm * dirNorm);
    return cosang >= cosThreshold;
  };

  const isOffense = gs.offense_ids?.includes(passerId);
  const teamIds = isOffense ? gs.offense_ids : gs.defense_ids;
  if (!teamIds) return null;

  const strategy = (gs.pass_target_strategy || 'nearest').toLowerCase();
  let best = null;

  for (const tid of teamIds) {
    if (tid === passerId) continue;
    const tPos = gs.positions?.[tid];
    if (!tPos || !inArc(tPos)) continue;

    const distance = hexDistance(passerPos, tPos);

    if (strategy === 'best_ev') {
      const ep = (gs.ep_by_player && gs.ep_by_player[tid] !== undefined)
        ? Number(gs.ep_by_player[tid])
        : 0;
      const stealProb = passStealProbs.value?.[tid] ?? 0;
      const value = (1 - stealProb) * ep;
      const candidate = {
        receiverId: tid,
        distance,
        value,
        stealProb,
        ep,
      };
      if (
        !best ||
        candidate.value > best.value + 1e-9 ||
        (Math.abs(candidate.value - best.value) < 1e-9 && distance < best.distance) ||
        (Math.abs(candidate.value - best.value) < 1e-9 && distance === best.distance && tid < best.receiverId)
      ) {
        best = candidate;
      }
    } else {
      const candidate = { receiverId: tid, distance };
      if (!best || distance < best.distance || (distance === best.distance && tid < best.receiverId)) {
        best = candidate;
      }
    }
  }

  if (!best) return null;

  const passerCoords = axialToCartesian(passerPos[0], passerPos[1]);
  const recvPos = gs.positions[best.receiverId];
  const recvCoords = axialToCartesian(recvPos[0], recvPos[1]);

  return {
    passerId,
    receiverId: best.receiverId,
    start: passerCoords,
    end: recvCoords,
    strategy,
    distance: best.distance,
    value: best.value ?? null,
    stealProb: best.stealProb ?? null,
    ep: best.ep ?? null,
  };
});

const normalizedPassAnimationStyle = computed(() => {
  const mode = String(props.passAnimationStyle || 'projectile').toLowerCase();
  return mode === 'ray' ? 'ray' : 'projectile';
});

function capturePassFlashFromState(state) {
  const actionResults = state?.last_action_results;
  const passes = actionResults?.passes && typeof actionResults.passes === 'object'
    ? actionResults.passes
    : {};
  let passerId = null;
  let receiverId = null;
  let kind = 'pass';

  for (const [rawPasserId, pass] of Object.entries(passes)) {
    const target = Number(pass?.target);
    if (pass?.success && Number.isFinite(target)) {
      passerId = Number(rawPasserId);
      receiverId = target;
      break;
    }
  }

  if (!Number.isFinite(passerId) || !Number.isFinite(receiverId)) {
    const intercepted = (Array.isArray(actionResults?.turnovers) ? actionResults.turnovers : [])
      .find((turnover) => (
        turnover
        && String(turnover.reason || '').toLowerCase() === 'steal'
        && Number.isFinite(Number(turnover.player_id))
        && Number.isFinite(Number(turnover.stolen_by))
      ));
    if (intercepted) {
      passerId = Number(intercepted.player_id);
      receiverId = Number(intercepted.stolen_by);
      kind = 'steal';
    }
  }

  if (!Number.isFinite(passerId) || !Number.isFinite(receiverId)) return null;
  const passerPos = state?.positions?.[passerId];
  const receiverPos = state?.positions?.[receiverId];
  if (!passerPos || !receiverPos) return null;
  const start = axialToCartesian(passerPos[0], passerPos[1]);
  const end = axialToCartesian(receiverPos[0], receiverPos[1]);
  const timing = actionAnimationTiming(
    'pass',
    hexDistance(passerPos, receiverPos),
    PASS_FLASH_BASE_DURATION_MS,
  );
  return {
    flashKey: `capture-pass-${passerId}-${receiverId}`,
    passerId,
    receiverId,
    kind,
    x1: start.x,
    y1: start.y,
    x2: end.x,
    y2: end.y,
    durationMs: timing.durationMs,
    distance: hexDistance(passerPos, receiverPos),
    labelX: (start.x + end.x) / 2,
    labelY: (start.y + end.y) / 2 - HEX_RADIUS * 0.6,
  };
}

// Exported frames must be reproducible from serialized state. The live flash
// refs are timer-driven, so capture derives the same geometry without relying
// on a watcher having fired before the board is cloned.
const activePassFlash = computed(() => (
  props.disableTransitions
    ? capturePassFlashFromState(currentGameState.value)
    : passFlash.value
));

const passFlashProgress = computed(() => {
  const flash = activePassFlash.value;
  if (!flash) return 0;
  if (props.disableTransitions) {
    return Math.max(0, Math.min(1, Number(props.moveProgress ?? 1)));
  }
  const startedAt = Number(flash.startedAtMs ?? passFlashNowMs.value ?? performance.now());
  const elapsed = Math.max(0, Number(passFlashNowMs.value ?? performance.now()) - startedAt);
  return Math.max(0, Math.min(1, elapsed / Number(flash.durationMs || PASS_FLASH_BASE_DURATION_MS)));
});

const passFlashOpacity = computed(() => {
  const t = passFlashProgress.value;
  if (t <= 0.75) return 1;
  return Math.max(0, 1 - (t - 0.75) / 0.25);
});

const passProjectile = computed(() => {
  const flash = activePassFlash.value;
  if (!flash) return null;

  const dx = flash.x2 - flash.x1;
  const dy = flash.y2 - flash.y1;
  const dist = Math.hypot(dx, dy);
  if (!Number.isFinite(dist) || dist < 1e-6) return null;

  const ux = dx / dist;
  const uy = dy / dist;
  const px = -uy;
  const py = ux;

  const t = passFlashProgress.value;
  const eased = 1 - ((1 - t) * (1 - t));
  const tipX = flash.x1 + dx * eased;
  const tipY = flash.y1 + dy * eased;

  const headLength = Math.min(HEX_RADIUS * 0.92, dist * 0.20) * PROJECTILE_ARROW_LENGTH_SCALE;
  const headHalfWidth = headLength * 0.58;
  const headBaseX = tipX - ux * headLength;
  const headBaseY = tipY - uy * headLength;

  const leftX = headBaseX + px * headHalfWidth;
  const leftY = headBaseY + py * headHalfWidth;
  const rightX = headBaseX - px * headHalfWidth;
  const rightY = headBaseY - py * headHalfWidth;

  const shaftLength = Math.min(HEX_RADIUS * 1.45, dist * 0.30) * PROJECTILE_ARROW_LENGTH_SCALE;
  const shaftX1 = headBaseX;
  const shaftY1 = headBaseY;
  const shaftX2 = headBaseX - ux * shaftLength;
  const shaftY2 = headBaseY - uy * shaftLength;

  const impactPhase = Math.max(0, Math.min(1, (eased - 0.82) / 0.18));
  const impactOpacity = impactPhase > 0 ? (1 - impactPhase) * passFlashOpacity.value : 0;
  const impactRadius = HEX_RADIUS * (0.35 + impactPhase * 1.05);

  return {
    laneOpacity: 0.22 + passFlashOpacity.value * 0.28,
    projectileOpacity: 0.35 + passFlashOpacity.value * 0.65,
    shaftX1,
    shaftY1,
    shaftX2,
    shaftY2,
    headPoints: `${tipX},${tipY} ${leftX},${leftY} ${rightX},${rightY}`,
    impactX: flash.x2,
    impactY: flash.y2,
    impactOpacity,
    impactRadius,
  };
});

const passBallOutline = computed(() => {
  const flash = activePassFlash.value;
  if (!flash) return null;

  const dx = flash.x2 - flash.x1;
  const dy = flash.y2 - flash.y1;
  const dist = Math.hypot(dx, dy);
  if (!Number.isFinite(dist) || dist < 1e-6) return null;

  const t = passFlashProgress.value;
  const eased = 1 - ((1 - t) * (1 - t));
  const x = flash.x1 + dx * eased;
  const y = flash.y1 + dy * eased;
  const edgeFade = Math.max(0, Math.min(1, t / 0.12, (1 - t) / 0.12));
  const opacity = edgeFade * (0.6 + 0.4 * passFlashOpacity.value);

  return {
    x,
    y,
    radius: BASKETBALL_RADIUS,
    opacity,
    rotationDeg: basketballRotationDegrees(
      t,
      flash.distance,
      'pass',
      dx >= 0 ? 1 : -1,
    ),
  };
});

function stopPassFlashClock() {
  if (passFlashRaf.value !== null) {
    cancelAnimationFrame(passFlashRaf.value);
    passFlashRaf.value = null;
  }
}

function startPassFlashClock() {
  stopPassFlashClock();
  const tick = (ts) => {
    passFlashNowMs.value = ts;
    if (passFlash.value && !props.disableTransitions) {
      passFlashRaf.value = requestAnimationFrame(tick);
    } else {
      passFlashRaf.value = null;
    }
  };
  passFlashRaf.value = requestAnimationFrame(tick);
}

function clearPassFlash() {
  if (passFlashTimeout.value) {
    clearTimeout(passFlashTimeout.value);
    passFlashTimeout.value = null;
  }
  stopPassFlashClock();
  passFlash.value = null;
}

function triggerPassFlash(passerId, receiverId, start, end, distance, kind = 'pass') {
  if (passFlashTimeout.value) {
    clearTimeout(passFlashTimeout.value);
    passFlashTimeout.value = null;
  }

  const startedAtMs = performance.now();
  const timing = actionAnimationTiming('pass', distance, PASS_FLASH_BASE_DURATION_MS);
  passFlashNowMs.value = startedAtMs;
  passFlash.value = {
    flashKey: ++passFlashSerial,
    startedAtMs,
    passerId,
    receiverId,
    kind,
    x1: start.x,
    y1: start.y,
    x2: end.x,
    y2: end.y,
    durationMs: timing.durationMs,
    distance,
    labelX: (start.x + end.x) / 2,
    labelY: (start.y + end.y) / 2 - HEX_RADIUS * 0.6,
  };
  triggerLiveInteractionHands('pass', [
    {
      playerId: Number(passerId),
      kind: 'pass-release',
      label: 'Releasing pass',
      phase: 'release',
    },
    {
      playerId: Number(receiverId),
      kind: kind === 'steal' ? 'steal' : 'pass-catch',
      label: kind === 'steal' ? 'Stealing pass' : 'Receiving pass',
      phase: 'catch',
    },
  ], timing.durationMs);
  if (!props.disableTransitions) {
    startPassFlashClock();
  }

  passFlashTimeout.value = setTimeout(() => {
    passFlash.value = null;
    passFlashTimeout.value = null;
  }, timing.durationMs);
}

function reboundDistanceForState(state) {
  const results = state?.last_action_results;
  const rebound = results?.rebound || (Array.isArray(results?.rebounds) ? results.rebounds[0] : null);
  const winnerId = Number(rebound?.winner ?? rebound?.winner_player_id ?? rebound?.player_id);
  const winnerPos = state?.positions?.[winnerId];
  const basketPos = state?.basket_position;
  if (!Array.isArray(winnerPos) || !Array.isArray(basketPos)) return 0;
  return hexDistance(basketPos, winnerPos);
}

function stopReboundFlashClock() {
  if (reboundFlashRaf.value !== null) {
    cancelAnimationFrame(reboundFlashRaf.value);
    reboundFlashRaf.value = null;
  }
}

function startReboundFlashClock() {
  stopReboundFlashClock();
  const tick = (ts) => {
    reboundFlashNowMs.value = ts;
    if (reboundFlash.value && !props.disableTransitions) {
      reboundFlashRaf.value = requestAnimationFrame(tick);
    } else {
      reboundFlashRaf.value = null;
    }
  };
  reboundFlashRaf.value = requestAnimationFrame(tick);
}

function clearReboundFlash() {
  if (reboundFlashTimeout.value) {
    clearTimeout(reboundFlashTimeout.value);
    reboundFlashTimeout.value = null;
  }
  stopReboundFlashClock();
  reboundFlash.value = null;
}

function triggerReboundFlash(state, startDelayMs = 0) {
  clearReboundFlash();
  const timing = actionAnimationTiming(
    'rebound',
    reboundDistanceForState(state),
    REBOUND_FLASH_BASE_DURATION_MS,
  );
  const delayMs = Math.max(0, Number(startDelayMs) || 0);
  reboundFlashNowMs.value = performance.now();
  reboundFlash.value = {
    startedAtMs: reboundFlashNowMs.value + delayMs,
    durationMs: timing.durationMs,
  };
  const results = state?.last_action_results;
  const rebound = results?.rebound
    || (Array.isArray(results?.rebounds) ? results.rebounds[0] : null);
  const winnerId = Number(rebound?.winner ?? rebound?.winner_player_id ?? rebound?.player_id);
  if (Number.isFinite(winnerId)) {
    triggerLiveInteractionHands('rebound', [{
      playerId: winnerId,
      kind: 'rebound-catch',
      label: 'Catching rebound',
      phase: 'catch',
    }], timing.durationMs, delayMs);
  }
  if (!props.disableTransitions) {
    startReboundFlashClock();
  }
  reboundFlashTimeout.value = setTimeout(() => {
    reboundFlash.value = null;
    reboundFlashTimeout.value = null;
    stopReboundFlashClock();
  }, delayMs + timing.durationMs);
}

function buildShotArcGeometry(start, end) {
  const dx = end.x - start.x;
  const dy = end.y - start.y;
  const distance = Math.hypot(dx, dy) || 1;

  const midX = (start.x + end.x) / 2;
  const midY = (start.y + end.y) / 2;

  // Perpendicular direction to shot line
  const perpX = -dy / distance;
  const perpY = dx / distance;

  // Flip curvature as shooter crosses the court midline (sideline to sideline)
  const sideSign = start.y >= courtCenter.value.y ? -1 : 1;
  // Add arc height that scales with shot distance so deeper shots arc more
  const arcHeight = Math.min(HEX_RADIUS * 8, HEX_RADIUS * 0.4 + distance * 0.25);

  const controlX = midX + perpX * arcHeight * sideSign;
  const controlY = midY + perpY * arcHeight * sideSign;

  return {
    path: `M ${start.x} ${start.y} Q ${controlX} ${controlY} ${end.x} ${end.y}`,
    controlX,
    controlY,
  };
}

function captureShotFlashFromState(state) {
  const shots = state?.last_action_results?.shots;
  if (!shots || typeof shots !== 'object') return null;
  const entry = Object.entries(shots)
    .find(([rawShooterId, shot]) => Number.isFinite(Number(rawShooterId)) && shot && typeof shot === 'object');
  if (!entry) return null;
  const [rawShooterId, shot] = entry;
  const shooterId = Number(rawShooterId);
  const shooterPos = actionOriginPositions(state)?.[shooterId];
  const basketPos = state?.basket_position;
  if (!shooterPos || !basketPos) return null;
  const start = axialToCartesian(shooterPos[0], shooterPos[1]);
  const end = axialToCartesian(basketPos[0], basketPos[1]);
  const arc = buildShotArcGeometry(start, end);
  const timing = actionAnimationTiming(
    'shot',
    hexDistance(shooterPos, basketPos),
    SHOT_FLASH_BASE_DURATION_MS,
  );
  return {
    flashKey: `capture-shot-${shooterId}-${Number(shot.success)}`,
    isDunk: Boolean(shot.is_dunk ?? (Number(shot.distance ?? hexDistance(shooterPos, basketPos)) === 0)),
    shooterId,
    blockerId: shot.blocked ? Number(shot.blocker_id) : null,
    x1: start.x,
    y1: start.y,
    x2: end.x,
    y2: end.y,
    controlX: arc.controlX,
    controlY: arc.controlY,
    color: shot.success ? '#22c55e' : '#ef4444',
    path: arc.path,
    durationMs: timing.durationMs,
    distance: hexDistance(shooterPos, basketPos),
  };
}

const activeShotFlash = computed(() => (
  props.disableTransitions
    ? captureShotFlashFromState(currentGameState.value)
    : shotFlash.value
));

function quadraticBezierPoint(start, control, end, t) {
  const clampedT = Math.max(0, Math.min(1, t));
  const oneMinusT = 1 - clampedT;
  return {
    x:
      oneMinusT * oneMinusT * start.x +
      2 * oneMinusT * clampedT * control.x +
      clampedT * clampedT * end.x,
    y:
      oneMinusT * oneMinusT * start.y +
      2 * oneMinusT * clampedT * control.y +
      clampedT * clampedT * end.y,
  };
}

function quadraticBezierTangent(start, control, end, t) {
  const clampedT = Math.max(0, Math.min(1, t));
  return {
    x: 2 * (1 - clampedT) * (control.x - start.x) + 2 * clampedT * (end.x - control.x),
    y: 2 * (1 - clampedT) * (control.y - start.y) + 2 * clampedT * (end.y - control.y),
  };
}

const shotFlashProgress = computed(() => {
  const flash = activeShotFlash.value;
  if (!flash) return 0;
  if (props.disableTransitions) {
    return Math.max(0, Math.min(1, Number(props.moveProgress ?? 1)));
  }
  const startedAt = Number(flash.startedAtMs ?? shotFlashNowMs.value ?? performance.now());
  const elapsed = Math.max(0, Number(shotFlashNowMs.value ?? performance.now()) - startedAt);
  return Math.max(0, Math.min(1, elapsed / Number(flash.durationMs || SHOT_FLASH_BASE_DURATION_MS)));
});

const shotFlashOpacity = computed(() => {
  const t = shotFlashProgress.value;
  if (t <= 0.75) return 1;
  return Math.max(0, 1 - (t - 0.75) / 0.25);
});

const shotLaneOpacity = computed(() => 0.22 + shotFlashOpacity.value * 0.28);

const shotProjectile = computed(() => {
  const flash = activeShotFlash.value;
  if (!flash) return null;

  const start = { x: flash.x1, y: flash.y1 };
  const control = { x: flash.controlX, y: flash.controlY };
  const end = { x: flash.x2, y: flash.y2 };
  const t = shotFlashProgress.value;
  const eased = 1 - ((1 - t) * (1 - t));

  const tip = quadraticBezierPoint(start, control, end, eased);
  const tangent = quadraticBezierTangent(start, control, end, eased);
  const tangentNorm = Math.hypot(tangent.x, tangent.y) || 1;
  const ux = tangent.x / tangentNorm;
  const uy = tangent.y / tangentNorm;
  const px = -uy;
  const py = ux;

  const totalDist = Math.hypot(end.x - start.x, end.y - start.y);
  const headLength = Math.min(HEX_RADIUS * 0.95, totalDist * 0.18) * PROJECTILE_ARROW_LENGTH_SCALE;
  const headHalfWidth = headLength * 0.56;
  const headBaseX = tip.x - ux * headLength;
  const headBaseY = tip.y - uy * headLength;
  const leftX = headBaseX + px * headHalfWidth;
  const leftY = headBaseY + py * headHalfWidth;
  const rightX = headBaseX - px * headHalfWidth;
  const rightY = headBaseY - py * headHalfWidth;

  const shaftLength = Math.min(HEX_RADIUS * 1.5, totalDist * 0.28) * PROJECTILE_ARROW_LENGTH_SCALE;
  const shaftX1 = headBaseX;
  const shaftY1 = headBaseY;
  const shaftX2 = headBaseX - ux * shaftLength;
  const shaftY2 = headBaseY - uy * shaftLength;

  const impactPhase = Math.max(0, Math.min(1, (eased - 0.82) / 0.18));
  const impactOpacity = impactPhase > 0 ? (1 - impactPhase) * shotFlashOpacity.value : 0;
  const impactRadius = HEX_RADIUS * (0.35 + impactPhase * 1.0);

  return {
    projectileOpacity: 0.35 + shotFlashOpacity.value * 0.65,
    shaftX1,
    shaftY1,
    shaftX2,
    shaftY2,
    headPoints: `${tip.x},${tip.y} ${leftX},${leftY} ${rightX},${rightY}`,
    impactX: end.x,
    impactY: end.y,
    impactOpacity,
    impactRadius,
  };
});

const shotBallOutline = computed(() => {
  const flash = activeShotFlash.value;
  if (!flash) return null;

  const start = { x: flash.x1, y: flash.y1 };
  const control = { x: flash.controlX, y: flash.controlY };
  const end = { x: flash.x2, y: flash.y2 };
  const t = shotFlashProgress.value;
  const eased = 1 - ((1 - t) * (1 - t));
  const point = quadraticBezierPoint(start, control, end, eased);
  const edgeFade = Math.max(0, Math.min(1, t / 0.12, (1 - t) / 0.12));
  const opacity = edgeFade * (0.6 + 0.4 * shotFlashOpacity.value);

  return {
    x: point.x,
    y: point.y,
    radius: BASKETBALL_RADIUS,
    opacity,
    rotationDeg: basketballRotationDegrees(t, flash.distance, 'shot', -1),
  };
});

function stopLiveInteractionHandClock() {
  if (liveInteractionHandRaf.value !== null) {
    cancelAnimationFrame(liveInteractionHandRaf.value);
    liveInteractionHandRaf.value = null;
  }
}

function clearLiveInteractionHands() {
  stopLiveInteractionHandClock();
  liveInteractionHandFlashes.value = [];
}

function startLiveInteractionHandClock() {
  if (props.disableTransitions || liveInteractionHandRaf.value !== null) return;
  const tick = (timestamp) => {
    liveInteractionHandNowMs.value = timestamp;
    const active = liveInteractionHandFlashes.value.filter(
      (flash) => timestamp < flash.startedAtMs + flash.durationMs,
    );
    if (active.length !== liveInteractionHandFlashes.value.length) {
      liveInteractionHandFlashes.value = active;
    }
    if (active.length && !props.disableTransitions) {
      liveInteractionHandRaf.value = requestAnimationFrame(tick);
    } else {
      liveInteractionHandRaf.value = null;
    }
  };
  liveInteractionHandRaf.value = requestAnimationFrame(tick);
}

function triggerLiveInteractionHands(source, entries, actionDurationMs, startDelayMs = 0) {
  if (props.disableTransitions || !Array.isArray(entries) || !entries.length) return;
  const now = performance.now();
  const delayMs = Math.max(0, Number(startDelayMs) || 0);
  const normalizedEntries = entries.filter(
    (entry) => Number.isFinite(Number(entry?.playerId)),
  );
  if (!normalizedEntries.length) return;

  liveInteractionHandNowMs.value = now;
  liveInteractionHandFlashes.value = [
    ...liveInteractionHandFlashes.value.filter((flash) => flash.source !== source),
    {
      key: `${source}-${++liveInteractionHandSerial}`,
      source,
      startedAtMs: now + delayMs,
      durationMs: interactionHandDuration(actionDurationMs),
      entries: normalizedEntries,
    },
  ];
  startLiveInteractionHandClock();
}

// Contextual hands share the exact progress values used by each ball flight.
// As a result, the timer-driven board and deterministic GIF frames render the
// same release/catch poses without serializing any cosmetic-only state.
const activeInteractionHands = computed(() => {
  const interactions = [];
  const addInteraction = (interaction) => {
    if (!Number.isFinite(Number(interaction?.playerId))) return;
    if (!(Number(interaction?.opacity) > 0.01)) return;
    const existingIndex = interactions.findIndex(
      (entry) => Number(entry.playerId) === Number(interaction.playerId),
    );
    if (existingIndex < 0) {
      interactions.push(interaction);
      return;
    }
    // A player can rebound their own miss while the shot flash is fading.
    // Render one readable gesture, preferring whichever is most visible.
    if (Number(interaction.opacity) >= Number(interactions[existingIndex].opacity)) {
      interactions.splice(existingIndex, 1, interaction);
    }
  };

  // Live action durations are distance-gated and can be only a few hundred
  // milliseconds. Keep the cosmetic hand gesture on its own clock so it stays
  // readable without slowing the ball flight or self-play loop.
  if (!props.disableTransitions) {
    const now = Number(liveInteractionHandNowMs.value || performance.now());
    for (const flash of liveInteractionHandFlashes.value) {
      const elapsed = now - Number(flash.startedAtMs);
      if (elapsed < 0) continue;
      const progress = Math.max(0, Math.min(1, elapsed / Number(flash.durationMs || 1)));
      for (const entry of flash.entries) {
        addInteraction({
          ...entry,
          key: `${flash.key}-${entry.phase}-${entry.playerId}`,
          progress,
          opacity: interactionHandOpacity(entry.phase, progress),
        });
      }
    }
    return interactions;
  }

  const pass = activePassFlash.value;
  if (pass) {
    const progress = passFlashProgress.value;
    addInteraction({
      key: `pass-release-${pass.flashKey}`,
      playerId: Number(pass.passerId),
      kind: 'pass-release',
      label: 'Releasing pass',
      progress,
      opacity: interactionHandOpacity('release', progress),
    });
    addInteraction({
      key: `${pass.kind === 'steal' ? 'steal' : 'pass-catch'}-${pass.flashKey}`,
      playerId: Number(pass.receiverId),
      kind: pass.kind === 'steal' ? 'steal' : 'pass-catch',
      label: pass.kind === 'steal' ? 'Stealing pass' : 'Receiving pass',
      progress,
      opacity: interactionHandOpacity('catch', progress),
    });
  }

  const shot = activeShotFlash.value;
  if (shot) {
    const progress = shotFlashProgress.value;
    if (shot.blockerId !== null && shot.blockerId >= 0) {
      addInteraction({
        key: `block-${shot.flashKey}`, playerId: shot.blockerId,
        kind: 'block-swat', label: 'Blocking shot', progress,
        opacity: interactionHandOpacity('release', progress),
      });
    }
    addInteraction({
      key: `shot-release-${shot.flashKey}`,
      playerId: Number(shot.shooterId),
      ...shotReleaseGesture(shot.isDunk, shot.distance),
      progress,
      opacity: interactionHandOpacity('release', progress),
    });
  }

  const rebound = reboundResultOverlay.value;
  if (rebound && showReboundTargetOverlay.value) {
    const progress = reboundProjectileProgress.value;
    addInteraction({
      key: `rebound-catch-${rebound.playerId}`,
      playerId: Number(rebound.playerId),
      kind: 'rebound-catch',
      label: 'Catching rebound',
      progress,
      opacity: interactionHandOpacity('catch', progress),
    });
  }

  return interactions;
});

function interactionHandsForPlayer(player) {
  if (!player) return [];
  const center = getPlayerRenderCenter(player);
  return activeInteractionHands.value
    .filter((interaction) => Number(interaction.playerId) === Number(player.id))
    .map((interaction) => ({
      ...interaction,
      pose: interactionHandPairPose({
        center,
        basket: basketPosition.value,
        kind: interaction.kind,
        playerRadius: HEX_RADIUS,
        progress: interaction.progress,
      }),
    }));
}

function interactionHandPairTransform(handPair) {
  const pose = handPair?.pose;
  if (!pose) return '';
  return `translate(${pose.x} ${pose.y})`;
}

function stopShotFlashClock() {
  if (shotFlashRaf.value !== null) {
    cancelAnimationFrame(shotFlashRaf.value);
    shotFlashRaf.value = null;
  }
}

function startShotFlashClock() {
  stopShotFlashClock();
  const tick = (ts) => {
    shotFlashNowMs.value = ts;
    if (shotFlash.value && !props.disableTransitions) {
      shotFlashRaf.value = requestAnimationFrame(tick);
    } else {
      shotFlashRaf.value = null;
    }
  };
  shotFlashRaf.value = requestAnimationFrame(tick);
}

function clearShotFlash() {
  if (shotFlashTimeout.value) {
    clearTimeout(shotFlashTimeout.value);
    shotFlashTimeout.value = null;
  }
  stopShotFlashClock();
  shotFlash.value = null;
}

function clearShotJump() {
  if (shotJumpTimeout.value) {
    clearTimeout(shotJumpTimeout.value);
    shotJumpTimeout.value = null;
  }
  shotJumpPlayerId.value = null;
  shotJumpIsDunk.value = false;
}

function triggerShotJump(shooterId, isDunk = false) {
  if (shooterId === null || shooterId === undefined) return;
  if (shotJumpTimeout.value) {
    clearTimeout(shotJumpTimeout.value);
    shotJumpTimeout.value = null;
  }
  shotJumpPlayerId.value = shooterId;
  shotJumpIsDunk.value = !!isDunk;
  shotJumpTimeout.value = setTimeout(() => {
    clearShotJump();
  }, SHOOT_JUMP_PERIOD_SECONDS * 1000);
}

function triggerShotFlash(shooterId, start, end, success, isDunk = false, distance = 0, blockerId = null) {
  if (shotFlashTimeout.value) {
    clearTimeout(shotFlashTimeout.value);
    shotFlashTimeout.value = null;
  }

  const startedAtMs = performance.now();
  const timing = actionAnimationTiming('shot', distance, SHOT_FLASH_BASE_DURATION_MS);
  shotFlashNowMs.value = startedAtMs;
  const arc = buildShotArcGeometry(start, end);

  shotFlash.value = {
    flashKey: ++shotFlashSerial,
    startedAtMs,
    shooterId,
    blockerId,
    isDunk,
    x1: start.x,
    y1: start.y,
    x2: end.x,
    y2: end.y,
    controlX: arc.controlX,
    controlY: arc.controlY,
    color: success ? '#22c55e' : '#ef4444',
    path: arc.path,
    durationMs: timing.durationMs,
    distance,
  };
  triggerLiveInteractionHands('shot', [{
    playerId: Number(shooterId),
    ...shotReleaseGesture(isDunk, distance),
    phase: 'release',
  }, ...(blockerId !== null && blockerId >= 0 ? [{
    playerId: blockerId, kind: 'block-swat', label: 'Blocking shot', phase: 'release',
  }] : [])], timing.durationMs);
  if (!props.disableTransitions) {
    startShotFlashClock();
  }

  shotFlashTimeout.value = setTimeout(() => {
    shotFlash.value = null;
    shotFlashTimeout.value = null;
  }, timing.durationMs);
  triggerShotJump(shooterId, isDunk);
  return timing.durationMs;
}

watch(
  currentGameState,
  (state) => {
    if (!state) {
      clearPassFlash();
      clearLiveInteractionHands();
      return;
    }

    const actionResults = state.last_action_results;
    if (!actionResults || typeof actionResults !== 'object') {
      clearPassFlash();
      return;
    }
    const passes = actionResults?.passes && typeof actionResults.passes === 'object'
      ? actionResults.passes
      : {};

    let passAnimation = null;
    for (const [passerId, passResult] of Object.entries(passes)) {
      const targetId = Number(passResult?.target);
      if (passResult && passResult.success && Number.isFinite(targetId)) {
        passAnimation = { passerId: Number(passerId), receiverId: targetId, kind: 'pass' };
        break;
      }
    }

    // If pass was intercepted, animate the ball path to the stealing defender.
    if (!passAnimation) {
      const turnovers = Array.isArray(actionResults?.turnovers)
        ? actionResults.turnovers
        : [];
      const stealTurnover = turnovers.find((turnover) => {
        if (!turnover || typeof turnover !== 'object') return false;
        const reason = String(turnover.reason || '').toLowerCase();
        if (reason !== 'steal') return false;
        return Number.isFinite(Number(turnover.player_id)) && Number.isFinite(Number(turnover.stolen_by));
      });
      if (stealTurnover) {
        passAnimation = {
          passerId: Number(stealTurnover.player_id),
          receiverId: Number(stealTurnover.stolen_by),
          kind: 'steal',
        };
      }
    }

    // Extra fallback: some payloads may encode intercepted passes in the pass record itself.
    if (!passAnimation) {
      for (const [passerId, passResult] of Object.entries(passes)) {
        if (!passResult || typeof passResult !== 'object') continue;
        const turnoverFlag = Boolean(passResult.turnover) || String(passResult.reason || '').toLowerCase() === 'steal';
        const stolenBy = Number(passResult.stolen_by);
        if (turnoverFlag && Number.isFinite(stolenBy)) {
          passAnimation = { passerId: Number(passerId), receiverId: stolenBy, kind: 'steal' };
          break;
        }
      }
    }

    if (!passAnimation) {
      clearPassFlash();
      return;
    }

    const originPositions = actionOriginPositions(state);
    const passerPos = originPositions?.[passAnimation.passerId];
    const receiverPos = originPositions?.[passAnimation.receiverId];
    if (!passerPos || !receiverPos) {
      clearPassFlash();
      return;
    }

    const start = axialToCartesian(passerPos[0], passerPos[1]);
    const end = axialToCartesian(receiverPos[0], receiverPos[1]);
    triggerPassFlash(
      passAnimation.passerId,
      passAnimation.receiverId,
      start,
      end,
      hexDistance(passerPos, receiverPos),
      passAnimation.kind,
    );
  },
  { immediate: true }
);

watch(
  () => props.disableTransitions,
  (disabled) => {
    if (disabled) {
      stopPassFlashClock();
      stopShotFlashClock();
      stopReboundFlashClock();
      clearLiveInteractionHands();
      return;
    }
    if (passFlash.value) {
      startPassFlashClock();
    }
    if (shotFlash.value) {
      startShotFlashClock();
    }
    if (reboundFlash.value) {
      startReboundFlashClock();
    }
    if (liveInteractionHandFlashes.value.length) {
      startLiveInteractionHandClock();
    }
  }
);

watch(
  currentGameState,
  (state) => {
    if (!state) {
      clearShotFlash();
      clearReboundFlash();
      clearShotJump();
      clearShotAttemptBanner();
      lastShotAnimationKey.value = null;
      return;
    }

    // Turnovers do not produce a shot animation, so announce them explicitly.
    // The banner stays visible briefly after the next possession begins.
    const turnoverOrViolationBanner = nonShotOutcomeBannerPayload(state.last_action_results);
    if (turnoverOrViolationBanner) {
      triggerOutcomeBanner(turnoverOrViolationBanner);
    }

    const shots = state.last_action_results?.shots;
    if (!shots || Object.keys(shots).length === 0) {
      const reboundBanner = !turnoverOrViolationBanner && reboundOutcomeBannerPayload(state.last_action_results);
      if (reboundBanner) triggerOutcomeBanner(reboundBanner);
      clearShotFlash();
      clearReboundFlash();
      clearShotJump();
      lastShotAnimationKey.value = null;
      return;
    }

    let shotData = null;
    for (const [shooterId, shotResult] of Object.entries(shots)) {
      if (shotResult) {
        shotData = { shooterId: Number(shooterId), result: shotResult };
        break;
      }
    }

    if (!shotData) {
      clearShotFlash();
      clearReboundFlash();
      clearShotJump();
      return;
    }

    const shooterPos = actionOriginPositions(state)?.[shotData.shooterId];
    const basketPos = state.basket_position;
    if (!shooterPos || !basketPos) {
      clearShotFlash();
      clearReboundFlash();
      clearShotJump();
      lastShotAnimationKey.value = null;
      return;
    }

    const start = axialToCartesian(shooterPos[0], shooterPos[1]);
    const end = axialToCartesian(basketPos[0], basketPos[1]);
    const success = !!shotData.result.success;
    const isThree = Boolean(shotData.result.is_three ?? shotData.result.isThree);
    const isDunk = Boolean(
      shotData.result.is_dunk ?? (hexDistance(shooterPos, basketPos) === 0),
    );

    const shotAnimationKey = [
      Number(state.shot_clock ?? -1),
      Number(shotData.shooterId),
      success ? 1 : 0,
      isThree ? 1 : 0,
      isDunk ? 1 : 0,
      Number(shotData.result?.distance ?? -1),
      Number(shooterPos[0]),
      Number(shooterPos[1]),
      Number(basketPos[0]),
      Number(basketPos[1]),
    ].join('|');
    if (shotAnimationKey === lastShotAnimationKey.value) {
      return;
    }
    lastShotAnimationKey.value = shotAnimationKey;

    triggerShotAttemptBanner(
      shotData.result,
      state.last_action_results,
      getPlayerOwner(state, shotData.shooterId),
      shotOutcomeEventKey(state, shotData.shooterId, shotData.result),
      shotData.shooterId,
    );
    const shotDurationMs = triggerShotFlash(
      shotData.shooterId,
      start,
      end,
      success,
      isDunk,
      hexDistance(shooterPos, basketPos),
      shotData.result?.blocked ? Number(shotData.result.blocker_id) : null,
    );
    if (actionResultsHaveRebound(state.last_action_results)) {
      triggerReboundFlash(state, shotDurationMs * REBOUND_OVERLAY_REVEAL_PROGRESS);
    } else {
      clearReboundFlash();
    }
  },
  { immediate: true }
);

async function downloadBoardAsImage() {
  try {
    const png = await renderStateToPng({ viewportOnly: threeActive.value });
    const link = document.createElement("a");
    link.download = "basketworld-board-" + new Date().toISOString().replace(/[:.]/g, "-") + ".png";
    link.href = png;
    link.click();
  } catch (error) {
    console.error("[GameBoard] Failed to download image:", error);
    alert("Failed to download board image: " + error.message);
  }
}

// PNG downloads and both GIF workflows capture the same live board DOM.
async function captureCurrentBoard(capture, options) {
  if (courtView.value === '3d' && threeError.value) throw new Error(threeError.value);
  let restoreResolution;
  const captureThree = threeActive.value;
  if (captureThree) {
    if (!threeCourtRef.value) throw new Error('3D court is still loading');
    const captureRoot = options.viewportOnly
      ? boardRootRef.value.querySelector('.three-court-viewport') : boardRootRef.value;
    const width = captureRoot.getBoundingClientRect().width;
    restoreResolution = threeCourtRef.value.prepareCapture({
      pixelRatio: options.width ? Number(options.width) / width : (options.scale || 2),
    });
  }
  try {
    const result = await capture(boardRootRef.value, options);
    if (captureThree && !threeActive.value) throw new Error('3D renderer became unavailable during capture');
    return result;
  }
  finally { restoreResolution?.(); }
}
async function renderStateToPng(options = {}) {
  return captureCurrentBoard(captureBoardPng, options);
}
async function renderStateToPngBlob(options = {}) {
  return captureCurrentBoard(captureBoardPngBlob, options);
}

// Expose method to parent component
defineExpose({
  renderStateToPng,
  renderStateToPngBlob,
  isThreeActive: () => threeActive.value,
  getPresentationSnapshot: () => threeCourtRef.value?.snapshot(),
});

onBeforeUnmount(() => {
  closeDownloadMenu();
  clearClickTimeout();
  window.removeEventListener('mousedown', onGlobalMouseDown);
  window.removeEventListener('mousemove', onGlobalMouseMove);
  window.removeEventListener('mouseup', onGlobalMouseUp);
  clearPassFlash();
  clearLiveInteractionHands();
  clearReboundFlash();
  clearShotFlash();
  clearShotJump();
  clearShotAttemptBanner();
  clearPlayCallBadge();
});

</script>

<template>
  <div
    ref="boardRootRef"
    class="game-board-container"
    :class="{
      'no-move-transitions': disableTransitions,
      'minimal-chrome': minimalChrome,
      'multi-possession-board': !!multiPossessionScoreboard,
      'game-clock-board': !!multiPossessionScoreboard?.gameClockMode,
      'three-active': threeActive,
    }"
  >
    <div class="board-toolbar">
      <label v-if="allow3d" class="court-view-picker">Court
        <select v-model="courtView" :disabled="disableTransitions || situationEditing" aria-label="Court view">
          <option value="2d">2D</option><option value="3d">3D</option>
        </select>
      </label>
      <div class="download-menu" ref="downloadMenuRef">
        <button
          class="download-button"
          @click="toggleDownloadMenu"
          :disabled="isDownloadRunning"
          title="Download board"
        >
          📥
        </button>
        <div v-if="showDownloadMenu" class="download-menu-popover">
          <button
            class="download-menu-item"
            @click="handleDownloadChoice('png')"
            :disabled="isDownloadRunning"
          >
            Download PNG
          </button>
          <button
            class="download-menu-item"
            @click="handleDownloadChoice('gif')"
            :disabled="isDownloadRunning"
          >
            Download GIF
          </button>
        </div>
      </div>
      <div v-if="!minimalChrome" class="gameplay-controls-row">
        <button
          class="toggle-btn board-toggle-btn"
          @click="emit('toggle-player-ai')"
        >
          <font-awesome-icon :icon="playerAi ? ['fas','toggle-on'] : ['fas','toggle-off']" />
          <span class="toggle-label">{{ teamNames.player }} AI</span>
        </button>
        <button
          class="toggle-btn board-toggle-btn"
          :disabled="!playerAi"
          @click="emit('toggle-player-deterministic')"
        >
          <font-awesome-icon :icon="playerDeterministic ? ['fas','toggle-on'] : ['fas','toggle-off']" />
          <span class="toggle-label">{{ teamNames.player }} Deterministic</span>
        </button>
        <button
          class="toggle-btn board-toggle-btn"
          @click="emit('toggle-opponent-deterministic')"
        >
          <font-awesome-icon :icon="opponentDeterministic ? ['fas','toggle-on'] : ['fas','toggle-off']" />
          <span class="toggle-label">{{ currentGameState?.league_rosters?.teams ? teamNames.ai : 'Opponent' }} Deterministic</span>
        </button>
        <button
          class="toggle-btn board-toggle-btn"
          :disabled="fastModeLocked"
          :aria-pressed="fastSelfPlayMode"
          title="Run self-play without policy, value, attention, and diagnostic payloads"
          @click="emit('toggle-fast-self-play')"
        >
          <font-awesome-icon :icon="fastSelfPlayMode ? ['fas','toggle-on'] : ['fas','toggle-off']" />
          <span class="toggle-label">{{ fastSelfPlayWarming ? 'Fast Mode (warming)' : 'Self-Play Fast Mode' }}</span>
        </button>
        <button
          class="toggle-btn board-toggle-btn"
          @click="emit('toggle-show-opponent-actions')"
        >
          <font-awesome-icon :icon="showOpponentActions ? ['fas','toggle-on'] : ['fas','toggle-off']" />
          <span class="toggle-label">Show {{ currentGameState?.league_rosters?.teams ? teamNames.ai : 'Opponent' }} Actions</span>
        </button>
        <button
          class="toggle-btn board-toggle-btn"
          @click="emit('toggle-show-ghost-trails')"
        >
          <font-awesome-icon :icon="showGhostTrailsControl ? ['fas','toggle-on'] : ['fas','toggle-off']" />
          <span class="toggle-label">Ghost Trails</span>
        </button>
        <button
          class="toggle-btn board-toggle-btn"
          @click="toggleAllPolicies"
          :aria-pressed="allPoliciesVisible"
          title="Show or hide policy probabilities for all players"
        >
          <font-awesome-icon :icon="allPoliciesVisible ? ['fas','toggle-on'] : ['fas','toggle-off']" />
          <span class="toggle-label">Show Policies</span>
        </button>
        <button
          class="toggle-btn board-toggle-btn"
          @click="showShotPressureRing = !showShotPressureRing"
          :aria-pressed="showShotPressureRing"
          title="Toggle live shot-pressure ring around the ball handler"
        >
          <font-awesome-icon :icon="showShotPressureRing ? ['fas','toggle-on'] : ['fas','toggle-off']" />
          <span class="toggle-label">Shot Pressure</span>
        </button>
        <button
          class="toggle-btn board-toggle-btn"
          @click="showDefenderPressureShake = !showDefenderPressureShake"
          :aria-pressed="showDefenderPressureShake"
          title="Toggle defender turnover-pressure shake animation"
        >
          <font-awesome-icon :icon="showDefenderPressureShake ? ['fas','toggle-on'] : ['fas','toggle-off']" />
          <span class="toggle-label">Defender Motion</span>
        </button>
        <button
          class="toggle-btn board-toggle-btn"
          @click="showPassRays = !showPassRays"
          :aria-pressed="passRaysVisible"
          :disabled="hidePassRays"
          title="Show or hide pass-success rays from the ball handler"
        >
          <font-awesome-icon :icon="passRaysVisible ? ['fas','toggle-on'] : ['fas','toggle-off']" />
          <span class="toggle-label">Pass Rays</span>
        </button>
        <div class="board-music-control" title="BasketWorld background music">
          <button
            class="toggle-btn board-toggle-btn board-music-toggle"
            type="button"
            :aria-pressed="musicEnabled"
            :aria-label="musicEnabled ? 'Mute background music' : 'Play background music'"
            @click="emit('toggle-music')"
          >
            <span aria-hidden="true">{{ musicEnabled ? '🔊' : '🔇' }}</span>
            <span class="toggle-label">Music</span>
          </button>
          <input
            class="board-music-volume"
            type="range"
            min="0"
            max="1"
            step="0.01"
            :value="musicVolume"
            :disabled="!musicEnabled"
            aria-label="Background music volume"
            @input="emit('update-music-volume', Number($event.target.value))"
          />
        </div>
      </div>
    </div>
    <slot name="situation" />
    <p v-if="threeError && courtView === '3d'" class="three-court-notice" role="status">{{ threeError }} Showing 2D. Select 2D to export or reload to retry graphics.</p>
    <p v-else-if="courtView === '3d' && !threeActive" class="three-court-notice">This analysis or placement tool uses the 2D court. Your 3D view returns when you leave it.</p>
    <ThreeCourt v-if="allow3d && threeLoaded && !threeError" v-show="threeActive"
      ref="threeCourtRef" :history="gameHistory" :active="threeActive" :paused="animationPaused"
      :duration="animationDuration" :capture-mode="disableTransitions" :capture-progress="captureProgress" :capture-time-ms="captureTimeMs"
      :names="playerDisplayNames" :numbers="playerJerseyNumbers" :active-player-id="activePlayerId"
      :skill-metadata="episodeSkillMetadata"
      :policy-labels="threePolicyLabels"
      :situation-editing="situationEditing" :situation-selected="situationSelected"
      :playback-running="playbackRunning"
      @place="emit('situation-place', $event)"
      @select="onThreePlayerSelect" @error="handleThreeError" />
    <svg v-show="!threeActive" class="board-svg" :viewBox="viewBox" preserveAspectRatio="xMidYMid meet" ref="svgRef">
      <defs>
        <g id="basketball-glyph">
          <circle r="1" class="basketball-glyph-fill" />
          <path d="M -1 0 L 1 0" class="basketball-glyph-seam" />
          <path d="M -0.48 -0.85 Q 0 -0.18 0.48 -0.85" class="basketball-glyph-seam" />
          <path d="M -0.48 0.85 Q 0 0.18 0.48 0.85" class="basketball-glyph-seam" />
        </g>
        <marker
          id="arrowhead-offense"
          viewBox="0 0 10 10"
          refX="9"
          refY="5"
          markerWidth="5"
          markerHeight="5"
          orient="auto"
        >
          <path d="M 0 0 L 10 5 L 0 10 z" fill="#007bff" />
        </marker>
        <marker
          id="arrowhead-defense"
          viewBox="0 0 10 10"
          refX="9"
          refY="5"
          markerWidth="5"
          markerHeight="5"
          orient="auto"
        >
          <path d="M 0 0 L 10 5 L 0 10 z" fill="#dc3545" />
        </marker>
        <linearGradient id="shot-volume-gradient" x1="0%" y1="0%" x2="100%" y2="0%">
          <stop offset="0%" stop-color="rgba(15,23,42,0.85)" />
          <stop offset="100%" stop-color="rgba(251,146,60,0.95)" />
        </linearGradient>
        <mask
          v-if="courtBackdropRect"
          id="court-gap-mask"
          maskUnits="userSpaceOnUse"
          maskContentUnits="userSpaceOnUse"
        >
          <rect
            :x="courtBackdropRect.x"
            :y="courtBackdropRect.y"
            :width="courtBackdropRect.width"
            :height="courtBackdropRect.height"
            fill="white"
          />
          <polygon
            v-for="hex in courtHexPolygons"
            :key="`court-gap-mask-${hex.key}`"
            :points="hex.points"
            fill="black"
            stroke="black"
            stroke-width="2"
          />
        </mask>
      </defs>
      <g :transform="boardTransform">
        <rect
          v-if="courtBackdropRect"
          :x="courtBackdropRect.x"
          :y="courtBackdropRect.y"
          :width="courtBackdropRect.width"
          :height="courtBackdropRect.height"
          class="court-gap-fill"
          mask="url(#court-gap-mask)"
        />

        <!-- Draw qualified (blue) and unqualified (dark) court hexes -->
        <polygon
          v-for="hex in courtHexPolygons"
          :key="hex.key"
          :points="hex.points"
          :class="[
            'court-hex',
            threePointQualifiedSet.has(`${hex.q},${hex.r}`) ? 'qualified' : 'unqualified',
          ]"
        />
        <text
          v-if="props.showCoordinates"
          v-for="hex in courtHexPolygons"
          :key="`coord-${hex.key}`"
          :x="hex.x"
          :y="hex.y + HEX_RADIUS * 0.58"
          dy="0"
          text-anchor="middle"
          class="court-coordinate-label"
        >
          {{ `${hex.q},${hex.r}` }}
        </text>

        <!-- Offensive Lane (painted area) -->
        <polygon
          v-for="hex in offensiveLaneHexes"
          :key="hex.key"
          :points="[...Array(6)].map((_, i) => {
            const angle_deg = 60 * i + 30;
            const angle_rad = Math.PI / 180 * angle_deg;
            const xPoint = hex.x + HEX_RADIUS * Math.cos(angle_rad);
            const yPoint = hex.y + HEX_RADIUS * Math.sin(angle_rad);
            return `${xPoint},${yPoint}`;
          }).join(' ')"
          class="offensive-lane"
        />

        <rect
          v-if="courtBackdropRect"
          :x="courtBackdropRect.x"
          :y="courtBackdropRect.y"
          :width="courtBackdropRect.width"
          :height="courtBackdropRect.height"
          class="court-gap-boundary"
        />

        <!-- 3PT line outline -->
        <path
          v-if="threePointArcPath"
          :d="threePointArcPath"
          class="three-point-arc"
        />
        <path
          v-if="clearanceRequiredBannerVisible && clearanceArcPath"
          :d="clearanceArcPath"
          class="clearance-arc-flash"
        />

        <!-- Court reference labels -->
        <text
          v-if="!minimalChrome && currentGameState && courtLayout.length"
          :x="basketMarkerPosition.x"
          :y="basketMarkerPosition.y"
          dy=".35em"
          text-anchor="middle"
          class="court-marker basket-marker"
        >
          B
        </text>
        <text
          v-if="!minimalChrome && currentGameState && courtLayout.length"
          :x="halfcourtMarkerPosition.x"
          :y="halfcourtMarkerPosition.y"
          dy=".35em"
          text-anchor="middle"
          class="court-marker halfcourt-marker"
        >
          H
        </text>
        <text
          v-if="!minimalChrome && currentGameState && courtLayout.length"
          :x="rightSidelineMarkerPosition.x"
          :y="rightSidelineMarkerPosition.y"
          dy=".35em"
          text-anchor="middle"
          class="court-marker sideline-marker"
        >
          R
        </text>
        <text
          v-if="!minimalChrome && currentGameState && courtLayout.length"
          :x="leftSidelineMarkerPosition.x"
          :y="leftSidelineMarkerPosition.y"
          dy=".35em"
          text-anchor="middle"
          class="court-marker sideline-marker"
        >
          L
        </text>

        <!-- Draw the basket -->
        <circle :cx="basketPosition.x" :cy="basketPosition.y" :r="HEX_RADIUS * 0.8" class="basket-rim" />

        <!-- Aggregated Playbook overlay -->
        <g v-if="hasPlaybookOverlay" class="playbook-overlay">
          <polygon
            v-for="pt in playbookShotOverlayPoints"
            :key="`playbook-shot-${pt.key}`"
            :points="hexPointsFor(pt.x, pt.y, HEX_RADIUS)"
            :fill="volumeFillFor(pt.attempts, playbookMaxShotAttempts, 0.48)"
            :stroke="volumeStrokeFor(pt.attempts, playbookMaxShotAttempts, 0.72)"
            stroke-width="1.1"
            class="playbook-shot-heat-hex"
          />
          <text
            v-for="pt in playbookShotOverlayPoints"
            :key="`playbook-shot-label-${pt.key}`"
            :x="pt.x"
            :y="pt.y"
            text-anchor="middle"
            dominant-baseline="middle"
            class="playbook-shot-count-text"
          >
            {{ pt.attempts }}
          </text>
          <line
            v-for="segment in playbookPlayerPathSegments"
            :key="segment.key"
            :x1="segment.x1"
            :y1="segment.y1"
            :x2="segment.x2"
            :y2="segment.y2"
            :stroke="segment.color"
            :stroke-width="segment.strokeWidth"
            :opacity="segment.opacity"
            class="playbook-player-segment"
          />
          <line
            v-for="segment in playbookBallPathSegments"
            :key="segment.key"
            :x1="segment.x1"
            :y1="segment.y1"
            :x2="segment.x2"
            :y2="segment.y2"
            :stroke="ballColor"
            :stroke-width="segment.strokeWidth"
            :opacity="segment.opacity"
            class="playbook-ball-segment"
          />
          <g
            v-for="segment in playbookPassPathSegments"
            :key="segment.key"
            class="playbook-pass-segment"
            :style="{ opacity: segment.opacity }"
          >
            <polygon
              :points="segment.startPoints"
              :fill="segment.passerColor"
              class="playbook-pass-origin-head"
            />
            <line
              :x1="segment.receiveBarX1"
              :y1="segment.receiveBarY1"
              :x2="segment.receiveBarX2"
              :y2="segment.receiveBarY2"
              :stroke="segment.receiverColor"
              :stroke-width="segment.receiveBarStrokeWidth"
              class="playbook-pass-receive-bar"
            />
          </g>
          <g
            v-for="marker in playbookStartMarkers"
            :key="marker.key"
            class="playbook-start-marker"
          >
            <circle
              :cx="marker.x"
              :cy="marker.y"
              :r="HEX_RADIUS * 0.46"
              :stroke="marker.color"
              class="playbook-start-shell"
            />
            <circle
              v-if="marker.hasBall"
              :cx="marker.x"
              :cy="marker.y"
              :r="HEX_RADIUS * 0.62"
              class="playbook-start-ball-ring"
            />
            <text
              :x="marker.x"
              :y="marker.y"
              dy=".32em"
              text-anchor="middle"
              class="playbook-start-label"
            >
              {{ marker.label }}
            </text>
          </g>
        </g>

        <!-- Draw Ghost Trails -->
        <g 
          v-if="showPlayers && showGhostTrails"
          v-for="(gameState, step) in gameHistory" 
          :key="`step-${step}`" 
          :style="{ opacity: 0.1 + (0.2 * step / (gameHistory.length - 1)) }"
        >
          <g v-for="player in getRenderablePlayers(gameState)" :key="player.id">
            <circle 
              v-if="step < gameHistory.length - 1"
              :cx="player.x" 
              :cy="player.y" 
              :r="HEX_RADIUS * 0.8" 
              :class="playerTeamClass(player)"
              class="ghost"
            />
            <text 
              v-if="step < gameHistory.length - 1"
              :x="player.x" 
              :y="player.y" 
              dy=".3em" 
              text-anchor="middle" 
              class="player-text ghost-text"
            >
              {{ getPlayerJerseyNumber(player.id) }}
            </text>
          </g>
        </g>
        
        <!-- Draw Transition Arrows -->
        <g v-if="showPlayers && showGhostTrails" v-for="move in playerTransitions" :key="move.key" :style="{ opacity: move.opacity }">
          <line
            :x1="move.startX"
            :y1="move.startY"
            :x2="move.endX"
            :y2="move.endY"
            :stroke="move.arrowTone === 'user' ? '#007bff' : '#dc3545'"
            stroke-width="3"
            :marker-end="move.arrowTone === 'user' ? 'url(#arrowhead-offense)' : 'url(#arrowhead-defense)'"
          />
        </g>

        <!-- Pass target preview (selected receiver) -->
        <g v-if="passTargetPreview && showPlayers && passRaysVisible" class="pass-preview-group">
          <line
            :x1="passTargetPreview.start.x"
            :y1="passTargetPreview.start.y"
            :x2="passTargetPreview.end.x"
            :y2="passTargetPreview.end.y"
            class="pass-preview-line"
          />
        </g>

        <!-- The inbounder waits outside the baseline until the inbound pass is
             released.  Legal re-entry cells appear after a successful pass. -->
        <g v-if="(inboundMarker || legalInboundEntryMarkers.length) && showPlayers" class="inbound-context-layer">
          <template v-if="inboundMarker">
            <circle
              :cx="inboundMarker.x"
              :cy="inboundMarker.y"
              :r="HEX_RADIUS * 0.72"
              class="inbound-baseline-marker"
            />
            <text
              :x="inboundMarker.x"
              :y="inboundMarker.y - HEX_RADIUS * 0.95"
              text-anchor="middle"
              class="inbound-label"
            >INBOUND</text>
          </template>
          <polygon
            v-for="marker in legalInboundEntryMarkers"
            :key="`legal-entry-${marker.key}`"
            :points="hexPointsFor(marker.x, marker.y, HEX_RADIUS * 0.82)"
            class="legal-inbound-entry"
          />
        </g>

        <!-- The protected disk moves with the sampled check location. During
             setup both teams must leave it; during pickup only defenders must
             stay outside until the ball is collected. -->
        <g
          v-if="checkClearanceMarkers.length && showPlayers"
          class="check-clearance-layer"
          aria-label="Check-clearance area"
        >
          <polygon
            v-for="hex in checkClearanceMarkers"
            :key="`check-clearance-${hex.key}`"
            :points="hexPointsFor(hex.x, hex.y, HEX_RADIUS * 0.92)"
            class="check-clearance-cell"
          />
        </g>

        <!-- A check ball is loose at the sampled location until the first
             offensive player enters it. -->
        <g v-if="checkBallMarker && showPlayers" class="check-ball-marker" aria-label="Check ball">
          <use
            href="#basketball-glyph"
            :transform="`translate(${checkBallMarker.x} ${checkBallMarker.y}) scale(${BASKETBALL_RADIUS})`"
            class="check-ball-glyph"
          />
          <circle
            :cx="checkBallMarker.x"
            :cy="checkBallMarker.y"
            :r="HEX_RADIUS * 0.47"
            class="check-ball-pulse"
          />
          <text
            :x="checkBallMarker.x"
            :y="checkBallMarker.y - HEX_RADIUS * 0.62"
            text-anchor="middle"
            class="inbound-label"
          >{{ currentGameState?.game_phase === 'check_setup' ? 'SETUP' : 'CHECK' }}</text>
          <text
            v-if="checkClearanceMarkers.length"
            :x="checkBallMarker.x"
            :y="checkBallMarker.y + HEX_RADIUS * 0.72"
            text-anchor="middle"
            class="check-clearance-label"
          >CLEAR {{ currentGameState?.check_clearance }}</text>
        </g>

        <!-- Draw the current players on top -->
        <g v-if="currentGameState && showPlayers">
        <g
          v-for="player in sortedPlayers"
          :key="player.id"
          :class="[
            'player-group',
            { 'block-jump': !disableTransitions && activeInteractionHands.some((hand) => hand.playerId === player.id && hand.kind === 'block-swat') },
            { 'shoot-jump': shotJumpPlayerId === player.id && draggedPlayerId !== player.id },
            { 'shoot-jump-dunk': shotJumpPlayerId === player.id && shotJumpIsDunk && draggedPlayerId !== player.id },
            {
              'defender-pressure-shake':
                showDefenderPressureShake
                && !player.isOffense
                && !player.hasBall
                && draggedPlayerId !== player.id
                && shotJumpPlayerId !== player.id
                && shotInFlightPlayerId !== player.id
                && getDefenderTurnoverPressure(player.id) > DEFENDER_PRESSURE_SHAKE_EPS,
            },
          ]"
          :style="{
            ...(player.hasBall && draggedPlayerId !== player.id ? {
              '--dribble-amp': `${DRIBBLE_AMPLITUDE_PX}px`,
              '--dribble-period': `${DRIBBLE_PERIOD_SECONDS}s`,
              '--dribble-delay': dribbleDelay(player.id)
            } : {}),
            ...(shotJumpPlayerId === player.id && draggedPlayerId !== player.id ? {
              '--jump-amp': `${shotJumpIsDunk ? SHOOT_DUNK_AMPLITUDE_PX : SHOOT_JUMP_AMPLITUDE_PX}px`,
              '--jump-period': `${SHOOT_JUMP_PERIOD_SECONDS}s`,
              '--jump-scale-peak': `${shotJumpIsDunk ? SHOOT_DUNK_SCALE : SHOOT_JUMP_SCALE}`
            } : {}),
            ...(
              showDefenderPressureShake
              && !player.isOffense
              && !player.hasBall
              && draggedPlayerId !== player.id
              && shotJumpPlayerId !== player.id
              && shotInFlightPlayerId !== player.id
                ? getDefenderPressureShakeStyle(player.id)
                : {}
            ),
          }"
        >
            <!-- If dragging this player, show it at dragged pos, otherwise at hex pos -->
            <circle
              v-if="ballHandlerShotPressureRing && ballHandlerShotPressureRing.playerId === player.id"
              :cx="draggedPlayerId === player.id ? draggedPlayerPos.x : player.x"
              :cy="draggedPlayerId === player.id ? draggedPlayerPos.y : player.y"
              :r="ballHandlerShotPressureRing.radius"
              :class="[
                'shot-pressure-ring',
                {
                  'shot-pressure-ring-pulse': ballHandlerShotPressureRing.pulseEnabled && !disableTransitions,
                },
              ]"
              :stroke="ballHandlerShotPressureRing.color"
              :stroke-opacity="ballHandlerShotPressureRing.opacity"
              :stroke-width="ballHandlerShotPressureRing.strokeWidth"
              :style="{
                pointerEvents: 'none',
                '--ring-pulse-duration': `${ballHandlerShotPressureRing.pulseDurationSec.toFixed(2)}s`,
                '--ring-pulse-scale': `${ballHandlerShotPressureRing.pulseScale.toFixed(3)}`,
              }"
            >
              <title>{{ formatShotPressureRingTitle(ballHandlerShotPressureRing) }}</title>
            </circle>
            <circle
              v-if="isLocalReboundContestEligiblePlayer(player.id) && draggedPlayerId !== player.id"
              :cx="player.x"
              :cy="player.y"
              :r="HEX_RADIUS * 0.98"
              class="rebound-contest-eligible-ring"
              style="pointer-events: none;"
            >
              <title>Eligible for local rebound contest softmax</title>
            </circle>
            <circle 
              :cx="draggedPlayerId === player.id ? draggedPlayerPos.x : player.x" 
              :cy="draggedPlayerId === player.id ? draggedPlayerPos.y : player.y" 
              :r="HEX_RADIUS * 0.8" 
              :class="[
                playerTeamClass(player),
                { 'dragging': draggedPlayerId === player.id },
                { 'pass-target-preview': passTargetPreview && passTargetPreview.receiverId === player.id },
                { 'playable-active-player': minimalChrome && player.id === activePlayerId },
              ]"
              @mousedown="onMouseDown($event, player)"
              @click="onPlayerClick($event, player)"
              @dblclick.stop="onPlayerDoubleClick($event, player)"
              :style="playerCircleStyle(player)"
            >
              <title v-if="formatPlayerTooltipTitle(player.id)">
                {{ formatPlayerTooltipTitle(player.id) }}
              </title>
            </circle>
            <circle
              v-if="player.isOffense && !player.owner"
              :cx="draggedPlayerId === player.id ? draggedPlayerPos.x : player.x"
              :cy="draggedPlayerId === player.id ? draggedPlayerPos.y : player.y"
              :r="HEX_RADIUS * 0.67"
              class="player-offense-core"
              style="pointer-events: none;"
            />
            <!-- Keep the uniform paths in each player instance instead of a
                 styled <use>. Board capture inlines computed SVG styles, and
                 shared <defs> cannot resolve a different team color per use. -->
            <g
              :transform="`${playerLabelTransform(player)} scale(${PLAYER_UNIFORM_RADIUS})`"
              class="player-uniform-glyph"
              :style="{ '--player-uniform-color': playerUniformColor(player) }"
              aria-hidden="true"
            >
              <path
                d="M -0.30 -0.76 L -0.56 -0.62 C -0.43 -0.47 -0.45 -0.30 -0.68 -0.18 L -0.866 -0.08 L -0.866 0.18 L -0.68 0.22 L 0.68 0.22 L 0.866 0.18 L 0.866 -0.08 L 0.68 -0.18 C 0.45 -0.30 0.43 -0.47 0.56 -0.62 L 0.30 -0.76 C 0.25 -0.55 0.14 -0.44 0 -0.44 C -0.14 -0.44 -0.25 -0.55 -0.30 -0.76 Z"
                class="player-uniform-piece"
              />
              <path
                d="M -0.27 -0.71 C -0.23 -0.51 -0.13 -0.41 0 -0.41 C 0.13 -0.41 0.23 -0.51 0.27 -0.71"
                class="player-uniform-detail"
              />
              <path
                d="M -0.866 0.24 L 0.866 0.24 C 0.88 0.35 0.84 0.48 0.74 0.57 L 0.10 0.94 L 0 0.56 L -0.10 0.94 L -0.74 0.57 C -0.84 0.48 -0.88 0.35 -0.866 0.24 Z"
                class="player-uniform-piece"
              />
              <path d="M 0 0.25 L 0 0.56" class="player-uniform-detail" />
            </g>
            <!-- Contextual hands appear only while this player is
                 releasing or catching the animated basketball. Keeping the
                 paths in the player group makes shot-jump transforms carry
                 the hands with the shooter and keeps SVG/GIF capture alike. -->
            <g
              v-for="handPair in interactionHandsForPlayer(player)"
              :key="handPair.key"
              :class="['interaction-hand-pair', `interaction-hands-${handPair.kind}`]"
              :transform="interactionHandPairTransform(handPair)"
              :opacity="handPair.opacity"
              :style="{ '--interaction-hand-cuff': playerUniformColor(player) }"
              aria-hidden="true"
            >
              <g
                v-if="handPair.pose.showLeft"
                class="interaction-hand interaction-hand-left"
                :transform="`translate(${-handPair.pose.sideOffset} ${handPair.pose.verticalOffset}) rotate(${handPair.pose.leftBaseAngleDeg - handPair.pose.jazzAngleDeg}) scale(${-handPair.pose.handScale} ${handPair.pose.handScale})`"
              >
                <path
                  d="M -0.66 -0.36 L -0.20 -0.36 L -0.20 0.36 L -0.66 0.36 Z"
                  class="interaction-hand-cuff"
                />
                <path
                  d="M -0.36 -0.36 C -0.22 -0.48 -0.04 -0.61 0.25 -0.91 C 0.36 -1.03 0.55 -0.98 0.60 -0.84 C 0.64 -0.73 0.58 -0.62 0.47 -0.49 L 0.32 -0.31 L 0.88 -0.59 C 1.03 -0.66 1.18 -0.59 1.22 -0.45 C 1.26 -0.32 1.17 -0.20 1.02 -0.16 L 0.52 -0.04 L 1.13 -0.10 C 1.28 -0.11 1.39 0 1.39 0.14 C 1.39 0.29 1.27 0.38 1.13 0.36 L 0.52 0.28 L 1.02 0.38 C 1.17 0.41 1.24 0.55 1.20 0.68 C 1.15 0.82 0.99 0.86 0.86 0.80 L 0.37 0.58 L 0.69 0.78 C 0.81 0.86 0.83 1.01 0.75 1.12 C 0.66 1.24 0.50 1.23 0.39 1.13 L -0.02 0.72 C -0.18 0.57 -0.30 0.42 -0.36 0.27 Z"
                  class="interaction-hand-silhouette"
                />
                <path
                  d="M 0.12 -0.25 C 0.27 -0.13 0.34 0.03 0.32 0.22 M 0.12 0.38 C 0.25 0.43 0.35 0.51 0.43 0.63"
                  class="interaction-hand-detail"
                />
              </g>
              <g
                v-if="handPair.pose.showRight"
                class="interaction-hand interaction-hand-right"
                :transform="`translate(${handPair.pose.sideOffset} ${handPair.pose.verticalOffset}) rotate(${handPair.pose.rightBaseAngleDeg + handPair.pose.jazzAngleDeg}) scale(${handPair.pose.handScale})`"
              >
                <path
                  d="M -0.66 -0.36 L -0.20 -0.36 L -0.20 0.36 L -0.66 0.36 Z"
                  class="interaction-hand-cuff"
                />
                <path
                  d="M -0.36 -0.36 C -0.22 -0.48 -0.04 -0.61 0.25 -0.91 C 0.36 -1.03 0.55 -0.98 0.60 -0.84 C 0.64 -0.73 0.58 -0.62 0.47 -0.49 L 0.32 -0.31 L 0.88 -0.59 C 1.03 -0.66 1.18 -0.59 1.22 -0.45 C 1.26 -0.32 1.17 -0.20 1.02 -0.16 L 0.52 -0.04 L 1.13 -0.10 C 1.28 -0.11 1.39 0 1.39 0.14 C 1.39 0.29 1.27 0.38 1.13 0.36 L 0.52 0.28 L 1.02 0.38 C 1.17 0.41 1.24 0.55 1.20 0.68 C 1.15 0.82 0.99 0.86 0.86 0.80 L 0.37 0.58 L 0.69 0.78 C 0.81 0.86 0.83 1.01 0.75 1.12 C 0.66 1.24 0.50 1.23 0.39 1.13 L -0.02 0.72 C -0.18 0.57 -0.30 0.42 -0.36 0.27 Z"
                  class="interaction-hand-silhouette"
                />
                <path
                  d="M 0.12 -0.25 C 0.27 -0.13 0.34 0.03 0.32 0.22 M 0.12 0.38 C 0.25 0.43 0.35 0.51 0.43 0.63"
                  class="interaction-hand-detail"
                />
              </g>
            </g>
            <text 
              v-if="getPlayerDisplayName(player.id)"
              :transform="playerLabelTransform(player)"
              x="0"
              y="0"
              :dy="minimalChrome ? '-0.85em' : '-0.55em'"
              text-anchor="middle"
              class="player-name-text"
              style="pointer-events: none;"
            >{{ getPlayerDisplayName(player.id).split(/\s+/).at(-1) }}</text>
            <text
              v-if="minimalChrome"
              :x="(draggedPlayerId === player.id ? draggedPlayerPos.x : player.x) - (HEX_RADIUS * 0.6)"
              :y="draggedPlayerId === player.id ? draggedPlayerPos.y : player.y"
              dy="0.3em"
              text-anchor="middle"
              class="player-index-text"
              style="pointer-events: none;"
            >
              {{ player.id }}
            </text>
            <text 
              :transform="playerLabelTransform(player)"
              x="0" 
              y="0" 
              :dy="getPlayerDisplayName(player.id) ? (minimalChrome ? '0.48em' : '0.58em') : '0.3em'"
              text-anchor="middle" 
              :class="[
                'player-text',
                { 'active-player-text': player.id === activePlayerId },
              ]"
              style="pointer-events: none;" 
            >{{ getPlayerJerseyNumber(player.id) }}</text>
            <g
              v-if="playerSkillGauges(player).length && draggedPlayerId !== player.id"
              :transform="playerSkillGaugeTransform(player)"
              class="player-skill-gauges"
              aria-hidden="true"
            >
              <g
                v-for="(gauge, gaugeIndex) in playerSkillGauges(player)"
                :key="`${player.id}-skill-gauge-${gauge.key}`"
                :transform="`translate(${(gaugeIndex - ((playerSkillGauges(player).length - 1) / 2)) * HEX_RADIUS * playerSkillGaugeSpacing(player)} 0)`"
              >
                <rect
                  :x="-HEX_RADIUS * 0.085"
                  :y="-HEX_RADIUS * 0.18"
                  :width="HEX_RADIUS * 0.17"
                  :height="HEX_RADIUS * 0.30"
                  rx="1"
                  class="player-skill-gauge-track"
                />
                <rect
                  :x="-HEX_RADIUS * 0.085"
                  :y="HEX_RADIUS * (0.12 - (0.30 * gauge.value))"
                  :width="HEX_RADIUS * 0.17"
                  :height="HEX_RADIUS * 0.30 * gauge.value"
                  rx="1"
                  class="player-skill-gauge-fill"
                />
                <text
                  x="0"
                  :y="HEX_RADIUS * 0.27"
                  text-anchor="middle"
                  class="player-skill-gauge-label"
                >{{ gauge.label }}</text>
                <title>{{ `${gauge.key}: ${(gauge.value * 100).toFixed(0)}% gauge` }}</title>
              </g>
            </g>
            <text
              v-if="props.showReboundSkills && reboundSkillLabel(player.id) && draggedPlayerId !== player.id"
              :x="player.x"
              :y="player.y"
              dy="2.35em"
              text-anchor="middle"
              class="rebound-skill-text"
            >
              {{ reboundSkillLabel(player.id) }}
            </text>
            <!-- NOOP probability label (index 0) for the player -->
            <text
              v-if="isPolicyVisible(player.id) && getPolicyProbsForPlayer(player.id) && getPolicyProbsForPlayer(player.id)[0] !== undefined && draggedPlayerId !== player.id"
              :x="player.x"
              :y="player.y"
              dy="1.2em"
              text-anchor="middle"
              class="noop-prob-text"
              :opacity="probToAlpha(getPolicyProbsForPlayer(player.id)[0])"
            >
              {{ Number(getPolicyProbsForPlayer(player.id)[0]).toFixed(2) }}
            </text>
            <!-- Display policy attempt probability for ball handler -->
            <text 
              v-if="player.hasBall && isPolicyVisible(player.id) && ballHandlerShotProb !== null && draggedPlayerId !== player.id && showValueAnnotations"
              :x="player.x" 
              :y="player.y" 
              dy="0.4em" 
              dx="3.4em"
              text-anchor="middle" 
              class="shot-prob-text"
            >
              {{ ballHandlerShotProb.toFixed(2) }}
            </text>
            <!-- Display conditional make percentage for ball handler -->
            <text 
              v-if="player.hasBall && isPolicyVisible(player.id) && ballHandlerMakeProb !== null && draggedPlayerId !== player.id && showValueAnnotations"
              :x="player.x" 
              :y="player.y" 
              dy="-0.4em" 
              dx="3.4em"
              text-anchor="middle" 
              class="shot-prob-text"
            >
              {{ Math.round(ballHandlerMakeProb * 100) }}%
            </text>
            <!-- Ball handler indicator / turnover pressure meter -->
            <g
              v-if="player.hasBall && !activePassFlash && !activeShotFlash && shotJumpPlayerId !== player.id && shotInFlightPlayerId !== player.id"
              class="ball-indicator-wrap"
              style="pointer-events: none;"
            >
              <template v-if="minimalChrome">
                <path
                  :d="getBallPressureSeamPath(player)"
                  class="ball-pressure-meter-seam"
                />
                <path
                  :d="getBallPressureMeterPath(player)"
                  class="ball-pressure-meter-track"
                />
                <path
                  :d="getBallPressureMeterPath(player)"
                  class="ball-pressure-meter-fill"
                  :style="getBallPressureMeterStyle()"
                />
                <text
                  :x="getPlayerRenderCenter(player).x + (HEX_RADIUS * 1.02)"
                  :y="getPlayerRenderCenter(player).y + (HEX_RADIUS * 0.02)"
                  text-anchor="start"
                  dominant-baseline="middle"
                  class="ball-pressure-meter-label"
                  :style="{ fill: ballHandlerTurnoverPressureMeter.color }"
                >
                  {{ formatBallPressureMeterLabel() }}
                </text>
                <title>{{ ballHandlerTurnoverPressureMeter.title }}</title>
              </template>
              <circle
                v-else
                :cx="draggedPlayerId === player.id ? draggedPlayerPos.x : player.x"
                :cy="draggedPlayerId === player.id ? draggedPlayerPos.y : player.y"
                :r="HEX_RADIUS * 0.9"
                class="ball-indicator"
              />
              <g
                :transform="`translate(${(draggedPlayerId === player.id ? draggedPlayerPos.x : player.x) + heldBallHorizontalOffset} ${(draggedPlayerId === player.id ? draggedPlayerPos.y : player.y) + (HEX_RADIUS * 0.57)})`"
              >
                <g
                  :class="{
                    'held-basketball-bounce':
                      !props.placementMode
                      && draggedPlayerId !== player.id
                      && shotJumpPlayerId !== player.id
                      && shotInFlightPlayerId !== player.id,
                  }"
                >
                  <use
                    href="#basketball-glyph"
                    :transform="`scale(${BASKETBALL_RADIUS})`"
                    class="held-basketball"
                  />
                </g>
              </g>
            </g>
            <!-- Action indicator (move arrow or pass hand) using native SVG -->
            <g 
              v-if="draggedPlayerId !== player.id && getActionIndicator(player.id, player.x, player.y, player.hasBall)"
              class="action-indicator"
              :transform="`translate(${getActionIndicator(player.id, player.x, player.y, player.hasBall).x}, ${getActionIndicator(player.id, player.x, player.y, player.hasBall).y})`"
            >
              <!-- Move arrow icon (location-arrow style) -->
              <g 
                v-if="getActionIndicator(player.id, player.x, player.y, player.hasBall).type === 'move'"
                :transform="`rotate(${getActionIndicator(player.id, player.x, player.y, player.hasBall).rotation})`"
              >
                <path 
                  d="M0,-7 L5,5 L0,2 L-5,5 Z" 
                  :class="['action-arrow', player.isOffense ? 'offense' : 'defense']"
                />
              </g>
              <!-- Pass indicator (hand-pointer style arrow) -->
              <g 
                v-if="getActionIndicator(player.id, player.x, player.y, player.hasBall).type === 'pass'"
                :transform="`rotate(${getActionIndicator(player.id, player.x, player.y, player.hasBall).rotation})`"
              >
                <path 
                  d="M0,-7 L4,3 L1,1 L1,7 L-1,7 L-1,1 L-4,3 Z" 
                  class="action-pass"
                />
              </g>
            </g>
          </g>
        </g>
        
        <!-- Shot count annotations (from evaluation) -->
        <g :class="['shot-count-layer', { clickable: shotCellsClickable }]" v-if="hasShotCounts">
        <text
          v-if="shotChartLabel"
          :x="shotChartTitlePos.x"
          :y="shotChartTitlePos.y"
          text-anchor="end"
          class="shot-chart-title"
        >
          {{ shotChartLabel }}
        </text>
        <polygon
          v-for="pt in shotOverlayPoints"
          :key="`shot-poly-${pt.key}`"
          :points="hexPointsFor(pt.x, pt.y, HEX_RADIUS)"
          :fill="volumeFill(pt.attempts)"
            :stroke="volumeStroke(pt.attempts)"
            stroke-width="1.4"
            :class="['shot-count-cell', { clickable: shotCellsClickable }]"
            @click="handleShotCellClick(pt.key, $event)"
          >
            <title>{{ shotCellsClickable ? `Show rebound destinations for ${pt.key}` : `${pt.key}: ${pt.attempts} attempts` }}</title>
          </polygon>
          <text
            v-if="!shotChartCountOnly"
            v-for="pt in shotOverlayPoints"
            :key="`shot-${pt.key}`"
            :x="pt.x"
            :y="pt.y - HEX_RADIUS * 0.05"
            text-anchor="middle"
            class="shot-count-text"
          >
            {{ pt.attempts > 0 ? Math.round((pt.makes / pt.attempts) * 100) : 0 }}%
          </text>
         <text
            v-for="pt in shotOverlayPoints"
            :key="`shot-atts-${pt.key}`"
            :x="pt.x"
            :y="pt.y + (shotChartCountOnly ? HEX_RADIUS * 0.12 : HEX_RADIUS * 0.55)"
            text-anchor="middle"
            :class="['shot-count-attempts', { clickable: shotCellsClickable }]"
            @click="handleShotCellClick(pt.key, $event)"
          >
            {{ pt.attempts }}
          </text>
        </g>

        <!-- Hypothetical current-holder shot path used by rebound preview. -->
        <g v-if="reboundPreviewShotTrajectory" class="rebound-preview-shot-layer">
          <path
            :d="reboundPreviewShotTrajectory.path"
            class="rebound-preview-shot-trajectory"
          />
          <circle
            :cx="reboundPreviewShotTrajectory.start.x"
            :cy="reboundPreviewShotTrajectory.start.y"
            :r="HEX_RADIUS * 0.18"
            class="rebound-preview-shot-origin"
          />
        </g>

        <!-- Rebound target probabilities (read-only preview for the current ball holder or terminal miss) -->
        <g class="rebound-target-layer" v-if="hasReboundTargetOverlay">
          <text
            v-if="reboundOverlayTitle"
            :x="shotChartTitlePos.x"
            :y="shotChartTitlePos.y"
            text-anchor="end"
            class="rebound-target-title"
          >
            {{ reboundOverlayTitle }}
          </text>
          <text
            v-if="reboundOverlaySummary"
            :x="shotChartTitlePos.x"
            :y="shotChartTitlePos.y + HEX_RADIUS * 0.72"
            text-anchor="end"
            class="rebound-target-summary"
          >
            {{ reboundOverlaySummary }}
          </text>
          <polygon
            v-for="pt in reboundTargetOverlayPoints"
            :key="`rebound-target-poly-${pt.key}`"
            :points="hexPointsFor(pt.x, pt.y, HEX_RADIUS)"
            :fill="reboundTargetFill(pt)"
            :stroke="reboundTargetStroke(pt)"
            :stroke-width="reboundTargetStrokeWidth(pt)"
            :class="['rebound-target-cell', { sampled: pt.key === sampledReboundTargetKey }]"
          />
          <g v-if="sampledReboundTargetPoint" class="rebound-target-marker">
            <text
              :x="sampledReboundTargetPoint.x"
              :y="sampledReboundTargetPoint.y + HEX_RADIUS * 0.55"
              text-anchor="middle"
              class="rebound-target-marker-label"
            >T</text>
          </g>
          <text
            v-for="pt in reboundTargetLabelPoints"
            :key="`rebound-target-label-${pt.key}`"
            :x="pt.x"
            :y="pt.y - HEX_RADIUS * 0.26"
            text-anchor="middle"
            class="rebound-target-text"
          >
            <tspan :x="pt.x" dy="0">{{ reboundTargetPctLabel(pt) }}</tspan>
            <tspan v-if="reboundTargetCountLabel(pt)" :x="pt.x" dy="0.95em">{{ reboundTargetCountLabel(pt) }}</tspan>
            <tspan v-if="reboundTargetReboundRateLabel(pt)" :x="pt.x" dy="0.95em">{{ reboundTargetReboundRateLabel(pt) }}</tspan>
          </text>
        </g>

        <!-- Selected rebound source shot cells -->
        <g class="selected-shot-source-layer" v-if="selectedShotCellPoints.length > 0">
          <polygon
            v-for="pt in selectedShotCellPoints"
            :key="`selected-shot-source-${pt.key}`"
            :points="hexPointsFor(pt.x, pt.y, HEX_RADIUS * 1.02)"
            class="selected-shot-source-cell"
          />
        </g>

        <!-- Sampled rebound result: shot-style ball flight and final winner marker. -->
        <g class="rebound-result-layer" v-if="reboundResultOverlay && showReboundTargetOverlay">
          <path
            :d="reboundResultOverlay.path"
            :stroke="reboundResultOverlay.color"
            class="shot-flash-line rebound-flight-lane"
            fill="none"
            :opacity="reboundProjectile?.laneOpacity ?? 0.4"
            :style="{ filter: `drop-shadow(0 0 10px ${reboundResultOverlay.color})` }"
          />
          <line
            v-if="reboundProjectile"
            :x1="reboundProjectile.shaftX1"
            :y1="reboundProjectile.shaftY1"
            :x2="reboundProjectile.shaftX2"
            :y2="reboundProjectile.shaftY2"
            class="shot-projectile-shaft rebound-projectile-shaft"
            :stroke="reboundResultOverlay.color"
            :opacity="reboundProjectile.projectileOpacity"
          />
          <polygon
            v-if="reboundProjectile"
            :points="reboundProjectile.headPoints"
            class="shot-projectile-head rebound-projectile-head"
            :fill="reboundResultOverlay.color"
            :opacity="reboundProjectile.projectileOpacity"
          />
          <circle
            v-if="reboundProjectile && reboundProjectile.impactOpacity > 0.01"
            :cx="reboundProjectile.impactX"
            :cy="reboundProjectile.impactY"
            :r="reboundProjectile.impactRadius"
            class="shot-projectile-impact rebound-projectile-impact"
            :stroke="reboundResultOverlay.color"
            :opacity="reboundProjectile.impactOpacity"
          />
          <use
            v-if="reboundBallOutline"
            href="#basketball-glyph"
            :transform="`translate(${reboundBallOutline.x} ${reboundBallOutline.y}) rotate(${reboundBallOutline.rotationDeg}) scale(${reboundBallOutline.radius})`"
            class="flight-basketball rebound-flight-basketball"
            :opacity="reboundBallOutline.opacity"
          />
          <g :transform="`translate(${reboundResultOverlay.end.x}, ${reboundResultOverlay.end.y})`">
            <title>Sampled rebound winner P{{ reboundResultOverlay.playerId }}</title>
            <circle
              :r="HEX_RADIUS * 0.96"
              class="rebound-winner-ring"
            />
            <use
              href="#basketball-glyph"
              :transform="`translate(${HEX_RADIUS * 0.6} ${-HEX_RADIUS * 0.6}) scale(${BASKETBALL_RADIUS})`"
              class="rebound-winner-ball"
            />
            <text
              :x="HEX_RADIUS * 1.1"
              :y="-HEX_RADIUS * 0.78"
              text-anchor="start"
              dominant-baseline="middle"
              class="rebound-winner-label"
            >REB</text>
          </g>
        </g>
        
        <!-- Draw Pass Rays (ball handler to teammates with pass success probabilities) - drawn after players for visibility -->
        <g v-if="showPlayers && passRaysVisible" v-for="ray in passRays" :key="`pass-ray-${ray.teammateId}`" class="pass-ray-group">
          <line
            :x1="ray.x1"
            :y1="ray.y1"
            :x2="ray.x2"
            :y2="ray.y2"
            class="pass-ray"
            :opacity="ray.passSuccessOpacity"
          />
          <text
            v-if="!minimalChrome"
            :x="ray.midX"
            :y="ray.midY"
            text-anchor="middle"
            dominant-baseline="middle"
            class="steal-prob-label"
            :opacity="ray.passSuccessOpacity"
          >
            {{ ray.passSuccessLabel }}
          </text>
        </g>

        <!-- Flash effect for completed passes -->
        <g v-if="activePassFlash && showPlayers" :key="`pass-flash-${activePassFlash.flashKey}`" class="pass-flash-group">
          <template v-if="normalizedPassAnimationStyle === 'projectile' && passProjectile">
            <line
              :x1="activePassFlash.x1"
              :y1="activePassFlash.y1"
              :x2="activePassFlash.x2"
              :y2="activePassFlash.y2"
              class="pass-projectile-lane"
              :opacity="passProjectile.laneOpacity"
            />
            <line
              :x1="passProjectile.shaftX1"
              :y1="passProjectile.shaftY1"
              :x2="passProjectile.shaftX2"
              :y2="passProjectile.shaftY2"
              class="pass-projectile-shaft"
              :opacity="passProjectile.projectileOpacity"
            />
            <polygon
              :points="passProjectile.headPoints"
              class="pass-projectile-head"
              :opacity="passProjectile.projectileOpacity"
            />
            <circle
              v-if="passProjectile.impactOpacity > 0.01"
              :cx="passProjectile.impactX"
              :cy="passProjectile.impactY"
              :r="passProjectile.impactRadius"
              class="pass-projectile-impact"
              :opacity="passProjectile.impactOpacity"
            />
          </template>
          <use
            v-if="passBallOutline"
            href="#basketball-glyph"
            :transform="`translate(${passBallOutline.x} ${passBallOutline.y}) rotate(${passBallOutline.rotationDeg}) scale(${passBallOutline.radius})`"
            class="flight-basketball pass-flight-basketball"
            :opacity="passBallOutline.opacity"
          />
          <line
            v-if="normalizedPassAnimationStyle !== 'projectile' || !passProjectile"
            :x1="activePassFlash.x1"
            :y1="activePassFlash.y1"
            :x2="activePassFlash.x2"
            :y2="activePassFlash.y2"
            :stroke="ballColor"
            class="pass-flash-line"
            :opacity="passFlashOpacity"
          />
          <text
            :x="activePassFlash.labelX"
            :y="activePassFlash.labelY"
            text-anchor="middle"
            dominant-baseline="middle"
            :fill="ballColor"
            class="pass-flash-text"
            :opacity="passFlashOpacity"
          >
            {{ getOutcomePlayerLabel(activePassFlash.passerId) }} -> {{ getOutcomePlayerLabel(activePassFlash.receiverId) }}
          </text>
        </g>

        <!-- Flash effect for shot attempts -->
        <g v-if="activeShotFlash && showPlayers" :key="`shot-flash-${activeShotFlash.flashKey}`" class="shot-flash-group">
          <path
            :d="activeShotFlash.path"
            :stroke="activeShotFlash.color"
            class="shot-flash-line"
            fill="none"
            :opacity="shotLaneOpacity"
            :style="{ filter: `drop-shadow(0 0 10px ${activeShotFlash.color})` }"
          />
          <line
            v-if="shotProjectile"
            :x1="shotProjectile.shaftX1"
            :y1="shotProjectile.shaftY1"
            :x2="shotProjectile.shaftX2"
            :y2="shotProjectile.shaftY2"
            class="shot-projectile-shaft"
            :stroke="activeShotFlash.color"
            :opacity="shotProjectile.projectileOpacity"
          />
          <polygon
            v-if="shotProjectile"
            :points="shotProjectile.headPoints"
            class="shot-projectile-head"
            :fill="activeShotFlash.color"
            :opacity="shotProjectile.projectileOpacity"
          />
          <use
            v-if="shotBallOutline"
            href="#basketball-glyph"
            :transform="`translate(${shotBallOutline.x} ${shotBallOutline.y}) rotate(${shotBallOutline.rotationDeg}) scale(${shotBallOutline.radius})`"
            class="flight-basketball shot-flight-basketball"
            :opacity="shotBallOutline.opacity"
          />
          <circle
            v-if="shotProjectile && shotProjectile.impactOpacity > 0.01"
            :cx="shotProjectile.impactX"
            :cy="shotProjectile.impactY"
            :r="shotProjectile.impactRadius"
            class="shot-projectile-impact"
            :stroke="activeShotFlash.color"
            :opacity="shotProjectile.impactOpacity"
          />
        </g>
        
        <!-- Draw Policy Suggestions -->
        <g v-if="policySuggestions.length > 0">
          <text 
            v-for="sugg in policySuggestions"
            :key="sugg.key"
            :x="sugg.x"
            :y="sugg.y"
            text-anchor="middle"
            class="policy-suggestion-text"
          >
            <tspan
              v-if="sugg.moveProb !== null && sugg.moveProb !== undefined"
              :x="sugg.x"
              dy="-0.4em"
              :opacity="sugg.moveOpacity"
            >
              {{ Number(sugg.moveProb).toFixed(3) }}
            </tspan>
            <tspan
              v-if="sugg.passProb !== null && sugg.passProb !== undefined"
              :x="sugg.x"
              :dy="sugg.moveProb !== null && sugg.moveProb !== undefined ? '1.4em' : '0'"
              class="policy-pass-prob"
              :opacity="sugg.passOpacity"
            >
              {{ Number(sugg.passProb).toFixed(3) }}
            </tspan>
          </text>
        </g>

        <!-- Draw Episode Outcome Indicators -->
        <g v-if="episodeOutcome" class="outcome-overlay">
            <!-- Basket Fill for Shots -->
            <circle v-if="episodeOutcome.type === 'MADE_SHOT'" :cx="basketPosition.x" :cy="basketPosition.y" :r="HEX_RADIUS" class="basket-fill-made" />
            <circle v-if="episodeOutcome.type === 'MISSED_SHOT'" :cx="basketPosition.x" :cy="basketPosition.y" :r="HEX_RADIUS" class="basket-fill-missed" />

            <!-- Turnover 'X' -->
            <text
              v-if="episodeOutcome.type === 'TURNOVER' && episodeOutcome.x !== undefined && episodeOutcome.y !== undefined"
              :x="episodeOutcome.x"
              :y="episodeOutcome.y"
              class="turnover-x"
            >X</text>
            
            <!-- Defensive Violation indicator -->
            <text v-if="episodeOutcome.type === 'DEFENSIVE_VIOLATION' && episodeOutcome.x" :x="episodeOutcome.x" :y="episodeOutcome.y" class="violation-marker defensive">!</text>

            <!-- Offensive Violation indicator -->
            <text v-if="episodeOutcome.type === 'OFFENSIVE_VIOLATION' && episodeOutcome.x" :x="episodeOutcome.x" :y="episodeOutcome.y" class="violation-marker offensive">!</text>
        </g>

        <!-- State-value overlay -->
        <g v-if="!minimalChrome && (blueStateValue !== null || redStateValue !== null) && showValueAnnotations" class="state-value-overlay">
          <rect
            :x="stateValueAnchor.x"
            :y="stateValueAnchor.y"
            :width="stateValueBoxWidth"
            :height="stateValueBoxHeight"
            rx="12"
            ry="12"
          />
          <text
            :x="stateValueAnchor.x + stateValueBoxWidth / 2"
            :y="stateValueAnchor.y + stateValueBoxHeight / 2 - (redStateValue !== null ? HEX_RADIUS * 0.35 : 0)"
            text-anchor="middle"
            dominant-baseline="middle"
            class="state-value-text state-value-text-blue"
          >
            V<tspan baseline-shift="-35%" font-size="65%">PL</tspan>
            {{ blueStateValue !== null ? blueStateValue.toFixed(2) : '—' }}
          </text>
          <text
            v-if="redStateValue !== null"
            :x="stateValueAnchor.x + stateValueBoxWidth / 2"
            :y="stateValueAnchor.y + stateValueBoxHeight / 2 + HEX_RADIUS * 0.45"
            text-anchor="middle"
            dominant-baseline="middle"
            class="state-value-text state-value-text-red"
          >
            V<tspan baseline-shift="-35%" font-size="65%">AI</tspan>
            {{ redStateValue.toFixed(2) }}
          </text>
        </g>
      </g>

      <!-- Outcome Text (drawn outside the transformed group to keep it upright) -->
      <g v-if="episodeOutcome && showEpisodeOutcome" class="outcome-text-group">
          <text
            v-if="episodeOutcome.type === 'END_GAME'"
            :x="courtCenter.x"
            :y="courtCenter.y"
            class="outcome-text end-game"
          >
            <tspan :x="courtCenter.x" dy="-0.55em">End Game</tspan>
            <tspan :x="courtCenter.x" dy="1.25em" class="end-game-result">{{ endGameResultText }}</tspan>
          </text>
          <text v-if="episodeOutcome.type === 'MADE_SHOT'" x="50%" y="15%" class="outcome-text made">
              <tspan class="player-outcome-text" x="50%" dy="-1.2em">{{ getOutcomePlayerLabel(episodeOutcome.playerId) }}</tspan>
              <tspan x="50%" dy="1.2em">{{ episodeOutcome.isDunk ? 'Made Dunk!' : (episodeOutcome.isThree ? 'Made 3!' : 'Made 2!') }}</tspan>
          </text>
          <text v-if="episodeOutcome.type === 'MISSED_SHOT'" x="50%" y="15%" class="outcome-text missed">
              <tspan class="player-outcome-text" x="50%" dy="-1.2em">{{ getOutcomePlayerLabel(episodeOutcome.playerId) }}</tspan>
              <tspan x="50%" dy="1.2em">{{ episodeOutcome.isDunk ? 'Missed Dunk!' : (episodeOutcome.isThree ? 'Missed 3!' : 'Missed 2!') }}</tspan>
          </text>
          <text v-if="episodeOutcome.type === 'DEFENSIVE_REBOUND'" x="50%" y="15%" class="outcome-text missed long-outcome-text">
              <tspan class="player-outcome-text" x="50%" dy="-1.2em">{{ getOutcomePlayerLabel(episodeOutcome.playerId) }}</tspan>
              <tspan x="50%" dy="1.2em">Defensive rebound</tspan>
          </text>
          <text v-if="episodeOutcome.type === 'TURNOVER'" x="50%" y="15%" class="outcome-text turnover long-outcome-text">
              <tspan v-if="hasOutcomePlayer(episodeOutcome.playerId)" class="player-outcome-text" x="50%" dy="-1.2em">
                {{ getOutcomePlayerLabel(episodeOutcome.playerId) }}
              </tspan>
              <tspan x="50%" :dy="hasOutcomePlayer(episodeOutcome.playerId) ? '1.2em' : '0'">{{ getTurnoverOutcomeText(episodeOutcome) }}</tspan>
          </text>
          <text v-if="episodeOutcome.type === 'SHOT_CLOCK_VIOLATION'" x="50%" y="15%" class="outcome-text turnover long-outcome-text">SHOT CLOCK!</text>
          <text v-if="episodeOutcome.type === 'DEFENSIVE_VIOLATION'" x="50%" y="15%" class="outcome-text violation long-outcome-text">
              <tspan class="player-outcome-text" x="50%" dy="-1.2em">{{ getOutcomePlayerLabel(episodeOutcome.playerId) }}</tspan>
              <tspan x="50%" dy="1.2em">Violation - Defense!</tspan>
          </text>
          <text v-if="episodeOutcome.type === 'OFFENSIVE_VIOLATION'" x="50%" y="15%" class="outcome-text violation-offense long-outcome-text">
              <tspan class="player-outcome-text" x="50%" dy="-1.2em">{{ getOutcomePlayerLabel(episodeOutcome.playerId) }}</tspan>
              <tspan x="50%" dy="1.2em">Violation - Offense!</tspan>
          </text>
      </g>

      <!-- In-canvas shot legend -->
      <g v-if="shotLegendConfig" class="legend-overlay">
        <rect
          :x="shotLegendConfig.x"
          :y="shotLegendConfig.y"
          :width="shotLegendConfig.width"
          :height="shotLegendConfig.height"
          class="legend-bg"
          rx="10"
          ry="10"
        />
        <text
          :x="shotLegendConfig.x + shotLegendConfig.width / 2"
          :y="shotLegendConfig.y + shotLegendConfig.height * 0.32"
          text-anchor="middle"
          class="legend-label-text"
        >
          Volume
        </text>
        <rect
          :x="shotLegendConfig.x + shotLegendConfig.width * 0.08"
          :y="shotLegendConfig.y + shotLegendConfig.height * 0.48"
          :width="shotLegendConfig.width * 0.84"
          :height="shotLegendConfig.height * 0.32"
          fill="url(#shot-volume-gradient)"
          class="legend-gradient-rect"
          rx="6"
          ry="6"
        />
        <text
          :x="shotLegendConfig.x + shotLegendConfig.width * 0.08"
          :y="shotLegendConfig.y + shotLegendConfig.height * 0.75"
          text-anchor="start"
          class="legend-scale-text"
        >
          0
        </text>
        <text
          :x="shotLegendConfig.x + shotLegendConfig.width * 0.92"
          :y="shotLegendConfig.y + shotLegendConfig.height * 0.75"
          text-anchor="end"
          class="legend-scale-text"
        >
          {{ maxShotAttempts }}
        </text>
      </g>

    </svg>
    <div v-if="multiPossessionScoreboard && !threeActive" class="board-scoreboard-row">
      <span class="board-brand-logo-frame">
        <img
          :src="basketworldLogo"
          class="board-brand-logo"
          alt="BasketWorld logo"
        />
      </span>
      <section
        class="game-scoreboard"
        aria-label="Game scoreboard"
      >
      <div
        class="score-side score-side-you"
        :class="{
          'has-possession': multiPossessionScoreboard.userHasPossession,
          'score-celebration': scoreboardScoreCelebration?.team === 'user',
        }"
      >
        <span
          class="score-possession-light"
          :class="{ lit: multiPossessionScoreboard.userHasPossession }"
          :title="multiPossessionScoreboard.userHasPossession ? `${teamNames.player.trim().split(/\s+/).at(-1)} has possession` : `${teamNames.player.trim().split(/\s+/).at(-1)} is defending`"
          aria-hidden="true"
        ></span>
        <div class="score-side-main">
          <span class="score-team">{{ teamNames.player.trim().split(/\s+/).at(-1) }}</span>
          <span class="score-digits">{{ multiPossessionScoreboard.userScore }}</span>
          <span class="score-lane-meter" :title="multiPossessionScoreboard.userLane.title">
            <span
              v-for="light in multiPossessionScoreboard.userLane.lights"
              :key="light.key"
              class="score-lane-light"
              :class="{ lit: light.lit, violation: light.violation }"
            ></span>
          </span>
        </div>
      </div>
      <div class="score-center">
        <div class="score-clock-readouts">
          <span class="score-clock-readout">
            <template v-if="multiPossessionScoreboard.gameClockMode">
              <span class="score-period-label">{{ multiPossessionScoreboard.periodLabel }}</span>
              <span class="game-clock-digits">{{ multiPossessionScoreboard.gameClock }}</span>
              <span class="game-clock-status" :class="{ running: multiPossessionScoreboard.clockRunning }">
                {{ multiPossessionScoreboard.clockRunning ? 'Running' : 'Stopped' }}
              </span>
            </template>
            <template v-else>
              <span class="score-period-label">Shot Clock</span>
              <span class="clock-digits">{{ displayedShotClockValue }}</span>
            </template>
          </span>
          <span v-if="multiPossessionScoreboard.gameClockMode" class="shot-clock-secondary">
            <span class="score-period-label">Shot</span>
            <span class="shot-clock-secondary-digits">{{ displayedShotClockValue }}</span>
          </span>
          <span
            v-if="multiPossessionScoreboard.inboundActive"
            class="inbound-clock-readout"
            :title="`Inbound count: ${multiPossessionScoreboard.inboundStepsRemaining} of ${multiPossessionScoreboard.inboundDeadlineSteps} steps remaining`"
            aria-live="polite"
          >
            <span class="score-period-label">Inbound</span>
            <span class="inbound-clock-digits">{{ multiPossessionScoreboard.inboundStepsRemaining }}</span>
          </span>
          <span
            v-if="multiPossessionScoreboard.checkSetupActive"
            class="inbound-clock-readout check-clock-readout"
            :title="`Setup count: ${multiPossessionScoreboard.checkSetupStepsRemaining} of ${multiPossessionScoreboard.checkSetupSteps} steps remaining`"
            aria-live="polite"
          >
            <span class="score-period-label">Setup</span>
            <span class="inbound-clock-digits check-clock-digits">{{ multiPossessionScoreboard.checkSetupStepsRemaining }}</span>
          </span>
          <span
            v-if="multiPossessionScoreboard.checkActive"
            class="inbound-clock-readout check-clock-readout"
            :title="`Check count: ${multiPossessionScoreboard.checkStepsRemaining} of ${multiPossessionScoreboard.checkDeadlineSteps} steps remaining`"
            aria-live="polite"
          >
            <span class="score-period-label">Check</span>
            <span class="inbound-clock-digits check-clock-digits">{{ multiPossessionScoreboard.checkStepsRemaining }}</span>
          </span>
        </div>
        <span class="score-possession-count">
          <template v-if="multiPossessionScoreboard.gameClockMode">
            {{ multiPossessionScoreboard.periodLabel }} · game clock
          </template>
          <template v-else-if="multiPossessionScoreboard.inOvertime">
            OT {{ multiPossessionScoreboard.overtimeRound }}/{{ multiPossessionScoreboard.overtimeRoundCap }}
            · {{ multiPossessionScoreboard.overtimePossessionsCompleted }}/2 possessions
          </template>
          <template v-else>
            {{ teamNames.player.trim().split(/\s+/).at(-1) }} {{ multiPossessionScoreboard.userCompletedPossessions }}/{{ multiPossessionScoreboard.possessionLimit }}
            · {{ teamNames.ai.trim().split(/\s+/).at(-1) }} {{ multiPossessionScoreboard.aiCompletedPossessions }}/{{ multiPossessionScoreboard.possessionLimit }} possessions
          </template>
        </span>
      </div>
      <div
        class="score-side score-side-ai"
        :class="{
          'has-possession': multiPossessionScoreboard.aiHasPossession,
          'score-celebration': scoreboardScoreCelebration?.team === 'ai',
        }"
      >
        <div class="score-side-main">
          <span class="score-team">{{ teamNames.ai.trim().split(/\s+/).at(-1) }}</span>
          <span class="score-digits">{{ multiPossessionScoreboard.aiScore }}</span>
          <span class="score-lane-meter" :title="multiPossessionScoreboard.aiLane.title">
            <span
              v-for="light in multiPossessionScoreboard.aiLane.lights"
              :key="light.key"
              class="score-lane-light"
              :class="{ lit: light.lit, violation: light.violation }"
            ></span>
          </span>
        </div>
        <span
          class="score-possession-light"
          :class="{ lit: multiPossessionScoreboard.aiHasPossession }"
          :title="multiPossessionScoreboard.aiHasPossession ? `${teamNames.ai.trim().split(/\s+/).at(-1)} has possession` : `${teamNames.ai.trim().split(/\s+/).at(-1)} is defending`"
          aria-hidden="true"
        ></span>
      </div>
      </section>
    </div>
    <div v-if="!threeActive && (multiPossessionScoreboard || fastSelfPlayWarming || playCallBadge)" class="board-banner-area">
      <div
        v-if="fastSelfPlayWarming"
        class="fast-mode-warming-banner"
        role="status"
        aria-live="polite"
      >
        Fast Mode Warming Up
      </div>
      <div
        v-else-if="checkSetupBannerVisible"
        class="clearance-required-banner"
        role="status"
        aria-live="polite"
      >
        Check Setup
      </div>
      <div
        v-else-if="clearanceRequiredBannerVisible"
        class="clearance-required-banner"
        role="status"
        aria-live="polite"
      >
        {{ currentGameState?.team_clearance_required ? 'Team Clearance Required' : 'Clearance Required' }}
      </div>
      <div
        v-if="visibleShotAttemptBanner"
        :key="visibleShotAttemptBanner.key ?? `${visibleShotAttemptBanner.text}-${visibleShotAttemptBanner.made}`"
        class="shot-attempt-banner"
        :class="{
          made: visibleShotAttemptBanner.made,
          missed: !visibleShotAttemptBanner.made,
          steal: visibleShotAttemptBanner.kind === 'steal',
          turnover: visibleShotAttemptBanner.kind === 'turnover',
          violation: visibleShotAttemptBanner.kind === 'violation',
        }"
        role="status"
        aria-live="polite"
      >
        <span>{{ visibleShotAttemptBanner.text }}</span>
        <span v-if="visibleShotAttemptBanner.reboundText" class="shot-attempt-rebound">
          {{ visibleShotAttemptBanner.reboundText }}
        </span>
      </div>
      <div
        v-else-if="playCallBadge"
        :key="playCallBadge.key"
        class="play-call-banner"
        :class="playCallBadge.team"
        role="status"
        aria-live="polite"
      >
        <span class="play-call-team">{{ playCallBadge.teamLabel }}</span>
        <span>{{ playCallBadge.name }}</span>
      </div>
    </div>
    <div class="shot-clock-wrapper" v-if="!hideClockOverlays && !hasShotCounts && !multiPossessionScoreboard">
      <div v-if="!minimalChrome && currentGameState && laneStepIndicatorStacks.length" class="lane-step-clock-indicators">
        <div
          v-for="stack in laneStepIndicatorStacks"
          :key="`clock-${stack.key}`"
          class="lane-step-clock-stack"
          :title="`${stack.label} lane steps: ${stack.steps}/${stack.maxSteps}`"
        >
          <span class="lane-step-clock-label" :style="{ color: stack.color }">{{ stack.shortLabel }}</span>
          <span class="lane-step-clock-lights">
            <span
              v-for="light in stack.lights"
              :key="`clock-${light.key}`"
              class="lane-step-clock-light"
              :class="{ lit: light.lit, violation: light.violation }"
              :style="{ '--lane-color': light.color }"
            ></span>
          </span>
        </div>
      </div>
      <div class="shot-clock-readout">
        <div class="shot-clock-overlay">
          {{ displayedShotClockValue }}
        </div>
      </div>
      <div v-if="allowShotClockAdjustment" class="shot-clock-controls">
        <button
          class="shot-clock-button"
          :disabled="!canIncrementShotClock"
          @click="adjustShotClock(1)"
          aria-label="Increase shot clock"
        >
          ▲
        </button>
        <button
          class="shot-clock-button"
          :disabled="!canDecrementShotClock"
          @click="adjustShotClock(-1)"
          aria-label="Decrease shot clock"
        >
          ▼
        </button>
      </div>
    </div>
  </div>
</template>

<style scoped>
.game-board-container {
  position: relative; /* Needed for overlay positioning */
  flex: 1; /* Allow this component to grow and fill available space */
  min-width: 400px; /* Ensure it doesn't get too small */
  width: 100%;
  margin: 0; /* Remove auto margin which conflicts with flexbox */
  border-radius: 8px;
  overflow: visible; /* Allow the shot clock to be positioned outside */
  background: radial-gradient(circle at 30% 50%, #0f172a, #01010a 70%);
  border: 1px solid rgba(148, 163, 184, 0.35);
  box-shadow: 0 20px 45px rgba(2, 6, 23, 0.65);
}

.game-board-container.minimal-chrome {
  border: none;
  box-shadow: none;
}

.game-board-container.multi-possession-board {
  display: flex;
  flex-direction: column;
  align-items: stretch;
  container-type: inline-size;
}

.game-board-container.three-active {
  display: flex;
  flex-direction: column;
}

.shot-clock-overlay {
  position: relative;
  font-family: 'DSEG7 Classic', sans-serif;
  font-size: 4.1rem;
  color: #ff4d4d; /* Bright red for the LED color */
  background-color: #1a1a1a; /* Dark background for contrast */
  padding: 2px 8px;
  border-radius: 5px;
  border: 1px solid #333;
  text-shadow: 0 0 5px #ff4d4d, 0 0 10px #ff4d4d; /* Glowing effect */
  pointer-events: none; /* Make it non-interactive */
  z-index: 10; /* Ensure it's above the SVG */
}

.shot-clock-readout {
  display: flex;
  flex-direction: column;
  align-items: center;
}

.game-scoreboard {
  position: absolute;
  top: 0.5rem;
  left: 50%;
  z-index: 11;
  transform: translateX(-50%);
  display: inline-flex;
  align-items: stretch;
  /* Scale with this board, not the window or the root font size. At 640px
     this is 16px; the floor keeps compact-board controls legible. */
  font-size: max(12px, 2.5cqw);
  gap: 0.5em;
  min-width: 18.75em;
  padding: 0.35em 0.65em;
  white-space: nowrap;
  border: 1px solid #333;
  border-radius: 8px;
  background: rgba(26, 26, 26, 0.96);
  box-shadow: 0 10px 20px rgba(2, 6, 23, 0.55);
  font-variant-numeric: tabular-nums;
  pointer-events: none;
}

.score-side.score-celebration {
  opacity: 1;
  animation: scoreboard-score-border-pulse 0.62s ease-in-out infinite alternate;
}

/* Keep the compact brand and scoreboard in one header row. This replaces the
   large page-level game header so the court can begin much higher on screen. */
.board-scoreboard-row {
  position: relative;
  align-self: center;
  order: -2;
  display: flex;
  align-items: center;
  justify-content: center;
  font-size: max(12px, 2.5cqw);
  min-height: 7.8em;
  gap: 0.65rem;
  max-width: calc(100% - 1rem);
  margin: 0.15rem 0 0.2rem;
}

.board-brand-logo-frame {
  width: 5.8em;
  height: 5.8em;
  flex: 0 0 auto;
  border-radius: 12px;
  overflow: hidden;
  box-shadow: 0 5px 16px rgba(56, 189, 248, 0.32);
}

.board-brand-logo {
  display: block;
  width: 100%;
  height: 100%;
  object-fit: cover;
}

.multi-possession-board .game-scoreboard {
  position: relative;
  top: auto;
  left: auto;
  align-self: auto;
  margin: 0;
  transform: none;
}

.board-banner-area {
  /* Always reserve both slots, including the rebound subtitle. Banners may
     appear, expire or coexist without moving the court (or GIF frame bounds). */
  order: -1;
  flex: 0 0 auto;
  display: grid;
  grid-template-rows: 1.7rem 2.9rem;
  gap: 0.3rem;
  padding: 0.15rem 0 0.3rem;
  place-items: center;
  pointer-events: none;
}

.shot-attempt-banner {
  position: relative;
  z-index: 13;
  align-self: center;
  grid-row: 2;
  min-width: 10.5rem;
  margin: 0;
  padding: 0.34rem 1rem;
  border: 1px solid currentColor;
  border-radius: 6px;
  background: rgba(15, 23, 42, 0.98);
  box-shadow: 0 0 10px currentColor;
  color: #f8fafc;
  font-size: 0.9rem;
  font-weight: 800;
  letter-spacing: 0.08em;
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 0.28rem;
  line-height: 1;
  text-align: center;
  text-transform: uppercase;
  animation: shot-attempt-banner-enter 0.16s ease-out both;
  pointer-events: none;
}

.play-call-banner {
  position: relative;
  z-index: 13;
  align-self: center;
  grid-row: 2;
  min-width: 11.5rem;
  margin: 0;
  padding: 0.3rem 1rem 0.36rem;
  border: 1px solid currentColor;
  border-radius: 999px;
  background: rgba(15, 23, 42, 0.97);
  box-shadow: 0 0 12px rgba(251, 191, 36, 0.62);
  color: #fbbf24;
  display: flex;
  align-items: baseline;
  justify-content: center;
  gap: 0.55rem;
  font-size: 0.84rem;
  font-weight: 800;
  letter-spacing: 0.06em;
  line-height: 1;
  text-align: center;
  text-transform: uppercase;
  animation: shot-attempt-banner-enter 0.16s ease-out both;
  pointer-events: none;
}

.play-call-banner.player {
  color: #60a5fa;
  box-shadow: 0 0 12px rgba(96, 165, 250, 0.62);
}

.play-call-banner.ai {
  color: #fb7185;
  box-shadow: 0 0 12px rgba(251, 113, 133, 0.62);
}

.play-call-team {
  color: rgba(226, 232, 240, 0.78);
  font-size: 0.65rem;
  letter-spacing: 0.11em;
}

.clearance-required-banner {
  position: relative;
  z-index: 13;
  align-self: center;
  grid-row: 1;
  min-width: 12.5rem;
  margin: 0;
  padding: 0.3rem 0.95rem;
  border: 1px solid #fbbf24;
  border-radius: 6px;
  background: rgba(120, 53, 15, 0.96);
  box-shadow: 0 0 10px rgba(251, 191, 36, 0.7);
  color: #fef3c7;
  font-size: 0.78rem;
  font-weight: 800;
  letter-spacing: 0.1em;
  line-height: 1;
  text-align: center;
  text-transform: uppercase;
  pointer-events: none;
}

.fast-mode-warming-banner {
  position: relative;
  z-index: 13;
  align-self: center;
  grid-row: 1;
  min-width: 14.5rem;
  margin: 0;
  padding: 0.3rem 0.95rem;
  border: 1px solid #38bdf8;
  border-radius: 6px;
  background: rgba(8, 47, 73, 0.96);
  box-shadow: 0 0 10px rgba(56, 189, 248, 0.7);
  color: #e0f2fe;
  font-size: 0.78rem;
  font-weight: 800;
  letter-spacing: 0.1em;
  line-height: 1;
  text-align: center;
  text-transform: uppercase;
  pointer-events: none;
}

.shot-attempt-banner.made {
  min-width: 14rem;
  padding: 0.55rem 1.45rem;
  border-width: 2px;
  border-radius: 10px;
  background:
    radial-gradient(circle at 50% 0%, rgba(74, 222, 128, 0.2), transparent 58%),
    rgba(6, 20, 24, 0.98);
  box-shadow:
    0 0 5px currentColor,
    0 0 16px rgba(74, 222, 128, 0.92),
    0 0 32px rgba(34, 197, 94, 0.5),
    inset 0 0 14px rgba(74, 222, 128, 0.12);
  color: #4ade80;
  font-size: 1.2rem;
  letter-spacing: 0.13em;
  text-shadow: 0 0 7px rgba(187, 247, 208, 0.95);
  animation:
    made-shot-banner-enter 0.28s cubic-bezier(0.16, 1, 0.3, 1) both,
    made-shot-banner-pulse 0.72s 0.22s ease-out 1;
}

.shot-attempt-banner.missed {
  color: #ef4444;
}

.shot-attempt-banner.steal {
  color: #fbbf24;
}

.shot-attempt-banner.turnover {
  color: #ef4444;
}

.shot-attempt-banner.violation {
  color: #fbbf24;
}

.shot-attempt-rebound {
  color: rgba(248, 250, 252, 0.94);
  font-size: 0.72rem;
  letter-spacing: 0.06em;
}

/* Export supplies explicit animation progress. Do not capture the first,
   almost-transparent instant of the unrelated CSS banner entrance. */
.no-move-transitions .shot-attempt-banner,
.no-move-transitions .play-call-banner {
  animation: none;
}

@keyframes shot-attempt-banner-enter {
  0% {
    opacity: 0;
    transform: translateY(-0.35rem) scale(0.94);
  }
  100% {
    opacity: 1;
    transform: translateY(0) scale(1);
  }
}

@keyframes made-shot-banner-enter {
  0% {
    opacity: 0;
    transform: translateY(-0.55rem) scale(0.72);
  }
  72% {
    opacity: 1;
    transform: translateY(0) scale(1.08);
  }
  100% {
    opacity: 1;
    transform: translateY(0) scale(1);
  }
}

@keyframes made-shot-banner-pulse {
  0%,
  100% {
    filter: brightness(1);
  }
  48% {
    filter: brightness(1.42);
  }
}

@keyframes scoreboard-score-border-pulse {
  from {
    border-color: var(--scoreboard-flash-color);
    box-shadow:
      0 0 4px var(--scoreboard-flash-color),
      inset 0 0 4px rgba(255, 255, 255, 0.18);
  }
  to {
    border-color: #ffffff;
    box-shadow:
      0 0 7px rgba(255, 255, 255, 0.98),
      0 0 22px var(--scoreboard-flash-color),
      inset 0 0 14px var(--scoreboard-flash-color);
  }
}

@media (prefers-reduced-motion: reduce) {
  .score-side.score-celebration,
  .shot-attempt-banner.made {
    animation: none;
  }

  .score-side.score-celebration {
    border-color: #ffffff;
    box-shadow: 0 0 16px var(--scoreboard-flash-color);
  }
}

.score-side {
  position: relative;
  display: inline-flex;
  flex-direction: row;
  align-items: center;
  justify-content: center;
  gap: 0.4em;
  min-width: 4.75em;
  padding: 0.25em 0.45em;
  border: 1px solid rgba(148, 163, 184, 0.28);
  border-radius: 6px;
  opacity: 0.73;
  transition: opacity 0.18s ease, box-shadow 0.18s ease;
}

.score-side.has-possession {
  opacity: 1;
  box-shadow: inset 0 0 0 1px rgba(255, 255, 255, 0.28);
}

.score-side-main {
  display: inline-flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  gap: 0.22em;
}

.score-side-you {
  --scoreboard-flash-color: #38bdf8;
  background: #007bff;
  border-color: #ffffff;
}

.score-side-ai {
  --scoreboard-flash-color: #fb7185;
  background: #dc3545;
  border-color: #ffffff;
}

.score-team {
  max-width: 12em;
  white-space: normal;
  overflow-wrap: anywhere;
  text-align: center;
  color: rgba(248, 250, 252, 0.95);
  font-size: max(10px, 0.72em);
  letter-spacing: 0.08em;
  text-transform: uppercase;
}

.score-digits {
  color: #f8fafc;
  font-family: 'DSEG7 Classic', sans-serif;
  font-size: 2.2em;
  line-height: 1;
  text-shadow: 0 0 3px rgba(248, 250, 252, 0.65), 0 0 8px rgba(248, 250, 252, 0.2);
}

.score-possession-light {
  width: 0.7em;
  height: 0.7em;
  flex-shrink: 0;
  border: 1px solid rgba(248, 250, 252, 0.72);
  border-radius: 999px;
  background: rgba(15, 23, 42, 0.35);
}

.score-possession-light.lit {
  border-color: rgba(255, 255, 255, 0.98);
  background: #ffffff;
  box-shadow: 0 0 6px rgba(255, 255, 255, 0.95), 0 0 12px rgba(255, 255, 255, 0.55);
}

.score-lane-meter {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 0.3em;
  min-height: 0.55em;
}

.score-lane-light {
  width: 0.52em;
  height: 0.52em;
  border: 1px solid rgba(248, 250, 252, 0.72);
  border-radius: 999px;
  background: rgba(15, 23, 42, 0.35);
  transition: background 0.18s ease, box-shadow 0.18s ease, border-color 0.18s ease;
}

.score-lane-light.lit {
  border-color: rgba(255, 255, 255, 0.98);
  background: #ffffff;
  box-shadow: 0 0 5px rgba(255, 255, 255, 0.9), 0 0 9px rgba(255, 255, 255, 0.5);
}

.score-lane-light.violation {
  box-shadow: 0 0 7px rgba(248, 250, 252, 0.92);
}

.score-center {
  display: inline-flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  min-width: 7.25em;
  padding: 0 0.4em;
  border-right: 1px solid rgba(148, 163, 184, 0.25);
  border-left: 1px solid rgba(148, 163, 184, 0.25);
}

.score-clock-readouts {
  display: inline-flex;
  align-items: flex-end;
  justify-content: center;
  gap: 0.5em;
}

.score-clock-readout,
.inbound-clock-readout,
.shot-clock-secondary {
  display: inline-flex;
  flex-direction: column;
  align-items: center;
}

.inbound-clock-readout,
.shot-clock-secondary {
  min-width: 2.4em;
  padding-left: 0.5em;
  border-left: 1px solid rgba(148, 163, 184, 0.3);
}

.score-period-label {
  margin-bottom: 0.25em;
  color: rgba(226, 232, 240, 0.78);
  font-size: max(10px, 0.68em);
  letter-spacing: 0.08em;
  text-transform: uppercase;
}

.clock-digits {
  color: #ff4d4d;
  font-family: 'DSEG7 Classic', sans-serif;
  font-size: 2em;
  line-height: 1;
  text-shadow: 0 0 5px #ff4d4d, 0 0 10px #ff4d4d;
}

.game-clock-digits {
  color: #f8fafc;
  font-family: 'DSEG7 Classic', sans-serif;
  font-size: 2.45em;
  line-height: 0.95;
  text-shadow: 0 0 5px rgba(248, 250, 252, 0.8), 0 0 12px rgba(56, 189, 248, 0.72);
}

.game-clock-status {
  margin-top: 0.3em;
  color: #fbbf24;
  font-size: max(8px, 0.48em);
  font-weight: 800;
  letter-spacing: 0.1em;
  text-transform: uppercase;
}

.game-clock-status.running { color: #4ade80; }

.shot-clock-secondary-digits {
  color: #ff4d4d;
  font-family: 'DSEG7 Classic', sans-serif;
  font-size: 1.55em;
  line-height: 1;
  text-shadow: 0 0 5px #ff4d4d;
}

.game-clock-board .score-center { min-width: 10.5em; }

.inbound-clock-digits {
  color: #fbbf24;
  font-family: 'DSEG7 Classic', sans-serif;
  font-size: 1.6em;
  line-height: 1;
  text-shadow: 0 0 5px #fbbf24, 0 0 10px #fbbf24;
}
.check-clock-digits {
  color: #60a5fa;
  text-shadow: 0 0 5px #60a5fa, 0 0 10px #60a5fa;
}

.score-possession-count {
  max-width: 18em;
  white-space: normal;
  overflow-wrap: anywhere;
  text-align: center;
  line-height: 1.35;
  margin-top: 0.6em;
  color: rgba(226, 232, 240, 0.68);
  font-size: max(9px, 0.55em);
  font-weight: 700;
  letter-spacing: 0.04em;
  text-transform: uppercase;
}

.shot-clock-wrapper {
  position: absolute;
  top: 5px;
  right: 5px;
  display: flex;
  align-items: flex-end;
  gap: 6px;
  z-index: 11;
}

.lane-step-clock-indicators {
  display: flex;
  align-items: flex-end;
  gap: 0.3rem;
  margin-right: 2px;
  pointer-events: none;
}

.lane-step-clock-stack {
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 0.34rem;
}

.lane-step-clock-label {
  font-size: 1rem;
  font-weight: 800;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  line-height: 1;
  text-shadow: 0 1px 2px rgba(2, 6, 23, 0.75);
}

.lane-step-clock-lights {
  display: flex;
  flex-direction: column-reverse;
  align-items: center;
  gap: 1rem;
}

.lane-step-clock-light {
  width: 1rem;
  height: 1rem;
  border-radius: 999px;
  background: rgba(148, 163, 184, 0.2);
  border: 1px solid rgba(15, 23, 42, 0.75);
  transition: background 0.18s ease, box-shadow 0.18s ease, border-color 0.18s ease;
}

.lane-step-clock-light.lit {
  background: #ffffff;
  border-color: var(--lane-color);
  box-shadow: 0 0 6px rgba(255, 255, 255, 0.95), 0 0 12px var(--lane-color);
}

.lane-step-clock-light.violation {
  box-shadow: 0 0 8px rgba(255, 255, 255, 0.98), 0 0 16px var(--lane-color);
}

.shot-clock-controls {
  display: flex;
  flex-direction: column;
  gap: 4px;
}

.shot-clock-button {
  width: 30px;
  height: 24px;
  border-radius: 4px;
  border: 1px solid rgba(0, 0, 0, 0.6);
  background: rgba(255, 255, 255, 0.9);
  color: #222;
  font-size: 12px;
  line-height: 1;
  cursor: pointer;
  box-shadow: 0 1px 2px rgba(0, 0, 0, 0.3);
}

.shot-clock-button:disabled {
  opacity: 0.5;
  cursor: not-allowed;
}

.board-toolbar {
  position: absolute;
  top: 10px;
  left: 10px;
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  align-items: center;
  max-width: min(92%, 560px);
  z-index: 12;
}

.multi-possession-board .board-toolbar {
  position: relative;
  top: auto;
  left: auto;
  align-self: center;
  order: -1;
  justify-content: center;
  gap: 0.35rem;
  max-width: calc(100% - 1rem);
  margin: 0 0 0.35rem;
}

.three-active .board-toolbar {
  position: relative;
  top: auto;
  left: auto;
  align-self: center;
  order: 1;
  justify-content: center;
  max-width: calc(100% - 1rem);
  margin: 0.45rem 0;
}

.multi-possession-board .gameplay-controls-row {
  flex-basis: 100%;
  justify-content: center;
  gap: 0.35rem;
}

.multi-possession-board .download-button {
  padding: 0.2rem 0.38rem;
  border-radius: 5px;
  font-size: 1.05rem;
}

.multi-possession-board .board-toggle-btn {
  gap: 0.3rem;
  padding: 0.27rem 0.48rem;
  font-size: 0.64rem;
  letter-spacing: 0.055em;
}

.multi-possession-board .board-toggle-btn :deep(svg) {
  width: 0.9em;
  height: 0.9em;
}

.gameplay-controls-row {
  display: inline-flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 8px;
  max-width: 100%;
}

.download-menu {
  position: relative;
}

.download-button {
  background: rgba(255, 255, 255, 0.9);
  border: 1px solid #ddd;
  border-radius: 6px;
  padding: 8px 12px;
  cursor: pointer;
  font-size: 2rem;
  color: #333;
  transition: all 0.2s ease;
  box-shadow: 0 2px 4px rgba(0,0,0,0.1);
}

.download-button:hover {
  background: rgb(13, 9, 223);
  box-shadow: 0 4px 8px rgba(0,0,0,0.15);
  transform: translateY(-1px);
}

.download-button:active {
  transform: translateY(0);
  box-shadow: 0 2px 4px rgba(0,0,0,0.1);
}

.download-button:disabled {
  opacity: 0.45;
  cursor: not-allowed;
}

.download-menu-popover {
  position: absolute;
  top: calc(100% + 6px);
  left: 0;
  display: flex;
  flex-direction: column;
  min-width: 132px;
  padding: 4px;
  border-radius: 8px;
  border: 1px solid rgba(148, 163, 184, 0.45);
  background: rgba(15, 23, 42, 0.96);
  box-shadow: 0 10px 24px rgba(2, 6, 23, 0.55);
  z-index: 40;
}

.download-menu-item {
  border: 1px solid transparent;
  border-radius: 6px;
  padding: 8px 10px;
  background: transparent;
  color: #e2e8f0;
  font-size: 0.83rem;
  text-align: left;
  cursor: pointer;
  transition: border-color 0.15s ease, color 0.15s ease, background 0.15s ease;
}

.download-menu-item:hover:not(:disabled) {
  border-color: rgba(56, 189, 248, 0.55);
  color: #f8fafc;
  background: rgba(30, 41, 59, 0.75);
}

.download-menu-item:disabled {
  opacity: 0.5;
  cursor: not-allowed;
}

.board-toggle-btn {
  display: inline-flex;
  align-items: center;
  gap: 0.5rem;
  padding: 0.5rem 1rem;
  border-radius: 999px;
  border: 1px solid rgba(148, 163, 184, 0.4);
  background: transparent;
  color: var(--app-text);
  font-size: 1rem;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  cursor: pointer;
  transition: color 0.15s ease, border 0.15s ease;
}

.board-toggle-btn :deep(svg) {
  width: 1.15em;
  height: 1.15em;
  flex: 0 0 auto;
}

.shot-status {
  display: inline-flex;
  align-items: center;
  gap: 0.25rem;
  margin-left: 0.75rem;
  padding: 6px 10px;
  border-radius: 8px;
  background: rgba(15, 23, 42, 0.8);
  border: 1px solid rgba(148, 163, 184, 0.35);
  color: var(--app-text);
  font-size: 0.8rem;
}

.shot-status .status-label {
  color: var(--app-text-muted);
  letter-spacing: 0.04em;
}

.board-toggle-btn:hover:not(:disabled) {
  color: var(--app-accent);
  border-color: var(--app-accent-strong);
}

.board-toggle-btn:disabled {
  opacity: 0.35;
  cursor: not-allowed;
}

.board-music-control {
  display: inline-flex;
  align-items: center;
  gap: 0.35rem;
}

.board-music-toggle {
  flex: 0 0 auto;
}

.board-music-volume {
  width: 5.2rem;
  accent-color: #38bdf8;
  cursor: pointer;
}

.board-music-volume:disabled {
  opacity: 0.35;
  cursor: not-allowed;
}


.state-value-overlay rect {
  fill: rgba(15, 15, 20, 0.9);
  stroke: rgba(255, 255, 255, 0.7);
  stroke-width: 1;
  filter: drop-shadow(0px 0px 2px rgba(0, 0, 0, 0.6));
}

.state-value-text {
  font-size: 1.1rem;
  font-weight: 600;
  letter-spacing: 0.3px;
}

.state-value-text-blue {
  fill: #60a5fa;
}

.state-value-text-red {
  fill: #f87171;
}

/* Removed rotation; court now renders in original orientation */
.board-svg {
  display: block;
  width: 100%;
  height: auto;
}
.court-gap-fill {
  fill: rgba(58, 70, 108, 0.92);
  pointer-events: none;
}
.court-gap-boundary {
  fill: none;
  stroke: white;
  stroke-width: 0.08rem;
  stroke-linejoin: round;
  pointer-events: none;
  filter: drop-shadow(0px 0px 5px rgba(203, 240, 69, 0.35));
}
.court-hex {
  stroke: rgba(15, 23, 42, 0.6);
  stroke-width: 0.1rem;
}
.court-hex.qualified {
  fill: rgba(44, 91, 246, 0.35);
  stroke: #fef3c781;
  stroke-width: 0.05rem;
}
.court-hex.unqualified {
  fill: rgba(41, 49, 88, 0.89);
  stroke: rgba(15, 23, 42, 0.95);
}
.court-coordinate-label {
  fill: rgba(226, 232, 240, 0.72);
  font-family: 'JetBrains Mono', 'Courier New', monospace;
  font-size: 0.31rem;
  pointer-events: none;
  user-select: none;
}
.three-point-arc {
  fill: none;
  stroke: #f5f5e5;
  stroke-width: 0.22rem;
  stroke-linecap: round;
  /* stroke-dasharray: 4 8; */
  filter: drop-shadow(0px 0px 3px rgba(225, 244, 223, 0.6));
}
.clearance-arc-flash {
  fill: none;
  stroke: #fbbf24;
  stroke-width: 0.34rem;
  stroke-linecap: round;
  pointer-events: none;
  filter: drop-shadow(0 0 0.28rem rgba(251, 191, 36, 0.95));
  animation: clearance-arc-pulse 0.85s ease-in-out infinite alternate;
}

@keyframes clearance-arc-pulse {
  from {
    opacity: 0.45;
  }
  to {
    opacity: 1;
  }
}
.inbound-context-layer {
  pointer-events: none;
}
.inbound-baseline-marker {
  fill: rgba(250, 204, 21, 0.14);
  stroke: #facc15;
  stroke-width: 2.5;
  stroke-dasharray: 5 4;
}
.inbound-label {
  fill: #fde68a;
  font-size: 0.52rem;
  font-weight: 800;
  letter-spacing: 0.06em;
  paint-order: stroke;
  stroke: #0f172a;
  stroke-width: 2px;
}
.legal-inbound-entry {
  fill: rgba(74, 222, 128, 0.2);
  stroke: #4ade80;
  stroke-width: 2;
  stroke-dasharray: 4 3;
}
.check-ball-marker {
  pointer-events: none;
}
.check-clearance-layer {
  pointer-events: none;
}
.check-clearance-cell {
  fill: rgba(251, 191, 36, 0.24);
  stroke: rgba(253, 230, 138, 0.98);
  stroke-width: 2.2;
  stroke-dasharray: 5 3;
}
.check-clearance-label {
  fill: #fde68a;
  font-size: 0.42rem;
  font-weight: 800;
  letter-spacing: 0.05em;
  paint-order: stroke;
  stroke: #0f172a;
  stroke-width: 2px;
}
.basketball-glyph-fill {
  fill: #f97316;
  stroke: #fed7aa;
  stroke-width: 0.09;
}
.basketball-glyph-seam {
  fill: none;
  stroke: #7c2d12;
  stroke-width: 0.085;
  stroke-linecap: round;
}
.player-uniform-glyph {
  pointer-events: none;
  color: rgba(248, 250, 252, 0.9);
  filter: drop-shadow(0 0 1px rgba(2, 6, 23, 0.85));
  transition: transform 0.26s ease;
}
.player-uniform-piece {
  fill: var(--player-uniform-color, #64748b);
  stroke: currentColor;
  stroke-width: 0.065;
  stroke-linejoin: round;
  stroke-linecap: round;
}
.player-uniform-detail {
  fill: none;
  stroke: currentColor;
  stroke-width: 0.055;
  stroke-linejoin: round;
  stroke-linecap: round;
}
.interaction-hand-pair {
  pointer-events: none;
  filter: drop-shadow(0 0 2px rgba(2, 6, 23, 0.92));
  transition: transform 0.26s ease, opacity 0.08s linear;
}
.interaction-hands-steal,
.interaction-hands-rebound-catch {
  filter:
    drop-shadow(0 0 2px rgba(2, 6, 23, 0.92))
    drop-shadow(0 0 3px rgba(251, 191, 36, 0.72));
}
.interaction-hand-cuff {
  fill: var(--interaction-hand-cuff, #64748b);
  stroke: rgba(248, 250, 252, 0.96);
  stroke-width: 0.09;
  stroke-linejoin: round;
}
.interaction-hand-palm {
  fill: #fed7aa;
  stroke: #7c2d12;
  stroke-width: 0.10;
  stroke-linejoin: round;
  stroke-linecap: round;
}
.interaction-hand-silhouette {
  fill: #fed7aa;
  stroke: #7c2d12;
  stroke-width: 0.10;
  stroke-linecap: round;
  stroke-linejoin: round;
}
.interaction-hand-finger-outline,
.interaction-hand-finger,
.interaction-hand-thumb-outline,
.interaction-hand-thumb {
  fill: none;
  stroke-linecap: round;
  stroke-linejoin: round;
}
.interaction-hand-finger-outline,
.interaction-hand-thumb-outline {
  stroke: #7c2d12;
  stroke-width: 0.32;
}
.interaction-hand-finger,
.interaction-hand-thumb {
  stroke: #fed7aa;
  stroke-width: 0.20;
}
.interaction-hand-thumb-outline {
  stroke-width: 0.38;
}
.interaction-hand-thumb {
  stroke-width: 0.24;
}
.interaction-hand-detail {
  fill: none;
  stroke: #9a3412;
  stroke-width: 0.065;
  stroke-linecap: round;
}
.check-ball-glyph,
.held-basketball,
.flight-basketball,
.rebound-winner-ball {
  pointer-events: none;
  filter: drop-shadow(0 0 5px rgba(249, 115, 22, 0.78));
}
.held-basketball {
  filter:
    drop-shadow(0 0 2px rgba(255, 247, 237, 0.88))
    drop-shadow(0 0 5px rgba(249, 115, 22, 0.78));
}
.flight-basketball {
  filter:
    drop-shadow(0 0 2px rgba(255, 247, 237, 0.92))
    drop-shadow(0 0 7px rgba(249, 115, 22, 0.92));
}
.check-ball-pulse {
  fill: none;
  stroke: #60a5fa;
  stroke-width: 2;
  stroke-dasharray: 4 3;
  animation: check-ball-pulse 0.8s ease-in-out infinite alternate;
}
@keyframes check-ball-pulse {
  from { opacity: 0.35; }
  to { opacity: 1; }
}
.offensive-lane {
  fill: rgba(218, 3, 68, 0.631);
  stroke: rgba(255, 140, 140, 0.5);
  stroke-width: 1;
}
.player-offense {
  stroke: white;
  stroke-width: 0.05rem;
  transition: cx 0.26s ease, cy 0.26s ease, r 0.12s ease, fill 0.2s ease;
  filter: drop-shadow(0px 0px 1px rgba(204, 218, 246, 0.892));
}
.player-user {
  fill: #007bff;
  stroke: white;
  stroke-width: 0.05rem;
  transition: cx 0.26s ease, cy 0.26s ease, r 0.12s ease;
}
.player-offense-core {
  fill: #007bff;
  transition: cx 0.26s ease, cy 0.26s ease, r 0.12s ease;
}
.player-defense {
  fill: #dc3545;
  stroke: white;
  stroke-width: 0.05rem;
  transition: cx 0.26s ease, cy 0.26s ease, r 0.12s ease;
  filter: drop-shadow(0px 0px 1px rgba(242, 165, 242, 0.88));
}
.player-ai {
  fill: #dc3545;
  stroke: white;
  stroke-width: 0.05rem;
  transition: cx 0.26s ease, cy 0.26s ease, r 0.12s ease;
}
.player-group {
  transform-origin: center;
  transform-box: fill-box; /* keep scale/translate centered on the marker */
}
.shot-pressure-ring {
  fill: none;
  stroke-linecap: round;
  filter: drop-shadow(0 0 4px rgba(15, 23, 42, 0.8));
  transition: cx 0.26s ease, cy 0.26s ease, stroke 0.18s ease, stroke-width 0.18s ease;
}
.shot-pressure-ring-pulse {
  transform-origin: center;
  transform-box: fill-box;
  animation: shot-pressure-ring-pulse var(--ring-pulse-duration, 1.2s) ease-in-out infinite;
}

@keyframes shot-pressure-ring-pulse {
  0%, 100% {
    opacity: 1;
    transform: scale(1);
  }
  50% {
    opacity: 0.55;
    transform: scale(var(--ring-pulse-scale, 1.05));
  }
}

.defender-pressure-shake {
  animation: defender-pressure-shake var(--defender-pressure-shake-duration, 0.32s) ease-in-out infinite;
  will-change: transform;
}

@keyframes defender-pressure-shake {
  0%, 100% {
    transform: translate(0, 0) rotate(0deg);
  }
  20% {
    transform: translate(calc(-1 * var(--defender-pressure-shake-amp, 1px)), 0)
      rotate(calc(-1 * var(--defender-pressure-shake-rot, 0.5deg)));
  }
  40% {
    transform: translate(0, var(--defender-pressure-shake-amp, 1px))
      rotate(var(--defender-pressure-shake-rot, 0.5deg));
  }
  60% {
    transform: translate(var(--defender-pressure-shake-amp, 1px), 0)
      rotate(calc(-1 * var(--defender-pressure-shake-rot, 0.5deg)));
  }
  80% {
    transform: translate(0, calc(-1 * var(--defender-pressure-shake-amp, 1px)))
      rotate(var(--defender-pressure-shake-rot, 0.5deg));
  }
}

.held-basketball-bounce {
  animation: dribble-bounce var(--dribble-period, 0.95s) ease-in-out infinite;
  animation-delay: var(--dribble-delay, 0s);
  will-change: transform;
}
.shoot-jump {
  animation: shoot-jump var(--jump-period, 1.35s) ease-out forwards;
  will-change: transform;
}
.shoot-jump-dunk {
  animation-name: shoot-jump;
}
.pass-target-preview {
  stroke: #f8e71c;
  stroke-width: 0.2rem;
  filter: drop-shadow(0 0 6px rgba(248, 231, 28, 0.6));
}
.playable-active-player {
  stroke: #f8e71c;
  stroke-width: 0.07rem;
  filter: drop-shadow(0 0 2px rgba(248, 231, 28, 0.7)) drop-shadow(0 0 10px rgba(248, 231, 28, 0.35));
}
.dragging {
  opacity: 0.8;
  stroke: white;
  stroke-dasharray: 4 2;
  transition: none !important;
}
.player-text {
  fill: white;
  font-weight: 400;
  font-size: 0.65rem;
  paint-order: stroke;
  stroke: black;
  stroke-width: 0.05rem;
  transition: transform 0.26s ease;
}
.player-name-text {
  fill: #dbeafe;
  font-weight: 500;
  font-size: 0.45rem;
  letter-spacing: 0.05em;
  text-transform: uppercase;
  paint-order: stroke;
  stroke: rgba(2, 6, 23, 0.9);
  stroke-width: 0.04rem;
  transition: transform 0.26s ease;
}
.player-index-text {
  fill: #111;
  font-weight: 500;
  font-size: 0.48rem;
  paint-order: stroke;
  stroke: rgba(255, 255, 255, 0.85);
  stroke-width: 0.02rem;
  transition: x 0.26s ease, y 0.26s ease;
}
.active-player-text {
  fill: #f8e71c;
}
.player-skill-gauges {
  pointer-events: none;
  transition: transform 0.26s ease;
}
.player-skill-gauge-track {
  fill: rgba(2, 6, 23, 0.78);
  stroke: rgba(255, 255, 255, 0.55);
  stroke-width: 0.025rem;
}
.player-skill-gauge-fill {
  fill: #fde047;
  filter: drop-shadow(0 0 1.5px rgba(253, 224, 71, 0.65));
}
.player-skill-gauge-label {
  fill: #f8fafc;
  font-size: 0.34rem;
  font-weight: 900;
  paint-order: stroke;
  stroke: #020617;
  stroke-width: 0.04rem;
  letter-spacing: -0.02em;
}
.ghost-text {
  font-size: 10px;
  opacity: 0.7;
  stroke-width: 0.2;
}
.court-marker {
  fill: rgba(255, 255, 255, 0.5);
  font-weight: 700;
  font-size: 1rem;
  paint-order: stroke;
  stroke: rgba(0, 0, 0, 0.45);
  stroke-width: 0.08rem;
  pointer-events: none;
}
.basket-marker {
  font-size: 1.1rem;
  opacity: 0.7;
}
.halfcourt-marker {
  font-size: 1.1rem;
  opacity: 0.5;
}
.sideline-marker {
  font-size: 1rem;
  opacity: 0.55;
}
.lane-step-indicators {
  pointer-events: none;
}
.lane-step-label {
  font-size: 0.36rem;
  font-weight: 800;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  paint-order: stroke;
  stroke: rgba(15, 23, 42, 0.95);
  stroke-width: 0.05rem;
}
.lane-step-light {
  stroke-width: 0.05rem;
  transition: fill 0.18s ease, opacity 0.18s ease;
}
.lane-step-light.lit {
  opacity: 0.95;
  filter: drop-shadow(0 0 3px rgba(248, 250, 252, 0.3));
}
.lane-step-light.violation {
  filter: drop-shadow(0 0 5px rgba(248, 250, 252, 0.45));
}
.basket-rim {
  fill: none;
  stroke: #ff8c00;
  stroke-width: 0.25rem;
}
.ball-indicator {
  fill: none;
  stroke: #facc15;
  stroke-width: 0.09rem;
  animation: ball-handler-glow-pulse var(--dribble-period, 0.5s) ease-in-out infinite;
  animation-delay: var(--dribble-delay, 0s);
  will-change: opacity, filter;
  transition: cx 0.26s ease, cy 0.26s ease, r 0.12s ease;
}
.ball-indicator-wrap {
  pointer-events: none;
}
.ball-pressure-meter-track {
  fill: none;
  stroke: rgba(148, 163, 184, 0.45);
  stroke-width: 0.25rem;
  stroke-linecap: round;
}
.ball-pressure-meter-seam {
  fill: none;
  stroke: orangered;
  stroke-width: 0.25rem;
  stroke-linecap: round;
  stroke-dasharray: 3 6;
}
.ball-pressure-meter-fill {
  fill: none;
  stroke: #f59e0b;
  stroke-width: 0.25rem;
  stroke-linecap: round;
  filter: drop-shadow(0 0 5px rgba(239, 68, 68, 0.35));
  transition: stroke-dasharray 0.2s ease, stroke 0.2s ease;
}
.ball-pressure-meter-label {
  font-size: 0.34rem;
  font-weight: 700;
  letter-spacing: 0.01em;
  paint-order: stroke;
  stroke: rgba(2, 6, 23, 0.95);
  stroke-width: 0.04rem;
}

/* Action indicator styles */
.action-indicator {
  pointer-events: none;
  transition: transform 0.26s ease;
}
.action-arrow {
  stroke: #000;
  stroke-width: 1;
  filter: drop-shadow(0 0 2px rgba(0,0,0,0.8));
}
.action-arrow.offense {
  fill: #ffd700;
}
.action-arrow.defense {
  fill: #ff6b6b;
}
.action-pass {
  fill: #90EE90;
  stroke: #000;
  stroke-width: 1;
  filter: drop-shadow(0 0 2px rgba(0,0,0,0.8));
}
.ghost {
  stroke: none;
}
.policy-suggestion-text {
  font-size: 0.65rem;
  font-weight: bold;
  fill: white;
  paint-order: stroke;
  stroke: black;
  stroke-width: 0.1rem;
  pointer-events: none;
}
.policy-pass-prob {
  fill: #f97316;
}
.rebound-skill-text {
  fill: #7ef9ff;
  font-size: 11px;
  font-weight: 800;
  paint-order: stroke;
  stroke: rgba(0, 0, 0, 0.85);
  stroke-width: 3px;
  text-shadow: 0 0 8px rgba(126, 249, 255, 0.85);
  pointer-events: none;
}

.rebound-contest-eligible-ring {
  fill: rgba(163, 230, 53, 0.10);
  stroke: #a3e635;
  stroke-width: 2.1px;
  stroke-dasharray: 3 4;
  filter: drop-shadow(0 0 6px rgba(163, 230, 53, 0.88));
  animation: rebound-contest-eligible-pulse 1.25s ease-in-out infinite;
}

.shot-prob-text {
  font-size: 1.5rem;
  font-weight: bold;
  fill: greenyellow;
  paint-order: stroke;
  stroke: black;
  stroke-width: 0.25rem;
  transition: x 0.26s ease, y 0.26s ease;
}

.no-move-transitions .player-offense,
.no-move-transitions .player-user,
.no-move-transitions .player-offense-core,
.no-move-transitions .player-defense,
.no-move-transitions .player-ai,
.no-move-transitions .player-uniform-glyph,
.no-move-transitions .interaction-hand-pair,
.no-move-transitions .player-name-text,
.no-move-transitions .player-index-text,
.no-move-transitions .player-text,
.no-move-transitions .player-skill-gauges,
.no-move-transitions .shot-prob-text,
.no-move-transitions .noop-prob-text,
.no-move-transitions .ball-indicator,
.no-move-transitions .shot-pressure-ring,
.no-move-transitions .rebound-contest-eligible-ring,
.no-move-transitions .action-indicator {
  transition: none !important;
  animation: none !important;
}

.noop-prob-text {
  font-size: 0.45rem;
  font-weight: 500;
  fill: #f9fcf8;
  paint-order: stroke;
  stroke: rgba(2, 6, 23, 0.85);
  stroke-width: 0.04rem;
  transition: x 0.26s ease, y 0.26s ease;
}

.shot-count-layer {
  pointer-events: none;
}

.shot-count-layer.clickable {
  pointer-events: auto;
}

.shot-count-cell.clickable {
  cursor: pointer;
  transition: filter 0.15s ease, opacity 0.15s ease;
}

.shot-count-cell.clickable:hover {
  filter: drop-shadow(0 0 8px rgba(103, 232, 249, 0.8));
}

.shot-count-attempts.clickable {
  cursor: pointer;
  pointer-events: auto;
}

.shot-count-layer.clickable .shot-count-text {
  pointer-events: none;
}

.selected-shot-source-layer {
  pointer-events: none;
}

.selected-shot-source-cell {
  fill: none;
  stroke: rgba(255, 49, 91, 1);
  stroke-width: 2px;
  stroke-linejoin: round;
  filter:
    drop-shadow(0 0 2px rgba(255, 255, 255, 0.95))
    drop-shadow(0 0 7px rgba(255, 49, 91, 1))
    drop-shadow(0 0 14px rgba(255, 49, 91, 0.85));
}

.rebound-target-layer {
  pointer-events: none;
}

.rebound-target-title {
  fill: #67e8f9;
  font-size: 0.82rem;
  font-weight: 800;
  text-shadow: 0 0 8px rgba(0, 0, 0, 0.65);
}

.rebound-target-summary {
  fill: #facc15;
  font-size: 0.72rem;
  font-weight: 800;
  paint-order: stroke;
  stroke: rgba(2, 6, 23, 0.9);
  stroke-width: 1px;
}

.rebound-target-cell {
  transition: opacity 0.18s ease;
}

.rebound-target-cell.sampled {
  filter: drop-shadow(0 0 7px rgba(251, 191, 36, 0.65));
}

.rebound-target-text {
  fill: #ecfeff;
  font-size: 0.48rem;
  font-weight: 600;
  paint-order: stroke;
  stroke: rgba(2, 6, 23, 0.9);
  stroke-width: 0px;
}
.rebound-target-marker {
  pointer-events: none;
}


.rebound-target-marker-label {
  fill: #fef3c7;
  font-size: 0.66rem;
  font-weight: 900;
  paint-order: stroke;
  stroke: rgba(2, 6, 23, 0.96);
  stroke-width: 2px;
}


.rebound-result-layer {
  pointer-events: none;
}

.rebound-flight-path {
  fill: none;
  stroke: rgba(251, 191, 36, 0.92);
  stroke-width: 2.4px;
  stroke-linecap: round;
  stroke-dasharray: 7 7;
  opacity: 0.86;
  filter: drop-shadow(0 0 6px rgba(251, 191, 36, 0.45));
  animation: rebound-flight-pulse 1.15s ease-in-out infinite;
}

.rebound-flight-origin {
  fill: rgba(251, 191, 36, 0.88);
  stroke: rgba(255, 247, 237, 0.9);
  stroke-width: 1.1px;
}

.rebound-winner-ball {
  filter: drop-shadow(0 0 5px rgba(249, 115, 22, 0.78));
}

.rebound-winner-ring {
  fill: rgba(249, 115, 22, 0.08);
  stroke: #fb923c;
  stroke-width: 3.2px;
  stroke-dasharray: 5 6;
  filter: drop-shadow(0 0 7px rgba(249, 115, 22, 0.65));
  animation: rebound-winner-pulse 1.15s ease-in-out infinite;
}

.rebound-winner-label {
  fill: #fef3c7;
  font-size: 0.52rem;
  font-weight: 900;
  letter-spacing: 0.04em;
  paint-order: stroke;
  stroke: rgba(2, 6, 23, 0.88);
  stroke-width: 1.2px;
}

.no-move-transitions .rebound-flight-path,
.no-move-transitions .rebound-winner-ring {
  animation: none !important;
}

@keyframes rebound-flight-pulse {
  0%, 100% { opacity: 0.62; stroke-dashoffset: 0; }
  50% { opacity: 1; stroke-dashoffset: -14; }
}

@keyframes rebound-winner-pulse {
  0%, 100% { opacity: 0.78; }
  50% { opacity: 1; }
}

@keyframes rebound-contest-eligible-pulse {
  0%, 100% { opacity: 0.72; stroke-width: 1.8px; }
  50% { opacity: 1; stroke-width: 2.8px; }
}

.shot-count-text {
  fill: #f8fafc;
  font-size: 0.9rem;
  font-weight: 800;
  paint-order: stroke;
  stroke: rgba(2, 6, 23, 0.85);
  stroke-width: 1.1px;
}

.shot-count-attempts {
  fill: #e2e8f0;
  font-size: 0.60rem;
  font-weight: 500;
  text-shadow: 0 0 3px rgba(0, 0, 0, 0.6);
}
.shot-chart-title {
  fill: #fbbf24;
  font-size: 0.9rem;
  font-weight: 800;
  text-shadow: 0 0 8px rgba(0,0,0,0.65);
}

.legend-overlay {
  pointer-events: none;
}

.legend-bg {
  fill: rgba(15, 23, 42, 0.82);
  stroke: rgba(148, 163, 184, 0.4);
  stroke-width: 0.02rem;
  filter: drop-shadow(0 4px 12px rgba(0, 0, 0, 0.45));
}

.legend-label-text {
  fill: var(--app-text, #e2e8f0);
  font-size: 0.6rem;
  font-weight: 500;
  letter-spacing: 0.08em;
}

.legend-gradient-rect {
  stroke: rgba(148, 163, 184, 0.45);
  stroke-width: 0.02rem;
}

.legend-scale-text {
  fill: var(--app-text-muted, #cbe1e0);
  font-size: 0.8rem;
  font-weight: 500;
}

.playbook-overlay {
  pointer-events: none;
}

.playbook-shot-heat-hex {
  mix-blend-mode: screen;
}

.playbook-shot-count-text {
  fill: rgba(248, 250, 252, 0.96);
  font-size: 0.72rem;
  font-weight: 800;
  letter-spacing: 0.01em;
  stroke: rgba(15, 23, 42, 0.85);
  stroke-width: 2.25px;
  paint-order: stroke fill;
  pointer-events: none;
}

.playbook-player-segment {
  fill: none;
  stroke-linecap: round;
  mix-blend-mode: screen;
}

.playbook-ball-segment {
  fill: none;
  stroke-linecap: round;
  stroke-dasharray: 10 7;
  filter: drop-shadow(0 0 7px rgba(255, 165, 0, 0.28));
}

.playbook-pass-segment {
  pointer-events: none;
}

.playbook-pass-origin-head {
  filter: drop-shadow(0 0 2px rgba(15, 23, 42, 0.35));
}

.playbook-pass-receive-bar {
  stroke-linecap: round;
  filter: drop-shadow(0 0 2px rgba(15, 23, 42, 0.35));
}

.playbook-start-shell {
  fill: rgba(15, 23, 42, 0.82);
  stroke-width: 3;
}

.playbook-start-ball-ring {
  fill: none;
  stroke: #f59e0b;
  stroke-width: 3.5;
  stroke-dasharray: 7 5;
}

.playbook-start-label {
  fill: #f8fafc;
  font-size: 0.78rem;
  font-weight: 800;
  paint-order: stroke;
  stroke: rgba(15, 23, 42, 0.95);
  stroke-width: 2px;
}

/* --- Outcome Indicator Styles --- */
.basket-fill-made {
    fill: green;
    opacity: 0.6;
}
.basket-fill-missed {
    fill: red;
    opacity: 0.6;
}
.turnover-x {
    font-size: 48px;
    fill: darkred;
    font-weight: bold;
    text-anchor: middle;
    dominant-baseline: central;
    transform: scale(1, -1); /* Counteract the group flip */
}
.violation-marker {
    font-size: 48px;
    font-weight: bold;
    text-anchor: middle;
    dominant-baseline: central;
    transform: scale(1, -1); /* Counteract the group flip */
}
.violation-marker.defensive {
    fill: #f59e0b;
}
.violation-marker.offensive {
    fill: #fb7185;
}
.outcome-text-group {
    pointer-events: none; /* Make it non-interactive */
}
.outcome-text {
    font-size: 64px;
    font-weight: bold;
    text-anchor: middle;
    paint-order: stroke;
    stroke-width: 2px;
    stroke: black;
}
.player-outcome-text {
    font-size: 32px; /* Smaller font for the player ID */
}
.long-outcome-text {
    font-size: 54px; /* A smaller font size for longer text */
}
.made { fill: lightgreen; }
.end-game { fill: #ffff00; }
.end-game-result { font-size: 38px; }
.missed { fill: #ff4d4d; }
.turnover { fill: #ff4d4d; }
.violation { fill: orange; }
.violation-offense { fill: #fb7185; }

/* Pass rays and steal probability labels */
.pass-ray {
  stroke: rgba(255, 255, 255, 0.3);
  stroke-width: 2;
  stroke-dasharray: 8, 4;
  pointer-events: none;
}

.steal-prob-label {
  font-size: 14px;
  font-weight: bold;
  fill: white;
  paint-order: stroke;
  stroke: black;
  stroke-width: 2px;
  pointer-events: none;
}

.pass-preview-line {
  stroke: rgba(248, 231, 28, 0.9);
  stroke-width: 4px;
  stroke-dasharray: 10 6;
  filter: drop-shadow(0 0 6px rgba(248, 231, 28, 0.5));
  pointer-events: none;
}

.pass-flash-group {
  pointer-events: none;
}

.pass-flash-line {
  stroke-width: 7;
  stroke-dasharray: 10 7;
  stroke-opacity: 0.85;
  stroke-linecap: round;
}

.pass-projectile-lane {
  stroke: rgba(255, 200, 80, 0.65);
  stroke-width: 4.5;
  stroke-linecap: round;
  stroke-dasharray: 12 8;
}

.pass-projectile-shaft {
  stroke: #ffe6a7;
  stroke-width: 7.5;
  stroke-linecap: round;
}

.pass-projectile-head {
  fill: #ff9f1c;
}

.pass-projectile-impact {
  fill: none;
  stroke: #ffd27a;
  stroke-width: 3;
}

.pass-flash-text {
  font-size: 18px;
  font-weight: 800;
  paint-order: stroke;
  stroke: #0a0f1e;
  stroke-width: 4px;
  letter-spacing: 0.5px;
}

@keyframes pass-flash-line {
  0% { opacity: 1; stroke-width: 10; }
  60% { opacity: 0.75; stroke-width: 6; }
  100% { opacity: 0; stroke-width: 2; }
}

@keyframes dribble-bounce {
  0%, 100% { transform: translateY(0); }
  38% { transform: translateY(var(--dribble-amp, 6px)); }
  50% { transform: translateY(var(--dribble-amp, 6px)); }
  72% { transform: translateY(calc(0.25 * var(--dribble-amp, 6px))); }
}

@keyframes ball-handler-glow-pulse {
  0%, 100% {
    opacity: 0.68;
    filter: drop-shadow(0 0 2px rgba(250, 204, 21, 0.58));
  }
  38%, 50% {
    opacity: 1;
    filter:
      drop-shadow(0 0 3px rgba(250, 204, 21, 1))
      drop-shadow(0 0 8px rgba(250, 204, 21, 0.78));
  }
  72% {
    opacity: 0.8;
    filter: drop-shadow(0 0 4px rgba(250, 204, 21, 0.68));
  }
}

@keyframes shoot-jump {
  0% { transform: translateY(0) scale(1); }
  28% { transform: translateY(calc(-1 * var(--jump-amp, 8px))) scale(var(--jump-scale-peak, 1)); }
  55% { transform: translateY(calc(-0.82 * var(--jump-amp, 8px))) scale(var(--jump-scale-peak, 1)); }
  85% { transform: translateY(calc(-0.12 * var(--jump-amp, 8px))) scale(1.04); }
  100% { transform: translateY(0) scale(1); }
}

.rebound-preview-shot-trajectory {
  fill: none;
  stroke: #38bdf8;
  stroke-width: 4;
  stroke-dasharray: 10 7;
  stroke-linecap: round;
  opacity: 0.9;
  pointer-events: none;
  filter: drop-shadow(0 0 6px rgba(56, 189, 248, 0.7));
}

.rebound-preview-shot-origin {
  fill: #38bdf8;
  stroke: #e0f2fe;
  stroke-width: 2;
  pointer-events: none;
}

.shot-flash-line {
  stroke-width: 4.5;
  stroke-dasharray: 12 8;
  stroke-linecap: round;
}

.shot-projectile-shaft {
  stroke-width: 7.5;
  stroke-linecap: round;
}

.shot-projectile-head {
  stroke: none;
}

.shot-projectile-impact {
  fill: none;
  stroke-width: 3;
}

.block-jump {
  animation: block-swat-jump 850ms ease-out;
  transform-box: fill-box;
  transform-origin: center;
}
@keyframes block-swat-jump {
  0%, 100% { transform: translateY(0); }
  35% { transform: translateY(-12px); }
}
</style>

<style scoped>
.court-view-picker { display: flex; align-items: center; gap: 6px; font-size: 12px; }
.court-view-picker select { padding: 4px 8px; border-radius: 5px; }
.game-board-container.three-active { min-width: 0; }
@container (max-width: 430px) {
  .three-active .board-brand-logo-frame { display: none; }
  .three-active .game-scoreboard { font-size: 11px; min-width: 0; }
}
.three-court-notice { padding: 8px; font-size: 12px; color: #ba6827; }
</style>
