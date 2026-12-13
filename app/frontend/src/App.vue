<script setup>
import { ref, computed, watch, onMounted, onBeforeUnmount, nextTick } from 'vue';
import { teamDisplayNames } from './utils/teamIdentity';
import GameSetup from './components/GameSetup.vue';
import GameBoard from './components/GameBoard.vue';
import SituationPanel from './components/SituationPanel.vue';
import SituationAnalysis from './components/SituationAnalysis.vue';
import { editSituation, setSituationToken, waitForGameRequests, getRecordedAttention } from './services/api';
import PlayerControls from './components/PlayerControls.vue';
import LiveBoxScore from './components/LiveBoxScore.vue';
import TrainingLeagueRosters from './components/TrainingLeagueRosters.vue';
import AssistSankey from './components/AssistSankey.vue';
import { ref as vueRef } from 'vue';
import KeyboardLegend from './components/KeyboardLegend.vue';
import PlayByPlayPanel from './components/PlayByPlayPanel.vue';
import { buildPlayByPlay, playByPlayForStep } from './utils/playByPlay';
import { loadLeagueRosters, initGame, initTemplateSandbox, stepGame, saveEpisode, saveEpisodeFromPngs, startSelfPlay, prepareFastSelfPlay, setMultiPossessionLimit, replayLastEpisode, getPhiParams, setPhiParams, runEvaluation, getEvaluationProgress, getPassStealProbabilities, getStateValues, updatePlayerPosition, setShotClock, resetTurnState, swapPolicies, listPolicies, previewPassSteal, getReboundPreview, applyStartTemplate } from './services/api';
import { resetStatsStorage } from './services/stats';
import { startEpisodeExport } from './services/api';
import { actionAnimationFrameCount, actionAnimationTiming, hexDistance } from './utils/actionAnimationTiming';
import { DEFAULT_3D_STEP_DURATION_MS, transitionDurationMs } from './three/presentation';
import { playerSurnameForId } from './utils/playerIdentity';
import { hydrateEpisodeSkillMetadata } from './utils/episodeSkillMetadata';
import {
  aggregatePlayerShotCharts,
  stableEvalTeamIds,
} from './utils/evalTeamVisualizations';
import {
  buildEpisodeFrameSelection,
  fullEpisodeFrameRange,
  normalizeEpisodeFrameRange,
  updateEpisodeFrameBoundary,
} from './utils/episodeFrameRange';
import { usesBackendJointPolicyActions } from './utils/teamActionMode';

function cloneState(state) {
  return state ? JSON.parse(JSON.stringify(state)) : null;
}

function normalizeShotAccumulator(acc) {
  const result = {};
  if (!acc || typeof acc !== 'object') return result;
  for (const [key, val] of Object.entries(acc)) {
    if (!Array.isArray(val) || val.length < 2) continue;
    result[key] = [Number(val[0]) || 0, Number(val[1]) || 0];
  }
  return result;
}

function normalizeReboundCountMap(rawMap) {
  const out = {};
  if (!rawMap || typeof rawMap !== 'object') return out;
  for (const [rawKey, rawCount] of Object.entries(rawMap)) {
    const key = String(rawKey || '').trim();
    const [qStr, rStr] = key.split(',');
    const q = Number(qStr);
    const r = Number(rStr);
    const count = Number(rawCount || 0);
    if (!Number.isFinite(q) || !Number.isFinite(r) || !Number.isFinite(count) || count <= 0) continue;
    out[`${q},${r}`] = (out[`${q},${r}`] || 0) + count;
  }
  return out;
}

function normalizeReboundPlayerCountMaps(rawMaps) {
  const out = {};
  if (!rawMaps || typeof rawMaps !== 'object') return out;
  for (const [rawPlayerId, rawMap] of Object.entries(rawMaps)) {
    const playerId = String(rawPlayerId || '').trim();
    if (!playerId) continue;
    const normalized = normalizeReboundCountMap(rawMap);
    if (Object.keys(normalized).length > 0) out[playerId] = normalized;
  }
  return out;
}

function normalizeReboundAccumulator(acc) {
  const result = {};
  if (!acc || typeof acc !== 'object') return result;
  for (const [rawKey, rawBucket] of Object.entries(acc)) {
    const key = String(rawKey || '').trim();
    const [qStr, rStr] = key.split(',');
    const q = Number(qStr);
    const r = Number(rStr);
    if (!Number.isFinite(q) || !Number.isFinite(r) || !rawBucket || typeof rawBucket !== 'object') continue;
    const targets = normalizeReboundCountMap(rawBucket.targets || rawBucket.target || {});
    const targetOffensive = normalizeReboundCountMap(rawBucket.target_offensive || rawBucket.targets_offensive || {});
    const rebounders = normalizeReboundCountMap(rawBucket.rebounders || rawBucket.winners || {});
    const rebounderOffensive = normalizeReboundCountMap(rawBucket.rebounder_offensive || rawBucket.rebounders_offensive || {});
    const targetsByPlayer = normalizeReboundPlayerCountMaps(rawBucket.targets_by_player || rawBucket.targetsByPlayer || {});
    const targetOffensiveByPlayer = normalizeReboundPlayerCountMaps(rawBucket.target_offensive_by_player || rawBucket.targets_offensive_by_player || rawBucket.targetOffensiveByPlayer || {});
    const reboundersByPlayer = normalizeReboundPlayerCountMaps(rawBucket.rebounders_by_player || rawBucket.winners_by_player || rawBucket.reboundersByPlayer || {});
    const rebounderOffensiveByPlayer = normalizeReboundPlayerCountMaps(rawBucket.rebounder_offensive_by_player || rawBucket.rebounders_offensive_by_player || rawBucket.rebounderOffensiveByPlayer || {});
    const targetChancesByPlayer = normalizeReboundPlayerCountMaps(rawBucket.target_chances_by_player || rawBucket.targetChancesByPlayer || {});
    const rebounderChancesByPlayer = normalizeReboundPlayerCountMaps(rawBucket.rebounder_chances_by_player || rawBucket.rebounderChancesByPlayer || {});
    const totalRaw = Number(rawBucket.total || 0);
    const total = Number.isFinite(totalRaw) && totalRaw > 0
      ? totalRaw
      : Math.max(
        Object.values(targets).reduce((sum, val) => sum + Number(val || 0), 0),
        Object.values(rebounders).reduce((sum, val) => sum + Number(val || 0), 0),
      );
    if (total <= 0) continue;
    result[`${q},${r}`] = {
      total,
      targets,
      targetOffensive,
      rebounders,
      rebounderOffensive,
      targetsByPlayer,
      targetOffensiveByPlayer,
      reboundersByPlayer,
      rebounderOffensiveByPlayer,
      targetChancesByPlayer,
      rebounderChancesByPlayer,
    };
  }
  return result;
}

function normalizePositioningAccumulator(acc) {
  const result = {};
  if (!acc || typeof acc !== 'object') return result;
  for (const [rawKey, rawBucket] of Object.entries(acc)) {
    const key = String(rawKey || '').trim();
    const [qStr, rStr] = key.split(',');
    const q = Number(qStr);
    const r = Number(rStr);
    if (!Number.isFinite(q) || !Number.isFinite(r) || !rawBucket || typeof rawBucket !== 'object') continue;
    const offense = normalizeReboundCountMap(rawBucket.offense || rawBucket.offense_all || rawBucket.offenseAll || {});
    const offenseNonShooter = normalizeReboundCountMap(rawBucket.offense_non_shooter || rawBucket.offenseNonShooter || {});
    const defense = normalizeReboundCountMap(rawBucket.defense || {});
    const shooter = normalizeReboundCountMap(rawBucket.shooter || {});
    const totalRaw = Number(rawBucket.total || 0);
    const total = Number.isFinite(totalRaw) && totalRaw > 0
      ? totalRaw
      : Math.max(
        Object.values(shooter).reduce((sum, val) => sum + Number(val || 0), 0),
        0,
      );
    if (total <= 0) continue;
    result[`${q},${r}`] = {
      total,
      offense,
      offenseNonShooter,
      defense,
      shooter,
    };
  }
  return result;
}

function probToPercent(prob) {
  const num = Number(prob ?? 0);
  if (Number.isNaN(num)) return 0;
  return Math.max(0, Math.min(100, Number((num * 100).toFixed(1))));
}

function percentToProbClamp(percent) {
  const num = Number(percent ?? 0);
  if (Number.isNaN(num)) return 0.01;
  const clamped = Math.max(1, Math.min(99, num));
  return clamped / 100;
}

function lookupPlayName(playNameMap, intentIndex) {
  const idx = Number(intentIndex);
  if (!Number.isFinite(idx) || !playNameMap || typeof playNameMap !== 'object') return null;
  const raw = playNameMap[String(idx)] ?? playNameMap[idx];
  if (typeof raw !== 'string') return null;
  const trimmed = raw.trim();
  return trimmed || null;
}

function formatPlayLabel(intentIndex, playNameMap, explicitName = null) {
  const idx = Number(intentIndex);
  if (!Number.isFinite(idx)) return 'Unknown play';
  const name = (typeof explicitName === 'string' && explicitName.trim())
    ? explicitName.trim()
    : lookupPlayName(playNameMap, idx);
  return name ? `${name} (z=${idx})` : `z=${idx}`;
}

function formatActionForDisplay(actionName, actionMeta) {
  const name = typeof actionName === 'string' ? actionName : 'NOOP';
  const metaType = String(actionMeta?.type || '').toUpperCase();
  if ((metaType === 'PASS' || name.startsWith('PASS')) && actionMeta?.target !== undefined && actionMeta?.target !== null) {
    const target = Number(actionMeta.target);
    if (Number.isFinite(target)) {
      return `PASS->${target}`;
    }
  }
  return name;
}

function buildDisplayActions(actionsTaken, actionsTakenMeta = null) {
  const mapped = {};
  if (!actionsTaken || typeof actionsTaken !== 'object') {
    return mapped;
  }
  for (const [pid, actionName] of Object.entries(actionsTaken)) {
    const meta = actionsTakenMeta && typeof actionsTakenMeta === 'object'
      ? actionsTakenMeta[pid]
      : null;
    mapped[`Player ${pid}`] = formatActionForDisplay(actionName, meta);
  }
  return mapped;
}

function appendReboundOutcomesToMoves(moves, actionResults) {
  if (!moves || typeof moves !== 'object' || !actionResults || typeof actionResults !== 'object') {
    return moves;
  }
  const rebounds = Array.isArray(actionResults.rebounds)
    ? actionResults.rebounds
    : (actionResults.rebound ? [actionResults.rebound] : []);
  for (const rebound of rebounds) {
    if (!rebound || rebound.attempt === false) continue;
    const winner = Number(rebound.winner ?? rebound.winner_player_id ?? rebound.player_id);
    if (!Number.isFinite(winner) || winner < 0) continue;
    const label = rebound.offensive ? 'ORB' : (rebound.defensive ? 'DRB' : 'REB');
    const key = `Player ${winner}`;
    const existing = String(moves[key] || 'NOOP');
    moves[key] = existing && existing !== 'NOOP' ? `${existing} + ${label}` : label;
  }
  return moves;
}

function buildBoardSelectionActions(actionsTaken, actionsTakenMeta = null) {
  const mapped = {};
  if (!actionsTaken || typeof actionsTaken !== 'object') {
    return mapped;
  }
  for (const [pid, actionName] of Object.entries(actionsTaken)) {
    const numericPid = Number(pid);
    if (!Number.isFinite(numericPid)) continue;
    const meta = actionsTakenMeta && typeof actionsTakenMeta === 'object'
      ? actionsTakenMeta[pid]
      : null;
    mapped[numericPid] = formatActionForDisplay(actionName, meta);
  }
  return mapped;
}

const gameState = ref(null);      // For current state and UI logic
const gameHistory = ref([]);     // For ghost trails
const situationDraft = ref(null), situationBusy = ref(false), situationError = ref('');
const situationSelected = ref(null);
const situationSession = ref({ active: false });
const situationEvaluation = ref(null), situationPreviewError = ref('');
const situationDraftKey = computed(() => situationDraft.value ? JSON.stringify([situationSession.value.token, situationDraft.value]) : null);
const situationDiagnostics = computed(() => situationEvaluation.value?.key === situationDraftKey.value ? situationEvaluation.value.state : null);
const situationUpdating = computed(() => Boolean(situationDraft.value && !situationDiagnostics.value && !situationPreviewError.value));
let situationPreviewTimer = null, situationPreviewRequest = null, situationPreviewDisposed = false;
function scheduleSituationPreview() {
  clearTimeout(situationPreviewTimer);
  if (situationPreviewDisposed || !situationDraft.value || situationBusy.value) return;
  situationPreviewTimer = setTimeout(refreshSituationPreview, 250);
}
async function refreshSituationPreview() {
  if (situationPreviewDisposed || situationPreviewRequest || situationBusy.value || !situationDraft.value) return;
  const key = situationDraftKey.value, draft = cloneState(situationDraft.value);
  const request = editSituation('preview', situationSession.value.token, draft);
  situationPreviewRequest = request;
  try {
    const response = await request;
    if (!situationPreviewDisposed && !situationBusy.value && situationDraftKey.value === key) {
      situationEvaluation.value = { key, state: response.state };
      situationPreviewError.value = '';
    }
  } catch (error) {
    if (!situationPreviewDisposed && !situationBusy.value && situationDraftKey.value === key) situationPreviewError.value = error.message;
  } finally {
    situationPreviewRequest = null;
    if (situationDraftKey.value !== key) scheduleSituationPreview();
  }
}
watch([situationDraftKey, situationBusy], () => {
  situationPreviewError.value = '';
  if (!situationDraft.value) situationEvaluation.value = null;
  scheduleSituationPreview();
});
const situationActive = computed(() => Boolean(situationSession.value.active));
const situationPanelState = computed(() => ({ ...gameState.value, situation: situationSession.value }));
let preSituationView = null;
let historicalSituationView = null;
watch(() => gameState.value?.situation, (status, previous) => {
  // Recorded frames describe basketball history, not the current edit session.
  if ((isReplaying.value || isManualStepping.value) && !situationBusy.value) return;
  situationSession.value = status || { active: false };
  setSituationToken(status?.token);
  if (!status?.active) {
    if (previous?.active && !situationBusy.value) situationError.value = status?.notice || 'Situation cleared by a game, model, or roster change.';
    situationDraft.value = null;
  }
});
function situationDraftFromState(state) {
  return { positions: state.positions.map(p => [...p]), offense_team: state.offense_team === 'team_b' ? 1 : 0,
    ball_holder: state.ball_holder, shot_clock: state.shot_clock, game_clock_remaining: state.game_clock_remaining,
    clearance_achieved: Boolean(state.clearance_achieved),
    offense_clearance: state.positions.map((_, i) => Boolean(state.offense_clearance?.[i])) };
}
async function handleSituation(command) {
  if (situationBusy.value) return;
  situationBusy.value = true; situationError.value = '';
  stopSelfPlay();
  if (command === 'begin' && isReplaying.value && isReplayPaused.value) {
    cancelReplayAnimation(); isManualStepping.value = true;
  }
  const requestSession = ++gameSessionId;
  // Prevent earlier asynchronous steps from replacing this boundary in the UI.
  try {
    await waitForGameRequests();
    if (situationPreviewRequest) await situationPreviewRequest.catch(() => {});
    if (requestSession !== gameSessionId) return;
    if (command === 'begin') {
      preSituationView = { history: [...gameHistory.value], moves: [...moveHistory.value] };
      if (!situationActive.value) historicalSituationView = isManualStepping.value
        ? { states: [...replayStates.value], index: currentStepIndex.value, live: liveReplay.value, moves: [...moveHistory.value] }
        : null;
    }
    const frameId = command === 'begin' && isManualStepping.value ? gameState.value?.situation_frame_id : null;
    if (command === 'begin' && isManualStepping.value && !frameId) throw new Error('This replay frame has no full state snapshot. Record new play to analyze earlier steps.');
    const response = await editSituation(command, situationSession.value.token, situationDraft.value, frameId);
    if (requestSession !== gameSessionId) { setSituationToken(situationSession.value.token); return; }
    situationSession.value = response.state.situation;
    if (command === 'begin') {
      isManualStepping.value = false;
      gameState.value = response.state;
      situationDraft.value = situationDraftFromState(response.state);
      situationSelected.value = response.state.ball_holder;
      // An already-running step may have finished while we paused. Preserve
      // that authoritative endpoint when the user cancels this draft.
      const last = preSituationView.history.at(-1);
      if (last?.shot_clock !== response.state.shot_clock || last?.game_clock_remaining !== response.state.game_clock_remaining || JSON.stringify(last?.positions) !== JSON.stringify(response.state.positions)) {
        preSituationView.history.push(cloneState(response.state));
      }
    } else if (response.returned_to_recording && historicalSituationView) {
      situationDraft.value = null;
      replayStates.value = historicalSituationView.states.map(s => ({ ...s, situation: { active: false }, replay_session_id: response.state.replay_session_id }));
      liveReplay.value = historicalSituationView.live;
      isManualStepping.value = true; isReplaying.value = false; isReplayPaused.value = false;
      moveHistory.value = historicalSituationView.moves;
      applyReplayStateAtIndex(historicalSituationView.index);
      historicalSituationView = null;
    } else if (command === 'cancel' || (command === 'apply' && response.history_reset === false)) {
      situationDraft.value = null; gameState.value = response.state;
      if (preSituationView) {
        gameHistory.value = preSituationView.history.map(s => ({ ...s, replay_session_id: response.state.replay_session_id }));
        if (gameHistory.value.length) gameHistory.value[gameHistory.value.length - 1] = cloneState(response.state);
        moveHistory.value = preSituationView.moves;
      }
    } else if (command === 'exit') {
      situationDraft.value = null;
      if (isManualStepping.value || isReplaying.value) handlePatchedGameState(response.state);
      else {
        gameState.value = response.state;
        gameHistory.value = gameHistory.value.map(s => ({ ...s, replay_session_id: response.state.replay_session_id }));
      }
    } else {
      situationDraft.value = null; handlePatchedGameState(response.state);
      moveHistory.value = []; currentSelections.value = null; lastMctsResults.value = null;
      reboundPreview.value = null;
    }
    syncPolicyProbsFromState(gameState.value);
  } catch (err) { situationError.value = err.message; }
  finally { situationBusy.value = false; }
}
function placeSituationPlayer({ cell, valid = true }) {
  if (!valid) { situationError.value = "Choose an empty hex inside the court."; return; }
  if (!situationDraft.value || situationBusy.value || situationSelected.value === null) return;
  const id = situationSelected.value;
  if (situationDraft.value.positions.some((p, i) => i !== id && p[0] === cell[0] && p[1] === cell[1])) {
    situationError.value = 'That hex is occupied. Choose an empty hex.'; return;
  }
  situationError.value = '';
  situationDraft.value = { ...situationDraft.value, positions: situationDraft.value.positions.map((p, i) => i === id ? [...cell] : p) };
}
const situationPreview = computed(() => {
  if (!situationDraft.value) return null;
  const d = situationDraft.value, a = gameState.value.team_a_ids, b = gameState.value.team_b_ids;
  if (situationDiagnostics.value) return situationDiagnostics.value;
  return { ...gameState.value, ...d, offense_team: d.offense_team ? 'team_b' : 'team_a',
    offense_ids: d.offense_team ? b : a, defense_ids: d.offense_team ? a : b,
    last_action_results: {}, policy_probabilities: null, state_values: null,
    ep_by_player: null, ball_handler_shot_probability: null, action_mask: null, obs: null, obs_tokens: null,
    pass_steal_probabilities: null, action_values: null,
    ball_position: d.positions[d.ball_holder], actions_taken: null };
});

const showGhostTrails = ref(true);
const policyProbs = ref(null);   // For AI suggestions
const templateSandboxMode = ref(false);
const musicAudioRef = ref(null);
const MUSIC_ENABLED_STORAGE_KEY = 'basketworld-dev-music-enabled';
const MUSIC_VOLUME_STORAGE_KEY = 'basketworld-dev-music-volume';

function storedMusicEnabled() {
  try {
    const raw = window.localStorage.getItem(MUSIC_ENABLED_STORAGE_KEY);
    return raw === null ? true : raw === 'true';
  } catch (_) {
    return true;
  }
}

function storedMusicVolume() {
  try {
    const stored = window.localStorage.getItem(MUSIC_VOLUME_STORAGE_KEY);
    if (stored === null || stored === '') return 0.45;
    const raw = Number(stored);
    return Number.isFinite(raw) ? Math.max(0, Math.min(1, raw)) : 0.45;
  } catch (_) {
    return 0.45;
  }
}

const musicEnabled = ref(storedMusicEnabled());
const musicVolume = ref(storedMusicVolume());

async function startBackgroundMusic() {
  const audio = musicAudioRef.value;
  if (!audio || !musicEnabled.value) return;
  audio.volume = musicVolume.value;
  try {
    await audio.play();
  } catch (err) {
    // A later direct click on the music control can retry if the browser did
    // not consider the game-start interaction sufficient to unlock audio.
    console.debug('[App] Background music is waiting for a user gesture:', err);
  }
}

function toggleBackgroundMusic() {
  musicEnabled.value = !musicEnabled.value;
  try {
    window.localStorage.setItem(MUSIC_ENABLED_STORAGE_KEY, String(musicEnabled.value));
  } catch (_) {}
  if (musicEnabled.value) {
    startBackgroundMusic();
  } else {
    musicAudioRef.value?.pause();
  }
}

function updateBackgroundMusicVolume(value) {
  const next = Math.max(0, Math.min(1, Number(value) || 0));
  musicVolume.value = next;
  if (musicAudioRef.value) musicAudioRef.value.volume = next;
  try {
    window.localStorage.setItem(MUSIC_VOLUME_STORAGE_KEY, String(next));
  } catch (_) {}
}

const playerDisplayNames = computed(() => {
  const ids = new Set([
    ...(gameState.value?.team_a_ids || []),
    ...(gameState.value?.team_b_ids || []),
    ...(gameState.value?.offense_ids || []),
    ...(gameState.value?.defense_ids || []),
  ].map(Number).filter(Number.isFinite));
  return Object.fromEntries(
    [...ids].map((playerId) => [playerId, gameState.value?.league_rosters?.players?.[playerId]?.name || playerSurnameForId(playerId)]),
  );
});

const playerJerseyNumbers = computed(() => {
  const ids = Object.keys(playerDisplayNames.value).map(Number);
  return Object.fromEntries(ids.map((playerId) => [playerId, String(gameState.value?.league_rosters?.players?.[playerId]?.jersey_number ?? playerId)]));
});

function hasAnyProbabilities(probsByPlayer) {
  if (!probsByPlayer) return false;
  const values = Object.values(probsByPlayer);
  for (const probs of values) {
    if (!Array.isArray(probs)) continue;
    for (const raw of probs) {
      const p = Number(raw);
      if (Number.isFinite(p) && p > 0) return true;
    }
  }
  return false;
}

function syncPolicyProbsFromState(state) {
  const snapshotProbs = state?.policy_probabilities;
  policyProbs.value = hasAnyProbabilities(snapshotProbs) ? snapshotProbs : null;
}

function getRandomStartTemplateOptionsFromControls() {
  const controls = controlsRef.value;
  return controls?.getRandomStartTemplateOptions?.()
    || controls?.getRandomSelfPlayStartTemplateOptions?.()
    || null;
}

async function applyStartTemplateOptionsToCurrentState(options) {
  if (!options?.templateId) return false;
  const response = await applyStartTemplate(
    options.templateId,
    options.mirrored ?? null,
    true,
    options.seed ?? null,
  );
  if (!response?.state) {
    throw new Error(response?.message || 'Failed to apply random start template.');
  }
  gameState.value = response.state;
  if (gameHistory.value.length > 0) {
    gameHistory.value[gameHistory.value.length - 1] = cloneState(response.state);
  } else {
    gameHistory.value = [cloneState(response.state)];
  }
  syncPolicyProbsFromState(response.state);
  clearReboundPreview();
  currentSelections.value = null;
  userSelections.value = {};
  return true;
}

const isLoading = ref(false);
const error = ref(null);
const initialSetup = ref(null);
const activePlayerId = ref(null);
const shotAccumulator = ref({});
const reboundAccumulator = ref({});
const positioningAccumulator = ref({});
const reboundHeatmapEnabled = ref(false);
const positioningHeatmapEnabled = ref(false);
const positioningHeatmapKind = ref('offense_non_shooter');
const reboundHeatmapKind = ref('targets');
const reboundHeatmapPlayer = ref('all');
const selectedReboundShotKey = ref('');
const selectedReboundShotKeys = ref([]);
const isReboundMultiSelecting = ref(false);
const playbookAnalysis = ref(null);
const selectedPlaybookIntent = ref(null);
const playbookShowPlayerPaths = ref(true);
const playbookShowBallPaths = ref(true);
const playbookShowPassPaths = ref(false);
const playbookShowShotHeatmap = ref(true);
const playbookPlayerFilter = ref('all');
const evalVisualizationTeam = ref('player');
const shotChartTarget = ref('team');
const assistLinksByPair = ref({});
const assistLinksByType = ref({ dunk: {}, two: {}, three: {} });
const passLinksByPair = ref({});
const completedPassLinksByPair = ref({});
const potentialAssistLinksByPair = ref({});
const potentialAssistLinksByType = ref({ dunk: {}, two: {}, three: {} });
const sankeyFlowMode = ref('assisted');
const sankeyShotType = ref('all');
const reboundPreviewEnabled = ref(false);
const showLastReboundDistribution = ref(false);
const reboundPreview = ref(null);
const reboundPreviewLoading = ref(false);
const reboundPreviewError = ref(null);
const reboundPreviewParams = ref({
  targetTemperature: 1.0,
  targetUniformMix: 0.0,
  targetDistanceWeight: 1.0,
  winnerTemperature: 1.0,
});

const ASSIST_SHOT_TYPES = ['dunk', 'two', 'three'];

const REBOUND_REASON_LABELS = {
  disabled: 'Disabled',
  game_not_initialized: 'Game not initialized',
  ball_holder_unavailable: 'No current ball holder is available',
  terminal_not_missed_shot: 'Last terminal event was not a missed shot',
  last_terminal_shot_was_made: 'Last terminal shot was made',
  fitted_table_missing: 'Fitted rebound table not found',
  missing_positions: 'Missing player positions',
  position_outside_rebound_table_court: 'Current court/positions do not match rebound table',
  shooter_position_unavailable: 'Shooter position unavailable',
};

function clearReboundPreview() {
  reboundPreview.value = null;
  reboundPreviewError.value = null;
  reboundPreviewLoading.value = false;
}

function reboundPct(value, digits = 1) {
  const num = Number(value);
  if (!Number.isFinite(num)) return '0.0%';
  return `${(Math.max(0, Math.min(1, num)) * 100).toFixed(digits)}%`;
}

function reboundReasonLabel(reason) {
  const key = String(reason || '').trim();
  return REBOUND_REASON_LABELS[key] || key || 'No rebound preview available';
}

function reboundTeamLabel(team) {
  const normalized = String(team || '').toLowerCase();
  if (normalized === 'offense') return 'O';
  if (normalized === 'defense') return 'D';
  return 'P';
}

function reboundPlayerLabel(player) {
  if (!player || player.player_id === undefined || player.player_id === null) return 'N/A';
  return `${reboundTeamLabel(player.team)}${player.player_id}`;
}

const reboundPreviewWinnerRows = computed(() => {
  const rows = Array.isArray(reboundPreview.value?.winner_probs) ? reboundPreview.value.winner_probs : [];
  return rows.slice().sort((a, b) => Number(b?.conditional_prob || 0) - Number(a?.conditional_prob || 0));
});

const reboundPreviewStatusText = computed(() => {
  if (reboundPreviewLoading.value) return 'Computing rebound preview...';
  if (reboundPreviewError.value) return reboundPreviewError.value;
  if (reboundPreview.value?.available) return '';
  return reboundReasonLabel(reboundPreview.value?.reason);
});

async function refreshReboundPreview() {
  // The backend remains at the live edge during playback. Historical
  // diagnostics are recomputed only after opening that frame as a Situation.
  if (!reboundPreviewEnabled.value || !gameState.value || gameState.value.fast_mode || isManualStepping.value || isReplaying.value) {
    clearReboundPreview();
    return;
  }
  const requestedState = gameState.value;
  reboundPreviewLoading.value = true;
  reboundPreviewError.value = null;
  try {
    const params = reboundPreviewParams.value || {};
    const preview = await getReboundPreview({
      enabled: true,
      target_temperature: Number(params.targetTemperature ?? 1.0),
      target_uniform_mix: Number(params.targetUniformMix ?? 0.0),
      target_distance_weight: Number(params.targetDistanceWeight ?? 1.0),
      winner_temperature: Number(params.winnerTemperature ?? 1.0),
    });
    if (requestedState === gameState.value && !isManualStepping.value && !isReplaying.value) reboundPreview.value = preview;
  } catch (err) {
    reboundPreview.value = null;
    reboundPreviewError.value = err?.message || 'Failed to compute rebound preview';
  } finally {
    reboundPreviewLoading.value = false;
  }
}

function emptyAssistLinkTypeMap() {
  return { dunk: {}, two: {}, three: {} };
}

function parseAssistLinkKey(rawKey) {
  const match = String(rawKey ?? '').match(/^\s*(-?\d+)\s*->\s*(-?\d+)\s*$/);
  if (!match) return null;
  const source = Number(match[1]);
  const target = Number(match[2]);
  if (!Number.isFinite(source) || !Number.isFinite(target)) return null;
  return { source, target };
}

function normalizeAssistLinkMap(rawMap) {
  if (!rawMap || typeof rawMap !== 'object') return {};
  const out = {};
  for (const [rawKey, rawCount] of Object.entries(rawMap)) {
    const parsed = parseAssistLinkKey(rawKey);
    if (!parsed) continue;
    const count = Number(rawCount);
    if (!Number.isFinite(count) || count <= 0) continue;
    const key = `${parsed.source}->${parsed.target}`;
    out[key] = (out[key] || 0) + count;
  }
  return out;
}

function normalizeAssistLinkMapByType(rawByType) {
  const out = emptyAssistLinkTypeMap();
  if (!rawByType || typeof rawByType !== 'object') return out;
  for (const shotType of ASSIST_SHOT_TYPES) {
    out[shotType] = normalizeAssistLinkMap(rawByType[shotType]);
  }
  return out;
}

function hasPositiveLinkCount(rawMap) {
  if (!rawMap || typeof rawMap !== 'object') return false;
  for (const value of Object.values(rawMap)) {
    if (Number(value) > 0) return true;
  }
  return false;
}

const teamNames = computed(() => teamDisplayNames(gameState.value));
const selectedEvalTeamLabel = computed(() => teamNames.value[evalVisualizationTeam.value === 'ai' ? 'ai' : 'player']);

const selectedEvalTeamPlayerIds = computed(() => stableEvalTeamIds(
  gameState.value,
  evalVisualizationTeam.value,
  perPlayerEvalStats.value,
));

const shotAccumulatorForBoard = computed(() => {
  if (shotChartTarget.value === 'team' || !shotChartTarget.value) {
    const teamChart = aggregatePlayerShotCharts(
      perPlayerEvalStats.value,
      selectedEvalTeamPlayerIds.value,
    );
    if (Object.keys(teamChart).length > 0) return teamChart;
    return evalVisualizationTeam.value === 'player' ? (shotAccumulator.value || {}) : {};
  }
  if (String(shotChartTarget.value).startsWith('intent:')) {
    const intentKey = String(shotChartTarget.value).slice('intent:'.length);
    const stats = perIntentEvalStats.value?.[intentKey];
    if (!stats || !stats.shot_chart) return shotAccumulator.value || {};
    const converted = {};
    for (const [key, vals] of Object.entries(stats.shot_chart || {})) {
      if (!Array.isArray(vals) || vals.length < 2) continue;
      const [att, mk] = vals;
      converted[key] = [Number(att) || 0, Number(mk) || 0];
    }
    return converted;
  }
  const pid = Number(shotChartTarget.value);
  const stats = perPlayerEvalStats.value?.[pid] || perPlayerEvalStats.value?.[String(pid)];
  if (!stats || !stats.shot_chart) return shotAccumulator.value || {};
  const converted = {};
  for (const [key, vals] of Object.entries(stats.shot_chart || {})) {
    if (!Array.isArray(vals) || vals.length < 2) continue;
    const [att, mk] = vals;
    converted[key] = [Number(att) || 0, Number(mk) || 0];
  }
  return converted;
});
// Reflect the actions being applied on each step to keep UI tabs in sync during self-play
const currentSelections = ref(null);
// Track user-selected actions for display on game board
const userSelections = ref({});
const isSelfPlaying = ref(false);
const selfPlayStarting = ref(false);
const selfPlayLoadingMessage = ref('');
// The self-play token stops a loop that is waiting on a request. The game
// token prevents an old loop response from overwriting a newly-created board.
let selfPlaySessionId = 0;
let gameSessionId = 0;
const canReplay = ref(false);
const isReplaying = ref(false);
const isReplayPaused = ref(false);
// For manual stepping through replay
const replayStates = ref([]);
const currentStepIndex = ref(0);
const isManualStepping = ref(false);
const liveReplay = ref(false), transportBusy = ref(false);
const transportPlaying = computed(() => isSelfPlaying.value || selfPlayStarting.value || (isReplaying.value && !isReplayPaused.value));
const recordedAttention = ref(null);
let attentionRequestVersion = 0, attentionTimer = null;
const controlsGameState = computed(() => {
  if (situationPreview.value) return situationPreview.value;
  const state = gameState.value;
  if (!state?.fast_mode) return state;
  return { ...state, obs_tokens: recordedAttention.value?.frameId === state.situation_frame_id
    && !transportPlaying.value ? recordedAttention.value.tokens : null };
});

const canTransportBack = computed(() => (isManualStepping.value || isReplaying.value)
  ? currentStepIndex.value > 0 : gameHistory.value.length > 1);
const canTransportForward = computed(() => (isManualStepping.value || isReplaying.value)
  ? currentStepIndex.value < replayStates.value.length - 1 || (liveReplay.value && !gameState.value?.done)
  : Boolean(gameState.value && !gameState.value.done));
const timelineStates = computed(() => (isManualStepping.value || isReplaying.value) ? replayStates.value : gameHistory.value);
const timelineIndex = computed(() => (isManualStepping.value || isReplaying.value) ? currentStepIndex.value : Math.max(0, timelineStates.value.length - 1));
const timelineEvents = computed(() => timelineStates.value.flatMap((state, index, states) => {
  if (!index) return [];
  const events = playByPlayForStep(state, states[index - 1], playerDisplayNames.value)
    .filter(e => ['violation', 'turnover', 'steal', 'shot', 'block'].includes(e.kind));
  return events.length ? [{ index, title: events.map(e => `${e.clock} · ${e.event}`).join('\n'), kind: events[0].kind }] : [];
}));
function timelineClock(seconds) {
  if (seconds === null || seconds === undefined || !Number.isFinite(Number(seconds))) return '—';
  const s = Math.max(0, Math.floor(Number(seconds)));
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`;
}
let timelineTarget = null;
async function scrubTimeline(index) {
  if (situationActive.value || situationBusy.value || isStepRunning.value) return;
  timelineTarget = Number(index);
  if (transportBusy.value) return;
  transportBusy.value = true;
  const session = gameSessionId;
  stopSelfPlay();
  if (isReplaying.value) { cancelReplayAnimation(); isManualStepping.value = true; }
  try {
    await waitForGameRequests();
    if (session !== gameSessionId) return;
    if (!isManualStepping.value) await handleManualReplay(false, true);
    if (session === gameSessionId && timelineTarget !== null) applyReplayStateAtIndex(timelineTarget);
  } catch (err) { error.value = err.message; }
  finally { timelineTarget = null; transportBusy.value = false; }
}
function jumpToTimelineEvent(index) {
  if (transportPlaying.value || transportBusy.value || situationActive.value || situationBusy.value || isStepRunning.value) return;
  void scrubTimeline(index);
}
// Force remount of PlayerControls to clear internal state between games
const controlsKey = ref(0);
const controlsRef = ref(null);
const tabsMountEl = ref(null);
const attentionMountEl = ref(null);
const gameBoardRef = ref(null);
const threeBoardActive = computed(() => Boolean(gameBoardRef.value?.isThreeActive()));
const phiRef = vueRef(null);

// Player AI pre-selects actions for the user-controlled team; the opponent
// remains AI-controlled in either mode.
const aiMode = ref(true);
const playerDeterministic = ref(false);
const opponentDeterministic = ref(true);
const showOpponentActions = ref(false);
const fastSelfPlayMode = ref(true);
const fastSelfPlayWarming = ref(false);
// Target wall-clock interval between visible self-play steps. The loop below
// subtracts request/render work so 1,000 ms means one second per step, rather
// than one second plus backend compute time.
const selfPlaySpeedOverrideMs = ref(null);
const selfPlayStepIntervalMs = computed({
  get: () => selfPlaySpeedOverrideMs.value ?? (threeBoardActive.value ? DEFAULT_3D_STEP_DURATION_MS : 250),
  set: value => { selfPlaySpeedOverrideMs.value = value; },
});
const activeFastSelfPlay = ref(false);
const fastSelfPlayActive = computed(() => activeFastSelfPlay.value && (selfPlayStarting.value || isSelfPlaying.value));
let fastSelfPlayStatusPollTimer = null;

// Shared move tracking between manual and AI play
const moveHistory = ref([]);

// Track whether a shot-clock adjustment request is in flight
const isShotClockUpdating = ref(false);
const isPolicySwapping = ref(false);
const policyOptions = ref([]);
const policiesLoading = ref(false);
const policyLoadError = ref(null);
let replayAnimationRunId = 0;
const mctsOptionsForStep = ref(null);
const lastMctsResults = ref(null);
const persistUseMcts = ref(false);
const isMctsStepRunning = ref(false);
const isStepRunning = ref(false);
watch([gameState, transportPlaying, isStepRunning, situationDraft, situationBusy], () => {
  const version = ++attentionRequestVersion;
  clearTimeout(attentionTimer);
  recordedAttention.value = null;
  const state = gameState.value, session = gameSessionId;
  if (!state?.fast_mode || !state.situation_frame_id || transportPlaying.value || isStepRunning.value || situationDraft.value || situationBusy.value) return;
  const frameId = state.situation_frame_id;
  attentionTimer = setTimeout(async () => {
    try {
      await waitForGameRequests();
      if (version !== attentionRequestVersion || session !== gameSessionId) return;
      const tokens = await getRecordedAttention(frameId);
      if (version === attentionRequestVersion && session === gameSessionId && !transportPlaying.value && gameState.value?.situation_frame_id === frameId) {
        recordedAttention.value = { frameId, tokens };
      }
    } catch (err) { console.warn('[App] Recorded attention unavailable:', err); }
  }, 150);
});
const isBallHolderUpdating = ref(false);
let moveNoteCounter = 0;

function getNextTurnNumber() {
  return moveHistory.value.filter(m => !m?.isNoteRow).length + 1;
}

async function refreshPolicyOptions(runId) {
  if (!runId) {
    policyOptions.value = [];
    policyLoadError.value = null;
    policiesLoading.value = false;
    return;
  }

  policiesLoading.value = true;
  policyLoadError.value = null;

  try {
    const result = await listPolicies(runId);
    policyOptions.value = Array.isArray(result?.unified) ? result.unified : [];
  } catch (err) {
    policyOptions.value = [];
    policyLoadError.value = err?.message || 'Failed to load policies';
  } finally {
    policiesLoading.value = false;
  }
}

// Current shot clock for highlighting in moves table
const currentShotClock = computed(() => {
  if (!gameState.value || gameState.value.shot_clock === undefined) {
    return null;
  }
  // Highlight the row with actions for the CURRENT board state
  // Board shows post-action, so highlight matching board value
  // (which represents the next actions to be taken)
  return gameState.value.shot_clock;
});

const pressureExposure = computed(() => {
  let total = 0;
  for (const move of moveHistory.value) {
    if (!move || move.isEndRow) continue;
    const pressure = move.actionResults?.defender_pressure;
    if (!pressure) continue;
    for (const info of Object.values(pressure)) {
      const val = Number(info?.total_pressure_prob);
      if (Number.isFinite(val)) {
        total += val;
      }
    }
  }
  return total;
});

// Evaluation mode state
const isEvaluating = ref(false);
const evalNumEpisodes = ref(100);
const evalProgress = ref({
  running: false,
  completed: 0,
  total: 0,
  fraction: 0,
  status: 'idle',
  error: null,
});
let evalProgressPollHandle = null;
const defaultEvalConfig = () => ({
  mode: 'default',
  placementEditing: false,
  positions: [],
  ballHolder: null,
  shootingMode: 'random',
  skills: { layup: [], three_pt: [], dunk: [] },
  playerSkillsPinned: false,
  playerSkills: {},
  playerSkillsSource: '',
  reboundSkills: [],
  reboundSkillsPinned: false,
  reboundSkillSampling: {
    mode: 'model',
    std: 1.0,
    targetEdge: 0.0,
    tolerance: 0.25,
    maxAttempts: 5000,
  },
  showReboundSkillsOnBoard: false,
  randomizeOffensePermutation: false,
  actionModeMatrix: false,
  intentSelectionMode: 'learned_sample',
  startTemplateMode: 'checkpoint',
  startTemplateProb: 1.0,
  startTemplateJitterScale: 0.0,
  startTemplateMirrorProb: 0.0,
  envOverrides: {},
});
const defaultTemplateAuthoringConfig = () => ({
  positions: [],
  ballHolder: null,
  templateId: 'new_template',
  weight: 1.0,
  mirrorable: true,
  shotClock: 24,
  jitterByPlayer: {},
  roleByPlayer: {},
});
const evalConfig = ref(defaultEvalConfig());
const templateConfig = ref(defaultTemplateAuthoringConfig());
const perPlayerEvalStats = ref({});
const perIntentEvalStats = ref({});
const placementPassPreview = ref({});
const passLabBoardConfig = ref({ active: false, positions: [], ballHolder: null, passProbs: {} });
const isEvalPlacementMode = computed(() => !situationActive.value && evalConfig.value.mode === 'custom');
const isTemplatePlacementMode = computed(() => !situationActive.value && activeControlsTab.value === 'template');
const isPassLabPlacementMode = computed(() => !situationActive.value && activeControlsTab.value === 'pass_lab' && Boolean(passLabBoardConfig.value?.active));
const isBoardEditingMode = computed(() => !situationActive.value && (isEvalPlacementMode.value || isTemplatePlacementMode.value || isPassLabPlacementMode.value));
const boardPlacementEditable = computed(() => {
  if (isTemplatePlacementMode.value || isPassLabPlacementMode.value) return true;
  return Boolean(evalConfig.value.placementEditing);
});
const boardPlacementPositions = computed(() => {
  if (isTemplatePlacementMode.value) return templateConfig.value.positions;
  if (isPassLabPlacementMode.value) return passLabBoardConfig.value.positions || [];
  return evalConfig.value.positions;
});
const boardPlacementBallHolder = computed(() => {
  if (isTemplatePlacementMode.value) return templateConfig.value.ballHolder;
  if (isPassLabPlacementMode.value) return passLabBoardConfig.value.ballHolder;
  return evalConfig.value.ballHolder;
});
const boardPlacementPassProbs = computed(() => {
  if (isPassLabPlacementMode.value) return passLabBoardConfig.value.passProbs || {};
  if (isTemplatePlacementMode.value) return {};
  return placementPassPreview.value;
});
const boardReboundSkillOverrides = computed(() => {
  if (situationActive.value) return {};
  if (!evalConfig.value.showReboundSkillsOnBoard) return {};
  const values = Array.isArray(evalConfig.value.reboundSkills) ? evalConfig.value.reboundSkills : [];
  if (!values.length || !gameState.value) return {};
  const ids = [
    ...(Array.isArray(gameState.value.offense_ids) ? gameState.value.offense_ids : []),
    ...(Array.isArray(gameState.value.defense_ids) ? gameState.value.defense_ids : []),
  ];
  const out = {};
  ids.forEach((pid, idx) => {
    const numeric = Number(values[idx] ?? 0);
    if (Number.isFinite(numeric)) out[String(pid)] = numeric;
  });
  return out;
});
const boardShowCoordinates = computed(() => (
  isTemplatePlacementMode.value
  || isPassLabPlacementMode.value
  || sourceHeatmapEnabled.value
  // A live rebound overlay supplies the outcome animation only; it should not
  // turn on the board-editing coordinate labels.
  || Boolean(boardReboundTargetOverlay.value && boardReboundTargetOverlay.value.source !== 'live_rebound_step')
));
const boardDisableBackendValueFetches = computed(() => (
  Boolean(situationDraft.value) || situationBusy.value
  || fastSelfPlayActive.value || Boolean(gameState.value?.fast_mode)
  || isPlaybookBoardPreviewActive.value
  || isTemplatePlacementMode.value
  || isPassLabPlacementMode.value
));
const activeControlsTab = ref('controls');
const reboundHeatmapPlayerOptions = computed(() => {
  const opts = [{ label: 'All players', value: 'all' }];
  const offenseIds = Array.isArray(gameState.value?.offense_ids) ? gameState.value.offense_ids : [];
  const defenseIds = Array.isArray(gameState.value?.defense_ids) ? gameState.value.defense_ids : [];
  offenseIds.forEach((pid, idx) => opts.push({ label: `O${idx} Player ${pid}`, value: String(pid) }));
  defenseIds.forEach((pid, idx) => opts.push({ label: `D${idx} Player ${pid}`, value: String(pid) }));
  return opts;
});
const reboundHeatmapSelectedPlayerLabel = computed(() => {
  const selected = String(reboundHeatmapPlayer.value || 'all');
  const found = reboundHeatmapPlayerOptions.value.find((opt) => opt.value === selected);
  return found?.label || 'All players';
});
watch(reboundHeatmapPlayerOptions, (options) => {
  const selected = String(reboundHeatmapPlayer.value || 'all');
  if (!options.some((opt) => opt.value === selected)) reboundHeatmapPlayer.value = 'all';
});
watch(reboundHeatmapEnabled, (enabled) => {
  if (enabled && positioningHeatmapEnabled.value) {
    positioningHeatmapEnabled.value = false;
    clearSelectedReboundShot();
  }
});
watch(positioningHeatmapEnabled, (enabled) => {
  if (enabled && reboundHeatmapEnabled.value) {
    reboundHeatmapEnabled.value = false;
    clearSelectedReboundShot();
  }
});
const shotChartOptions = computed(() => {
  const opts = [{ label: 'Team total', value: 'team' }];
  selectedEvalTeamPlayerIds.value.forEach((pid) => {
    const surname = playerDisplayNames.value?.[pid] || playerSurnameForId(pid);
    opts.push({
      label: surname ? `${surname} #${pid}` : `Player ${pid}`,
      value: String(pid),
    });
  });
  if (evalVisualizationTeam.value !== 'player') return opts;
  Object.keys(perIntentEvalStats.value || {})
    .sort((a, b) => {
      if (a === 'none') return 1;
      if (b === 'none') return -1;
      return Number(a) - Number(b);
    })
    .forEach((intentKey) => {
      if (intentKey === 'none') {
        opts.push({ label: 'No intent', value: 'intent:none' });
        return;
      }
      const idx = Number(intentKey);
      if (!Number.isFinite(idx)) return;
      opts.push({
        label: formatPlayLabel(idx, gameState.value?.play_name_map),
        value: `intent:${intentKey}`,
      });
    });
  return opts;
});
watch(evalVisualizationTeam, () => {
  shotChartTarget.value = 'team';
});
const hasShotChartData = computed(
  () => !!shotAccumulator.value && Object.keys(shotAccumulator.value).length > 0,
);
const hasReboundHeatmapData = computed(
  () => !!reboundAccumulator.value && Object.keys(reboundAccumulator.value).length > 0,
);
const showReboundHeatmapSelector = computed(
  () => !isBoardEditingMode.value && hasReboundHeatmapData.value,
);
const hasPositioningHeatmapData = computed(
  () => !!positioningAccumulator.value && Object.keys(positioningAccumulator.value).length > 0,
);
const showPositioningHeatmapSelector = computed(
  () => !isBoardEditingMode.value && hasPositioningHeatmapData.value,
);
const positioningAdvantageMode = computed(() => (
  positioningHeatmapEnabled.value && String(positioningHeatmapKind.value || '') === 'source_advantage'
));
const sourceHeatmapNeedsSelection = computed(() => (
  reboundHeatmapEnabled.value
  || (positioningHeatmapEnabled.value && !positioningAdvantageMode.value)
));
const sourceHeatmapEnabled = computed(() => !situationActive.value && (sourceHeatmapNeedsSelection.value || positioningAdvantageMode.value));
const reboundHeatmapSourceAccumulator = computed(() => {
  const out = {};
  for (const [key, bucket] of Object.entries(reboundAccumulator.value || {})) {
    const total = Number(bucket?.total || 0);
    if (total > 0) out[key] = [total, 0];
  }
  return out;
});
const positioningHeatmapSourceAccumulator = computed(() => {
  const out = {};
  for (const [key, bucket] of Object.entries(positioningAccumulator.value || {})) {
    const total = Number(bucket?.total || 0);
    if (total > 0) out[key] = [total, 0];
  }
  return out;
});
const selectedReboundShotKeysDisplay = computed(() => (
  Array.isArray(selectedReboundShotKeys.value) ? selectedReboundShotKeys.value : []
));
const selectedReboundShotLabel = computed(() => {
  const keys = selectedReboundShotKeysDisplay.value;
  if (keys.length === 0) return '';
  if (keys.length === 1) return keys[0];
  return `${keys.length} sources`;
});
function addReboundCounts(target, source) {
  for (const [key, value] of Object.entries(source || {})) {
    const count = Number(value || 0);
    if (!Number.isFinite(count) || count <= 0) continue;
    target[key] = (target[key] || 0) + count;
  }
}
function addReboundPlayerCounts(target, source) {
  for (const [playerId, sourceMap] of Object.entries(source || {})) {
    if (!target[playerId]) target[playerId] = {};
    addReboundCounts(target[playerId], sourceMap);
    if (Object.keys(target[playerId]).length === 0) delete target[playerId];
  }
}
const selectedReboundHeatmapBucket = computed(() => {
  const keys = selectedReboundShotKeysDisplay.value.filter((key) => reboundAccumulator.value?.[key]);
  if (keys.length === 0) return null;
  if (keys.length === 1) return reboundAccumulator.value[keys[0]];
  const bucket = {
    total: 0,
    targets: {},
    targetOffensive: {},
    rebounders: {},
    rebounderOffensive: {},
    targetsByPlayer: {},
    targetOffensiveByPlayer: {},
    reboundersByPlayer: {},
    rebounderOffensiveByPlayer: {},
    targetChancesByPlayer: {},
    rebounderChancesByPlayer: {},
  };
  for (const key of keys) {
    const src = reboundAccumulator.value[key] || {};
    bucket.total += Number(src.total || 0);
    addReboundCounts(bucket.targets, src.targets);
    addReboundCounts(bucket.targetOffensive, src.targetOffensive);
    addReboundCounts(bucket.rebounders, src.rebounders);
    addReboundCounts(bucket.rebounderOffensive, src.rebounderOffensive);
    addReboundPlayerCounts(bucket.targetsByPlayer, src.targetsByPlayer);
    addReboundPlayerCounts(bucket.targetOffensiveByPlayer, src.targetOffensiveByPlayer);
    addReboundPlayerCounts(bucket.reboundersByPlayer, src.reboundersByPlayer);
    addReboundPlayerCounts(bucket.rebounderOffensiveByPlayer, src.rebounderOffensiveByPlayer);
    addReboundPlayerCounts(bucket.targetChancesByPlayer, src.targetChancesByPlayer);
    addReboundPlayerCounts(bucket.rebounderChancesByPlayer, src.rebounderChancesByPlayer);
  }
  return bucket;
});
const boardEvalReboundOverlay = computed(() => {
  if (!reboundHeatmapEnabled.value || isReboundMultiSelecting.value || selectedReboundShotKeysDisplay.value.length === 0) return null;
  const bucket = selectedReboundHeatmapBucket.value;
  if (!bucket) return null;
  const mapName = reboundHeatmapKind.value === 'rebounders' ? 'rebounders' : 'targets';
  const selectedPlayer = String(reboundHeatmapPlayer.value || 'all');
  const hasPlayerFilter = selectedPlayer !== 'all';
  const aggregateMap = bucket[mapName] || {};
  const rawMap = hasPlayerFilter
    ? (mapName === 'rebounders'
      ? (bucket.reboundersByPlayer?.[selectedPlayer] || {})
      : (bucket.targetsByPlayer?.[selectedPlayer] || {}))
    : aggregateMap;
  const chanceMap = hasPlayerFilter
    ? (mapName === 'rebounders'
      ? (bucket.rebounderChancesByPlayer?.[selectedPlayer] || {})
      : (bucket.targetChancesByPlayer?.[selectedPlayer] || {}))
    : {};
  const offensiveMap = hasPlayerFilter
    ? (mapName === 'rebounders'
      ? (bucket.rebounderOffensiveByPlayer?.[selectedPlayer] || {})
      : (bucket.targetOffensiveByPlayer?.[selectedPlayer] || {}))
    : (mapName === 'rebounders' ? (bucket.rebounderOffensive || {}) : (bucket.targetOffensive || {}));
  const total = Object.values(rawMap).reduce((sum, val) => sum + Number(val || 0), 0);
  const chanceTotal = Object.values(chanceMap).reduce((sum, val) => sum + Number(val || 0), 0);
  const aggregateTotal = Object.values(aggregateMap).reduce((sum, val) => sum + Number(val || 0), 0);
  const offensiveTotal = Object.values(offensiveMap).reduce((sum, val) => sum + Number(val || 0), 0);
  if (total <= 0) return null;
  const targetCells = Object.entries(rawMap)
    .map(([key, count]) => {
      const [qStr, rStr] = String(key).split(',');
      const q = Number(qStr);
      const r = Number(rStr);
      const c = Number(count || 0);
      if (!Number.isFinite(q) || !Number.isFinite(r) || c <= 0) return null;
      const offensiveCount = Number(offensiveMap[key] || 0);
      const chanceCount = Number(chanceMap[key] || 0);
      return {
        q,
        r,
        prob: c / total,
        count: c,
        chance_count: hasPlayerFilter ? chanceCount : null,
        offensive_count: offensiveCount,
        orb_pct: hasPlayerFilter ? null : (c > 0 ? offensiveCount / c : 0),
        rebound_rate_label: hasPlayerFilter && chanceCount > 0
          ? `REB ${(c / chanceCount * 100).toFixed(0)}%`
          : null,
      };
    })
    .filter(Boolean);
  const kindLabel = mapName === 'rebounders' ? 'rebounder location' : 'catch target';
  const playerLabel = hasPlayerFilter ? ` | ${reboundHeatmapSelectedPlayerLabel.value}` : '';
  return {
    available: true,
    source: 'eval_rebound_heatmap',
    title: `Eval rebounds from ${selectedReboundShotLabel.value} | ${kindLabel}${playerLabel}`,
    summary: hasPlayerFilter
      ? `${reboundHeatmapSelectedPlayerLabel.value} REB ${chanceTotal > 0 ? ((total / chanceTotal) * 100).toFixed(1) : '0.0'}% (${Math.round(total)}/${Math.round(chanceTotal)})`
      : `Total ORB ${((offensiveTotal / total) * 100).toFixed(1)}% (${Math.round(offensiveTotal)}/${Math.round(total)})`,
    target_cells: targetCells,
    shot: { player_id: null, shot_type: kindLabel },
  };
});
function sumCountMap(map) {
  return Object.values(map || {}).reduce((sum, val) => sum + Number(val || 0), 0);
}

const selectedPositioningHeatmapBucket = computed(() => {
  const keys = selectedReboundShotKeysDisplay.value.filter((key) => positioningAccumulator.value?.[key]);
  if (keys.length === 0) return null;
  if (keys.length === 1) return positioningAccumulator.value[keys[0]];
  const bucket = {
    total: 0,
    offense: {},
    offenseNonShooter: {},
    defense: {},
    shooter: {},
  };
  for (const key of keys) {
    const src = positioningAccumulator.value[key] || {};
    bucket.total += Number(src.total || 0);
    addReboundCounts(bucket.offense, src.offense);
    addReboundCounts(bucket.offenseNonShooter, src.offenseNonShooter);
    addReboundCounts(bucket.defense, src.defense);
    addReboundCounts(bucket.shooter, src.shooter);
  }
  return bucket;
});

function buildPositioningAdvantageCells() {
  const targetCells = [];
  let sourceCount = 0;
  let weightedAdvantageSum = 0;
  let shotWeightSum = 0;

  for (const [sourceKey, positionBucket] of Object.entries(positioningAccumulator.value || {})) {
    const [qStr, rStr] = String(sourceKey || '').split(',');
    const q = Number(qStr);
    const r = Number(rStr);
    if (!Number.isFinite(q) || !Number.isFinite(r)) continue;

    const reboundBucket = reboundAccumulator.value?.[sourceKey];
    const targetMap = reboundBucket?.targets || {};
    const targetTotal = sumCountMap(targetMap);
    if (targetTotal <= 0) continue;

    const offenseMap = positionBucket?.offenseNonShooter || {};
    const defenseMap = positionBucket?.defense || {};
    const offenseTotal = sumCountMap(offenseMap);
    const defenseTotal = sumCountMap(defenseMap);
    if (offenseTotal <= 0 || defenseTotal <= 0) continue;

    let advantage = 0;
    for (const [targetKey, rawCount] of Object.entries(targetMap)) {
      const targetCount = Number(rawCount || 0);
      if (!Number.isFinite(targetCount) || targetCount <= 0) continue;
      const targetProb = targetCount / targetTotal;
      const offenseProb = Number(offenseMap[targetKey] || 0) / offenseTotal;
      const defenseProb = Number(defenseMap[targetKey] || 0) / defenseTotal;
      advantage += targetProb * (offenseProb - defenseProb);
    }

    const shotCount = Number(positionBucket?.total || 0);
    if (!Number.isFinite(advantage) || Math.abs(advantage) <= 0) continue;
    if (shotCount > 0) {
      weightedAdvantageSum += advantage * shotCount;
      shotWeightSum += shotCount;
    }
    sourceCount += 1;
    targetCells.push({
      q,
      r,
      prob: Math.abs(advantage),
      signed_prob: advantage,
      count: Number.isFinite(shotCount) && shotCount > 0 ? shotCount : null,
      label: `${advantage >= 0 ? '+' : ''}${(advantage * 100).toFixed(1)}%`,
    });
  }

  return {
    targetCells,
    sourceCount,
    meanAdvantage: shotWeightSum > 0 ? weightedAdvantageSum / shotWeightSum : 0,
  };
}

const boardEvalPositioningOverlay = computed(() => {
  if (!positioningHeatmapEnabled.value) return null;
  const kind = String(positioningHeatmapKind.value || 'offense_non_shooter');

  if (kind === 'source_advantage') {
    const { targetCells, sourceCount, meanAdvantage } = buildPositioningAdvantageCells();
    if (targetCells.length === 0) return null;
    return {
      available: true,
      source: 'eval_positioning_advantage_heatmap',
      color_mode: 'diverging',
      title: 'Eval shot-source rebound positioning advantage',
      summary: `Target-weighted O-D near rebound targets | ${sourceCount} shot sources | mean ${meanAdvantage >= 0 ? '+' : ''}${(meanAdvantage * 100).toFixed(1)}%`,
      target_cells: targetCells,
      shot: { player_id: null, shot_type: 'positioning advantage' },
    };
  }

  if (isReboundMultiSelecting.value || selectedReboundShotKeysDisplay.value.length === 0) return null;
  const bucket = selectedPositioningHeatmapBucket.value;
  if (!bucket) return null;
  const offenseMap = bucket.offenseNonShooter || {};
  const defenseMap = bucket.defense || {};
  const totalShots = Number(bucket.total || 0);
  let targetCells = [];
  let titleKind = 'offense non-shooter density';
  let summary = '';

  if (kind === 'offense_minus_defense') {
    const offenseTotal = sumCountMap(offenseMap);
    const defenseTotal = sumCountMap(defenseMap);
    const keys = new Set([...Object.keys(offenseMap), ...Object.keys(defenseMap)]);
    targetCells = [...keys].map((key) => {
      const [qStr, rStr] = String(key).split(',');
      const q = Number(qStr);
      const r = Number(rStr);
      if (!Number.isFinite(q) || !Number.isFinite(r)) return null;
      const offenseProb = offenseTotal > 0 ? Number(offenseMap[key] || 0) / offenseTotal : 0;
      const defenseProb = defenseTotal > 0 ? Number(defenseMap[key] || 0) / defenseTotal : 0;
      const diff = offenseProb - defenseProb;
      if (Math.abs(diff) <= 0) return null;
      return {
        q,
        r,
        prob: Math.abs(diff),
        signed_prob: diff,
        count: null,
        label: `${diff >= 0 ? '+' : ''}${(diff * 100).toFixed(1)}%`,
      };
    }).filter(Boolean);
    titleKind = 'offense - defense density';
    summary = `O samples ${Math.round(offenseTotal)} | D samples ${Math.round(defenseTotal)} | ${Math.round(totalShots)} shots`;
  } else {
    const rawMap = kind === 'defense' ? defenseMap : offenseMap;
    const total = sumCountMap(rawMap);
    titleKind = kind === 'defense' ? 'defense density' : 'offense non-shooter density';
    summary = `${Math.round(total)} player-position samples from ${Math.round(totalShots)} shots`;
    targetCells = Object.entries(rawMap).map(([key, count]) => {
      const [qStr, rStr] = String(key).split(',');
      const q = Number(qStr);
      const r = Number(rStr);
      const c = Number(count || 0);
      if (!Number.isFinite(q) || !Number.isFinite(r) || c <= 0 || total <= 0) return null;
      return {
        q,
        r,
        prob: c / total,
        count: c,
      };
    }).filter(Boolean);
  }

  if (targetCells.length === 0) return null;
  return {
    available: true,
    source: 'eval_positioning_heatmap',
    color_mode: kind === 'offense_minus_defense' ? 'diverging' : 'density',
    title: `Eval positioning from ${selectedReboundShotLabel.value} | ${titleKind}`,
    summary,
    target_cells: targetCells,
    shot: { player_id: null, shot_type: titleKind },
  };
});

const hasAssistSankeyData = computed(
  () => hasPositiveLinkCount(assistLinksByPair.value)
    || hasPositiveLinkCount(potentialAssistLinksByPair.value)
    || hasPositiveLinkCount(passLinksByPair.value)
    || hasPositiveLinkCount(completedPassLinksByPair.value),
);
const showShotChartSelector = computed(
  () => !isBoardEditingMode.value && hasShotChartData.value,
);
const showSankeySelector = computed(
  () => !isBoardEditingMode.value && hasAssistSankeyData.value,
);
const boardShotChartLabel = computed(() =>
  hasShotChartData.value
    ? `${selectedEvalTeamLabel.value} • ${shotChartOptions.value.find((o) => o.value === shotChartTarget.value)?.label || ''}`
    : '',
);
const playbookIntentOptions = computed(() => {
  const panels = Array.isArray(playbookAnalysis.value?.panels) ? playbookAnalysis.value.panels : [];
  const playNameMap = playbookAnalysis.value?.play_name_map || gameState.value?.play_name_map || {};
  return panels
    .map((panel) => ({
      value: Number(panel.intent_index),
      label: formatPlayLabel(panel.intent_index, playNameMap, panel?.play_name),
    }))
    .filter((opt) => Number.isFinite(opt.value));
});
const playbookPlayerOptions = computed(() => {
  const offenseIds = Array.isArray(selectedPlaybookPanel.value?.base_state?.offense_ids)
    ? selectedPlaybookPanel.value.base_state.offense_ids
    : (Array.isArray(gameState.value?.offense_ids) ? gameState.value.offense_ids : []);
  return [
    { value: 'all', label: 'All offense' },
    ...offenseIds
      .map((rawId) => Number(rawId))
      .filter((pid) => Number.isFinite(pid))
      .map((pid) => ({ value: String(pid), label: `Player ${pid}` })),
  ];
});
const selectedPlaybookPanel = computed(() => {
  const panels = Array.isArray(playbookAnalysis.value?.panels) ? playbookAnalysis.value.panels : [];
  if (panels.length === 0) return null;
  const selected = Number(selectedPlaybookIntent.value);
  return panels.find((panel) => Number(panel.intent_index) === selected) || panels[0];
});
const isPlaybookBoardPreviewActive = computed(() =>
  !situationActive.value &&
  activeControlsTab.value === 'playbook'
  && !!selectedPlaybookPanel.value?.base_state
);
const playbookSummaryLabel = computed(() => {
  const panel = selectedPlaybookPanel.value;
  if (!panel) return '';
  const rollouts = Number(panel.num_rollouts || 0);
  const avgSteps = Number(panel.avg_steps || 0).toFixed(2);
  const avgPasses = Number(panel.avg_passes || 0).toFixed(2);
  const avgShots = Number(panel.avg_shots || 0).toFixed(2);
  const terminated = Math.round(Number(panel.terminated_rate || 0) * 100);
  return `${rollouts} rollouts • ${avgSteps} avg steps • ${avgPasses} avg passes • ${avgShots} avg shots • ${terminated}% terminated`;
});
const boardGameHistory = computed(() =>
  situationPreview.value ? [situationPreview.value] : isPlaybookBoardPreviewActive.value
    ? [selectedPlaybookPanel.value?.base_state].filter(Boolean)
    : gameHistory.value
);
const devPlayByPlay = computed(() => buildPlayByPlay(boardGameHistory.value, playerDisplayNames.value));
const boardPlaybookOverlay = computed(() =>
  isPlaybookBoardPreviewActive.value
    ? {
        ...(selectedPlaybookPanel.value || {}),
        display: {
          showPlayerPaths: Boolean(playbookShowPlayerPaths.value),
          showBallPaths: Boolean(playbookShowBallPaths.value),
          showPassPaths: Boolean(playbookShowPassPaths.value),
          showShotHeatmap: Boolean(playbookShowShotHeatmap.value),
          playerFilter: String(playbookPlayerFilter.value || 'all'),
        },
      }
    : null
);
const boardRenderKey = computed(() => {
  if (!isPlaybookBoardPreviewActive.value) return 'live';
  return [
    'playbook',
    String(selectedPlaybookIntent.value ?? 'none'),
    playbookShowPlayerPaths.value ? 'players1' : 'players0',
    playbookShowBallPaths.value ? 'ball1' : 'ball0',
    playbookShowPassPaths.value ? 'pass1' : 'pass0',
    playbookShowShotHeatmap.value ? 'shots1' : 'shots0',
    String(playbookPlayerFilter.value || 'all'),
  ].join('-');
});
const boardPolicyProbabilities = computed(() =>
  situationDraft.value ? situationDiagnostics.value?.raw_policy_probabilities || null : (isPlaybookBoardPreviewActive.value || isTemplatePlacementMode.value || isPassLabPlacementMode.value) ? null : gameState.value?.raw_policy_probabilities || null
);
const boardSelectedActionsDisplay = computed(() =>
  (isPlaybookBoardPreviewActive.value || isTemplatePlacementMode.value || isPassLabPlacementMode.value) ? {} : visibleBoardSelectedActions.value
);
function buildReboundTargetOverlayFromState(state) {
  const results = state?.last_action_results;
  const rebound = results?.rebound || (Array.isArray(results?.rebounds) ? results.rebounds[0] : null);
  if (!rebound || !rebound.attempt) return null;

  const targetProb = Number(rebound.target_prob);
  const target = Array.isArray(rebound.target) && rebound.target.length >= 2
    ? {
      q: Number(rebound.target[0]),
      r: Number(rebound.target[1]),
      prob: Number.isFinite(targetProb) ? targetProb : 1,
      index: rebound.target_cell_index ?? null,
    }
    : null;
  const targetCells = Array.isArray(rebound.target_cells)
    ? rebound.target_cells
      .map((cell) => ({
        q: Number(cell?.q),
        r: Number(cell?.r),
        prob: Number(cell?.prob),
        index: cell?.index ?? null,
      }))
      .filter((cell) => Number.isFinite(cell.q) && Number.isFinite(cell.r) && Number.isFinite(cell.prob) && cell.prob > 0)
    : [];
  const winnerId = Number(rebound.winner);
  const winnerProb = Number(rebound.winner_conditional_prob);
  const sampledWinner = Number.isFinite(winnerId)
    ? {
      player_id: winnerId,
      team: rebound.winner_team || null,
      conditional_prob: Number.isFinite(winnerProb) ? winnerProb : 1,
    }
    : null;
  if (!target || !sampledWinner) return null;

  return {
    available: true,
    source: 'live_rebound_step',
    target_cells: targetCells.length ? targetCells : [target],
    sampled_target: target,
    sampled_winner: sampledWinner,
    winner_probs: Array.isArray(rebound.winner_probs) ? rebound.winner_probs : [],
    shot: {
      player_id: rebound.shot_shooter,
      shot_type: rebound.offensive ? 'offensive rebound' : 'defensive rebound',
    },
  };
}

const visibleBoardStateForOverlay = computed(() => {
  const history = boardGameHistory.value;
  if (Array.isArray(history) && history.length > 0) {
    return history[history.length - 1];
  }
  return gameState.value;
});

const liveReboundTargetOverlay = computed(() => buildReboundTargetOverlayFromState(visibleBoardStateForOverlay.value));

const boardReboundTargetOverlay = computed(() => {
  if (situationActive.value) return situationDraft.value ? null : liveReboundTargetOverlay.value;
  if (isPlaybookBoardPreviewActive.value || isBoardEditingMode.value) return null;
  if (boardEvalPositioningOverlay.value) return boardEvalPositioningOverlay.value;
  if (boardEvalReboundOverlay.value) return boardEvalReboundOverlay.value;
  // Eval shot charts should not be hidden by a stale live rebound overlay from the current board state.
  if (hasShotChartData.value && !reboundPreviewEnabled.value) return null;
  if (disableTransitionsForCapture.value) {
    return liveReboundTargetOverlay.value;
  }
  if (reboundPreviewEnabled.value && reboundPreview.value?.available) return reboundPreview.value;
  return liveReboundTargetOverlay.value;
});
const boardShotAccumulatorDisplay = computed(() => {
  if (situationActive.value) return {};
  if (reboundHeatmapEnabled.value && (selectedReboundShotKeysDisplay.value.length === 0 || isReboundMultiSelecting.value)) {
    return reboundHeatmapSourceAccumulator.value;
  }
  if (positioningHeatmapEnabled.value && !positioningAdvantageMode.value && (selectedReboundShotKeysDisplay.value.length === 0 || isReboundMultiSelecting.value)) {
    return positioningHeatmapSourceAccumulator.value;
  }
  return (boardReboundTargetOverlay.value || isPlaybookBoardPreviewActive.value || isTemplatePlacementMode.value)
    ? {}
    : shotAccumulatorForBoard.value;
});
const initialControlsTab = computed(() =>
  templateSandboxMode.value ? 'template' : 'environment'
);
const boardShotChartLabelDisplay = computed(() => {
  if (situationActive.value) return '';
  if (reboundHeatmapEnabled.value && (selectedReboundShotKeysDisplay.value.length === 0 || isReboundMultiSelecting.value)) return 'Select shot source for rebound heatmap';
  if (positioningHeatmapEnabled.value && !positioningAdvantageMode.value && (selectedReboundShotKeysDisplay.value.length === 0 || isReboundMultiSelecting.value)) return 'Select shot source for positioning heatmap';
  return (boardReboundTargetOverlay.value || isPlaybookBoardPreviewActive.value) ? '' : boardShotChartLabel.value;
});

const selectedSankeyLinkMap = computed(() => {
  const rawFlowMode = String(sankeyFlowMode.value || 'assisted');
  const flowMode = ['potential', 'pass_attempts', 'completed_passes'].includes(rawFlowMode) ? rawFlowMode : 'assisted';
  const typeMode = ASSIST_SHOT_TYPES.includes(sankeyShotType.value) ? sankeyShotType.value : 'all';

  if (flowMode === 'pass_attempts') return passLinksByPair.value || {};
  if (flowMode === 'completed_passes') return completedPassLinksByPair.value || {};
  if (flowMode === 'potential') {
    if (typeMode === 'all') return potentialAssistLinksByPair.value || {};
    return potentialAssistLinksByType.value?.[typeMode] || {};
  }
  if (typeMode === 'all') return assistLinksByPair.value || {};
  return assistLinksByType.value?.[typeMode] || {};
});

const assistSankeyTitle = computed(() => {
  const flowLabel = sankeyFlowMode.value === 'potential'
    ? 'Potential Assist Flows (Missed)'
    : (sankeyFlowMode.value === 'pass_attempts'
      ? 'Pass Attempt Flows'
      : (sankeyFlowMode.value === 'completed_passes' ? 'Completed Pass Flows' : 'Assist Flows (Made)'));
  const typeLabel = sankeyShotType.value === 'all'
    ? 'All Shot Types'
    : (sankeyShotType.value === 'dunk'
      ? 'Dunks'
      : (sankeyShotType.value === 'two' ? '2PT' : '3PT'));
  return `${selectedEvalTeamLabel.value} • ${flowLabel} • ${typeLabel}`;
});
const assistSankeyTotalLabel = computed(() => {
  if (sankeyFlowMode.value === 'potential') return 'Potential assists (missed)';
  if (sankeyFlowMode.value === 'pass_attempts') return 'Pass attempts';
  if (sankeyFlowMode.value === 'completed_passes') return 'Completed passes';
  return 'Assisted makes';
});

const assistSankeyPlayerIds = computed(() => {
  const normalized = selectedEvalTeamPlayerIds.value;
  if (normalized.length > 0) {
    return normalized;
  }

  const fallback = new Set();
  for (const rawMap of [assistLinksByPair.value, potentialAssistLinksByPair.value, passLinksByPair.value, completedPassLinksByPair.value]) {
    for (const key of Object.keys(rawMap || {})) {
      const parsed = parseAssistLinkKey(key);
      if (!parsed) continue;
      fallback.add(parsed.source);
      fallback.add(parsed.target);
    }
  }
  return Array.from(fallback).sort((a, b) => a - b);
});

const assistSankeyLinks = computed(() => {
  const raw = selectedSankeyLinkMap.value || {};
  const allowedIds = assistSankeyPlayerIds.value;
  const allowedSet = allowedIds.length > 0 ? new Set(allowedIds) : null;
  const out = [];
  for (const [key, rawCount] of Object.entries(raw)) {
    const parsed = parseAssistLinkKey(key);
    if (!parsed) continue;
    const count = Number(rawCount);
    if (!Number.isFinite(count) || count <= 0) continue;
    if (
      allowedSet
      && (!allowedSet.has(parsed.source) || !allowedSet.has(parsed.target))
    ) {
      continue;
    }
    out.push({
      source: parsed.source,
      target: parsed.target,
      count,
    });
  }
  out.sort((a, b) => b.count - a.count || a.source - b.source || a.target - b.target);
  return out;
});

const REBOUND_STEP_DURATION_MS = 3000;
const END_GAME_GIF_HOLD_SECONDS = 1;
const moveTransitionMs = computed(() => Math.max(120, gifStepDurationMs.value || BASE_STEP_DURATION_MS));
const disableTransitionsForCapture = ref(false);
const moveProgressForCapture = ref(1);
const threeProgressForCapture = ref(1);
const threeTimeForCapture = ref(0);
const cancelEpisodeExport = ref(false);
const episodeEncoding = ref(false);
const reboundProgressForCapture = ref(1);
const showEndGameOutcomeForCapture = ref(true);
const BASE_STEP_DURATION_MS = 900;
const replaySpeedOverrideMs = ref(null);
const gifStepDurationMs = computed({
  get: () => replaySpeedOverrideMs.value ?? (threeBoardActive.value ? DEFAULT_3D_STEP_DURATION_MS : BASE_STEP_DURATION_MS),
  set: value => { replaySpeedOverrideMs.value = value; },
});
const gifWidthPx = ref(960);
const gifAnimationDetail = ref('standard');
const episodeExportFormat = ref('mp4');
const episodeIncludeMusic = ref(true);
const gifRangeStartFrame = ref(0);
const gifRangeEndFrame = ref(0);

function episodeStatesForExport() {
  const stateSources = [
    Array.isArray(replayStates.value) ? replayStates.value : [],
    Array.isArray(gameHistory.value) ? gameHistory.value : [],
    gameState.value ? [gameState.value] : [],
  ];
  return stateSources.reduce(
    (best, candidate) => (candidate.length > best.length ? candidate : best),
    [],
  );
}

const episodeFrameCount = computed(() => episodeStatesForExport().length);
const gifSelectedFrameCount = computed(() => {
  const range = normalizeEpisodeFrameRange(
    gifRangeStartFrame.value,
    gifRangeEndFrame.value,
    episodeFrameCount.value,
  );
  return range.selectedFrameCount;
});
const gifRangeTrackStyle = computed(() => {
  const count = episodeFrameCount.value;
  if (count <= 1) {
    return { '--gif-range-start': '0%', '--gif-range-end': '100%' };
  }
  const denominator = count - 1;
  const startPct = ((gifRangeStartFrame.value - 1) / denominator) * 100;
  const endPct = ((gifRangeEndFrame.value - 1) / denominator) * 100;
  return {
    '--gif-range-start': `${Math.max(0, Math.min(100, startPct))}%`,
    '--gif-range-end': `${Math.max(0, Math.min(100, endPct))}%`,
  };
});

function applyGifFrameRange(range) {
  gifRangeStartFrame.value = range.start;
  gifRangeEndFrame.value = range.end;
}

function resetGifFrameRange(frameCount = episodeFrameCount.value) {
  applyGifFrameRange(fullEpisodeFrameRange(frameCount));
}

watch(episodeFrameCount, (count, previousCount) => {
  if (count <= 0) {
    resetGifFrameRange(0);
    return;
  }
  const wasFullRange = previousCount > 0
    && gifRangeStartFrame.value === 1
    && gifRangeEndFrame.value === previousCount;
  if (previousCount <= 0 || count < previousCount || wasFullRange) {
    resetGifFrameRange(count);
    return;
  }
  applyGifFrameRange(normalizeEpisodeFrameRange(
    gifRangeStartFrame.value,
    gifRangeEndFrame.value,
    count,
  ));
});

const GIF_CAPTURE_DETAIL = Object.freeze({
  fast: Object.freeze({ movement: 2, action: 5, rebound: 7 }),
  standard: Object.freeze({ movement: 3, action: 7, rebound: 9 }),
  smooth: Object.freeze({ movement: 5, action: 12, rebound: 15 }),
});
const GIF_EXPORT_BATCH_SIZE = 8;

function normalizedGifWidthPx() {
  const width = Math.round(Number(gifWidthPx.value));
  // Keep frames at a useful minimum while remaining comfortably below the GIF
  // encoder's 16-million-pixel canvas limit at normal board aspect ratios.
  return Number.isFinite(width) ? Math.min(3840, Math.max(240, width)) : 960;
}

// Watch for game-state changes; keep the live rebound preview aligned with the current holder.
watch(gameState, async (newState, oldState) => {
    syncPolicyProbsFromState(newState);
    if (!newState) {
        clearReboundPreview();
    } else if (reboundPreviewEnabled.value && !fastSelfPlayActive.value) {
      await refreshReboundPreview();
    }
    // When an episode ends, disable AI mode to allow starting a new game
    if (newState && newState.done && (!oldState || !oldState.done) && !isReplaying.value && !isManualStepping.value && !situationActive.value) {
        aiMode.value = true;
        // Allow replay after any completed episode (manual or self-play)
        canReplay.value = true;
        // Automatically load episode for manual stepping (with small delay and error handling)
        const finishedSession = gameSessionId;
        setTimeout(async () => {
            if (finishedSession !== gameSessionId || !gameState.value?.done || isReplaying.value || isManualStepping.value || situationActive.value || situationBusy.value) return;
            try {
                await handleManualReplay();
            } catch (err) {
                console.error('[App] Failed to auto-load episode for stepping:', err);
                // Don't show alert here since it's automatic - just log the error
            }
        }, 100);
    }
});

watch(reboundPreviewEnabled, async (enabled) => {
  if (!enabled) {
    clearReboundPreview();
    return;
  }
  await refreshReboundPreview();
});

watch(fastSelfPlayActive, (enabled) => {
  if (enabled) clearReboundPreview();
});

watch(reboundPreviewParams, async () => {
  if (reboundPreviewEnabled.value && gameState.value) {
    await refreshReboundPreview();
  }
}, { deep: true });

async function handleGameStarted(setupData) {
  console.log('[App] Starting game with data:', setupData);
  startBackgroundMusic();
  const sessionId = ++gameSessionId;
  stopSelfPlay();
  cancelReplayAnimation();
  activeControlsTab.value = 'environment';
  
  // Preserve phi shaping parameters (always try to save them, not just when gameState exists)
  let savedPhiParams = null;
  try {
    savedPhiParams = await getPhiParams();
    console.log('[App] Saved phi shaping params for new game:', savedPhiParams);
  } catch (err) {
    console.warn('[App] Could not save phi params:', err);
  }
  
  // Clear move history for new game
  moveHistory.value = [];
  shotAccumulator.value = {};
  reboundAccumulator.value = {};
  positioningAccumulator.value = {};
  selectedReboundShotKey.value = '';
  selectedReboundShotKeys.value = [];
  playbookAnalysis.value = null;
  selectedPlaybookIntent.value = null;
  assistLinksByPair.value = {};
  assistLinksByType.value = emptyAssistLinkTypeMap();
  passLinksByPair.value = {};
  completedPassLinksByPair.value = {};
  potentialAssistLinksByPair.value = {};
  potentialAssistLinksByType.value = emptyAssistLinkTypeMap();
  sankeyFlowMode.value = 'assisted';
  sankeyShotType.value = 'all';
  clearReboundPreview();
  // Clear any self-play selections state
  currentSelections.value = null;
  userSelections.value = {};
  isSelfPlaying.value = false;
  // Bump key to reset PlayerControls' internal state (like selectedActions)
  controlsKey.value += 1;
  // Reset replay availability for a fresh episode
  canReplay.value = false;
  // Reset manual stepping state
  isManualStepping.value = false;
  replayStates.value = [];
  resetGifFrameRange(0);
  currentStepIndex.value = 0;
  isReplayPaused.value = false;
  
  // Start loading BEFORE clearing state to avoid interim UI flicker
  isLoading.value = true;
  error.value = null;
  policyProbs.value = null;
  lastMctsResults.value = null;
  templateSandboxMode.value = false;
  initialSetup.value = setupData;
  // Keep board hidden but avoid flashing setup screen when we already have a setup
  gameState.value = null;      // Ensure old board is cleared
  gameHistory.value = [];      // Clear history
  activePlayerId.value = null;
  // Clear options; PlayerControls will re-emit with the persisted toggle state
  mctsOptionsForStep.value = null;
  try {
    const response = await initGame({
      runId: setupData.runId,
      userTeamName: setupData.userTeam,
      offensePolicyName: setupData.offensePolicyName,
      defensePolicyName: setupData.defensePolicyName,
      unifiedPolicyName: setupData.unifiedPolicyName ?? null,
      opponentUnifiedPolicyName: setupData.opponentUnifiedPolicyName ?? null,
      multiPossessionLimit: setupData.multiPossessionLimit ?? null,
      episodeEndMode: setupData.episodeEndMode ?? null,
      gameClockSeconds: setupData.gameClockSeconds ?? null,
      overtimeSeconds: setupData.overtimeSeconds ?? null,
    });
    if (sessionId !== gameSessionId) return;
    
    // Restore phi shaping parameters if we had them
    if (savedPhiParams && response.status === 'success') {
      try {
        await setPhiParams(savedPhiParams);
        console.log('[App] Restored phi shaping params:', savedPhiParams);
      } catch (err) {
        console.warn('[App] Could not restore phi params:', err);
      }
    }
    if (response.status === 'success') {
      gameState.value = response.state;
      gameHistory.value.push(cloneState(response.state));
      refreshPolicyOptions(response.state.run_id);
      // Don't create an initial row - wait for first actions
    } else {
      throw new Error(response.message || 'Failed to start game.');
    }
  } catch (err) {
    if (sessionId !== gameSessionId) return;
    error.value = err.message;
    console.error(err);
  } finally {
    if (sessionId === gameSessionId) isLoading.value = false;
  }
}

async function handleTemplateSandboxStarted(setupData = {}) {
  console.log('[App] Opening template sandbox with data:', setupData);
  startBackgroundMusic();
  const sessionId = ++gameSessionId;
  stopSelfPlay();
  cancelReplayAnimation();
  activeControlsTab.value = 'template';

  moveHistory.value = [];
  shotAccumulator.value = {};
  reboundAccumulator.value = {};
  positioningAccumulator.value = {};
  selectedReboundShotKey.value = '';
  selectedReboundShotKeys.value = [];
  playbookAnalysis.value = null;
  selectedPlaybookIntent.value = null;
  assistLinksByPair.value = {};
  assistLinksByType.value = emptyAssistLinkTypeMap();
  passLinksByPair.value = {};
  completedPassLinksByPair.value = {};
  potentialAssistLinksByPair.value = {};
  potentialAssistLinksByType.value = emptyAssistLinkTypeMap();
  sankeyFlowMode.value = 'assisted';
  sankeyShotType.value = 'all';
  clearReboundPreview();
  currentSelections.value = null;
  userSelections.value = {};
  isSelfPlaying.value = false;
  controlsKey.value += 1;
  canReplay.value = false;
  isManualStepping.value = false;
  replayStates.value = [];
  resetGifFrameRange(0);
  currentStepIndex.value = 0;
  isReplayPaused.value = false;

  isLoading.value = true;
  error.value = null;
  policyProbs.value = null;
  lastMctsResults.value = null;
  templateSandboxMode.value = true;
  initialSetup.value = {
    mode: 'template_sandbox',
    runId: setupData.runId || null,
    userTeam: setupData.userTeam || 'OFFENSE',
  };
  gameState.value = null;
  gameHistory.value = [];
  activePlayerId.value = null;
  mctsOptionsForStep.value = null;
  policyOptions.value = [];
  policyLoadError.value = null;

  try {
    const response = await initTemplateSandbox({
      run_id: setupData.runId || null,
      user_team_name: setupData.userTeam || 'OFFENSE',
    });
    if (sessionId !== gameSessionId) return;
    if (response.status === 'success') {
      gameState.value = response.state;
      gameHistory.value.push(cloneState(response.state));
      seedTemplateConfigFromGameState();
    } else {
      throw new Error(response.message || 'Failed to open template sandbox.');
    }
  } catch (err) {
    if (sessionId !== gameSessionId) return;
    error.value = err.message;
    console.error(err);
  } finally {
    if (sessionId === gameSessionId) isLoading.value = false;
  }
}

async function handleActionsSubmitted(actions, { fastMode = false } = {}) {
  if (situationDraft.value || situationBusy.value || isManualStepping.value || isReplaying.value) return;
  const situationGameSession = gameSessionId;
  if (!gameState.value) return;
  if (isStepRunning.value) {
    console.warn('[App] Step already in progress, ignoring submit.');
    return;
  }
  if (isBallHolderUpdating.value) {
    console.warn('[App] Ball handler update in progress, ignoring submit.');
    return;
  }
  isStepRunning.value = true;
  const shouldUseMcts = !fastMode && !!(mctsOptionsForStep.value && mctsOptionsForStep.value.use_mcts);
  try {
    if (shouldUseMcts) {
      isMctsStepRunning.value = true;
    }
    const backendSelectsJointActions = (
      aiMode.value && usesBackendJointPolicyActions(gameState.value)
    );
    const response = await stepGame(
      backendSelectsJointActions ? {} : actions,
      playerDeterministic.value,
      opponentDeterministic.value,
      fastMode ? null : mctsOptionsForStep.value,
      fastMode,
      gameState.value.replay_session_id || null,
    );
     if (situationGameSession !== gameSessionId) return;
     if (response.status === 'success') {
      gameState.value = fastMode
        ? { ...gameState.value, ...response.state, policy_probabilities: null }
        : response.state;
      gameHistory.value.push(cloneState(gameState.value));
      lastMctsResults.value = response.mcts || null;
      
        // Update the last move with action results, shot clock, and state values BEFORE action
        if (!fastMode && moveHistory.value.length > 0) {
          const lastMove = moveHistory.value[moveHistory.value.length - 1];
          if (response.state.last_action_results) {
            lastMove.actionResults = response.state.last_action_results;
          }
          // Track which players were controlled by MCTS for this step
          if (response.mcts && typeof response.mcts === 'object') {
            lastMove.mctsPlayers = Object.keys(response.mcts).map(k => Number(k));
          } else if (!lastMove.mctsPlayers) {
            lastMove.mctsPlayers = [];
          }
          if ((!lastMove.mctsPlayers || lastMove.mctsPlayers.length === 0) && shouldUseMcts && mctsOptionsForStep.value) {
            const opt = mctsOptionsForStep.value;
            const players = Array.isArray(opt.player_ids) ? opt.player_ids : [];
            if (players.length > 0) {
              lastMove.mctsPlayers = players.map(p => Number(p));
            } else if (opt.player_id !== null && opt.player_id !== undefined) {
              lastMove.mctsPlayers = [Number(opt.player_id)];
            } else if (response.state?.ball_holder !== undefined && response.state?.ball_holder !== null) {
              lastMove.mctsPlayers = [Number(response.state.ball_holder)];
            }
          }
          // Update moves with actual actions taken (including opponent)
          if (response.actions_taken) {
              console.log('[App] Actions taken:', response.actions_taken);
              const newMoves = {
                ...lastMove.moves,
                ...buildDisplayActions(response.actions_taken, response.actions_taken_meta),
              };
              lastMove.moves = appendReboundOutcomesToMoves(newMoves, response.state?.last_action_results);
          }
          // Store shot clock when action was decided (before execution): board + 1
          if (response.state.shot_clock !== undefined) {
            lastMove.shotClock = response.state.shot_clock + 1;
          }
          // Store the value of the observation that is now visible on the board
          const applyStateValues = (values) => {
            if (!values) return;
            if (lastMove.offensiveValue === null || lastMove.offensiveValue === undefined) {
              lastMove.offensiveValue = values.offensive_value;
            }
            if (lastMove.defensiveValue === null || lastMove.defensiveValue === undefined) {
              lastMove.defensiveValue = values.defensive_value;
            }
          };

          applyStateValues(response.state?.state_values);
          if ((lastMove.offensiveValue === null || lastMove.offensiveValue === undefined) && response.pre_step_state_values) {
            applyStateValues(response.pre_step_state_values);
          }
        }
        
        // If game is done, add an END row
        if (!fastMode && response.state.done && moveHistory.value.length > 0) {
          const allIds = [...(response.state.offense_ids || []), ...(response.state.defense_ids || [])];
          const endMoves = {};
          allIds.forEach(pid => {
            endMoves[`Player ${pid}`] = 'END';
          });
          moveHistory.value.push({
            turn: getNextTurnNumber(),
            moves: endMoves,
            shotClock: response.state.shot_clock,
            isEndRow: true,
            offensiveValue: response.state?.state_values?.offensive_value ?? null,
            defensiveValue: response.state?.state_values?.defensive_value ?? null,
          });
        }
      
      if (!fastMode) {
        try { controlsRef.value?.$refs?.phiRef?.refresh?.(); } catch (_) {}
      }
    } else {
      throw new Error(response.message || 'Failed to process step.');
    }
  } catch (err) {
    if (situationGameSession !== gameSessionId) return;
    error.value = err.message;
    console.error(err);
  } finally {
    isMctsStepRunning.value = false;
    isStepRunning.value = false;
  }
}

async function handleResetPositions() {
  if (situationDraft.value || situationBusy.value) return;
  if (!gameState.value) return;
  if (isShotClockUpdating.value) {
    console.log('[App] Reset already in progress.');
    return;
  }

  isShotClockUpdating.value = true;

  try {
    console.log('[App] Resetting turn via backend snapshot');
    const response = await resetTurnState();
    if (response.status !== 'success') {
      throw new Error(response.message || 'Failed to reset turn.');
    }

    gameState.value = response.state;
    if (gameHistory.value.length > 0) {
      gameHistory.value[gameHistory.value.length - 1] = cloneState(response.state);
    }
    syncPolicyProbsFromState(response.state);

  } catch (err) {
    console.error('[App] Failed to reset turn via backend:', err);
    alert(`Failed to reset turn: ${err.message}`);
  } finally {
    isShotClockUpdating.value = false;
  }
}

async function handlePlayerPositionUpdate({ playerId, q, r }) {
  if (!gameState.value || gameState.value.done) {
    console.warn('[App] Cannot update position: game not active or done.');
    return;
  }
  if (isManualStepping.value || isReplaying.value) {
    console.warn('[App] Ignoring position update during replay/manual stepping.');
    return;
  }
  
  try {
    console.log(`[App] Updating position for Player ${playerId} to (${q}, ${r})`);
    const response = await updatePlayerPosition(playerId, q, r);
    if (response.status === 'success') {
      // Update the current game state
      gameState.value = response.state;
      
      // Update the history for the CURRENT step (so ghost trails and replay show the new position)
      // Since we haven't stepped yet, we are modifying the state "before" the step.
      // If we just append, it looks like a step. If we replace, it looks like a correction.
      // The user intent is "re-calculate... as if the step started with the player in that position".
      // So we should update the last entry in gameHistory.
      if (gameHistory.value.length > 0) {
        gameHistory.value[gameHistory.value.length - 1] = cloneState(response.state);
      }
      
    }
  } catch (err) {
    console.error('[App] Failed to update player position:', err);
    alert(`Failed to move player: ${err.message}`);
  }
}

function handlePatchedGameState(newState) {
  if (!newState) return;
  isReplaying.value = false;
  isManualStepping.value = false;
  replayStates.value = [];
  resetGifFrameRange(0);
  currentStepIndex.value = 0;
  gameState.value = newState;
  const clonedState = cloneState(newState);
  gameHistory.value = [clonedState];
  syncPolicyProbsFromState(newState);
}

function syncSelectedReboundShotKey() {
  const keys = Array.isArray(selectedReboundShotKeys.value) ? selectedReboundShotKeys.value : [];
  selectedReboundShotKey.value = keys.length === 1 ? keys[0] : keys.join(' + ');
}

function handleReboundShotSelected(key, meta = {}) {
  const normalized = String(key || '').trim();
  if (!sourceHeatmapNeedsSelection.value || !normalized) return;
  const sourceMap = positioningHeatmapEnabled.value ? positioningAccumulator.value : reboundAccumulator.value;
  if (!sourceMap?.[normalized]) return;
  const current = Array.isArray(selectedReboundShotKeys.value) ? [...selectedReboundShotKeys.value] : [];
  if (meta?.shiftKey) {
    const idx = current.indexOf(normalized);
    if (idx >= 0) current.splice(idx, 1);
    else current.push(normalized);
    selectedReboundShotKeys.value = current;
  } else {
    selectedReboundShotKeys.value = [normalized];
  }
  syncSelectedReboundShotKey();
}

function clearSelectedReboundShot() {
  selectedReboundShotKeys.value = [];
  selectedReboundShotKey.value = '';
  isReboundMultiSelecting.value = false;
}

async function handleShotClockAdjustment(delta) {
  if (!gameState.value || gameState.value.done) {
    console.warn('[App] Cannot adjust shot clock after episode has ended.');
    return;
  }
  if (isShotClockUpdating.value) {
    console.log('[App] Shot-clock adjustment already in progress, ignoring extra request.');
    return;
  }

  isShotClockUpdating.value = true;

  try {
    const response = await setShotClock(delta);
    if (response.status === 'success') {
      gameState.value = response.state;
      if (gameHistory.value.length > 0) {
        gameHistory.value[gameHistory.value.length - 1] = cloneState(response.state);
      }
    }
  } catch (err) {
    console.error('[App] Failed to adjust shot clock:', err);
    alert(`Failed to adjust shot clock: ${err.message}`);
  } finally {
    isShotClockUpdating.value = false;
  }
}

async function handlePolicySwap({ target, policyName }) {
  if (!gameState.value || !target) return;
  if (isPolicySwapping.value) {
    console.log('[App] Policy swap already in progress, ignoring new request.');
    return;
  }

  const payload = {};
  if (target === 'user') {
    payload.user_policy_name = policyName;
  } else if (target === 'opponent') {
    payload.opponent_policy_name = policyName;
  } else {
    return;
  }

  isPolicySwapping.value = true;

  try {
    const response = await swapPolicies(payload);
    if (response.status !== 'success' && response.status !== 'no_change') {
      throw new Error(response.message || 'Failed to swap policies.');
    }

    const newState = response.state;
    if (newState) {
      gameState.value = newState;
      const clonedState = cloneState(newState);
      if (gameHistory.value.length > 0) {
        gameHistory.value[gameHistory.value.length - 1] = clonedState;
      } else {
        gameHistory.value = [clonedState];
      }

      syncPolicyProbsFromState(newState);

      // Update initialSetup so new games use the updated policy
      if (initialSetup.value) {
        if (target === 'user') {
          initialSetup.value = {
            ...initialSetup.value,
            unifiedPolicyName: policyName,
          };
          console.log('[App] Updated initialSetup user policy to:', policyName);
        } else if (target === 'opponent') {
          initialSetup.value = {
            ...initialSetup.value,
            opponentUnifiedPolicyName: policyName || null,
          };
          console.log('[App] Updated initialSetup opponent policy to:', policyName || 'Mirror');
        }
      }
    }
  } catch (err) {
    console.error('[App] Policy swap failed:', err);
    const backendGameWasRestarted = (
      Number(err?.status) === 400
      && /game not initialized/i.test(String(err?.message || ''))
    );
    if (backendGameWasRestarted) {
      const baseSetup = initialSetup.value
        ? { ...initialSetup.value }
        : (
            gameState.value?.run_id
              ? {
                  runId: gameState.value.run_id,
                  userTeam: gameState.value.user_team_name || 'OFFENSE',
                  unifiedPolicyName: gameState.value.unified_policy_name || null,
                  opponentUnifiedPolicyName: gameState.value.opponent_unified_policy_name || null,
                  multiPossessionLimit: gameState.value.multi_possession_limit ?? null,
                }
              : null
          );
      if (baseSetup?.runId) {
        const recoveredSetup = {
          ...baseSetup,
          ...(target === 'user'
            ? { unifiedPolicyName: policyName }
            : { opponentUnifiedPolicyName: policyName || null }),
        };
        console.warn(
          '[App] Backend game state was reset; starting a fresh game with the selected policy.',
        );
        await handleGameStarted(recoveredSetup);
        return;
      }
    }
    alert(`Failed to swap policies: ${err.message}`);
  } finally {
    isPolicySwapping.value = false;
  }
}

async function handleSwapTeams() {
  if (gameState.value?.enable_multi_possession) {
    console.warn('[App] Team swaps are disabled for multi-possession games.');
    return;
  }
  if (isLoading.value || isStepRunning.value || isBallHolderUpdating.value) {
    console.log('[App] Team swap already blocked by an active operation.');
    return;
  }

  const baseSetup = initialSetup.value
    ? { ...initialSetup.value }
    : (
        gameState.value?.run_id
          ? {
              runId: gameState.value.run_id,
              userTeam: gameState.value.user_team_name || 'OFFENSE',
              unifiedPolicyName: gameState.value.unified_policy_name || null,
              opponentUnifiedPolicyName: gameState.value.opponent_unified_policy_name || null,
            }
          : null
      );
  if (!baseSetup?.runId) {
    console.warn('[App] Cannot swap teams without an active run setup.');
    return;
  }

  cancelReplayAnimation();

  const currentTeam = String(baseSetup.userTeam || gameState.value?.user_team_name || 'OFFENSE').toUpperCase();
  const nextTeam = currentTeam === 'DEFENSE' ? 'OFFENSE' : 'DEFENSE';
  const nextSetup = {
    ...baseSetup,
    userTeam: nextTeam,
  };

  console.log('[App] Swapping user-controlled team:', currentTeam, '->', nextTeam);
  await handleGameStarted(nextSetup);
}

async function handleMoveRecorded(moveData) {
  console.log('[App] Recording move:', moveData);

  const moveEntry = { ...moveData };

  // Capture pre-step state immediately so async work doesn't race the step response.
  if (gameState.value && gameState.value.ball_holder !== undefined) {
    moveEntry.ballHolder = gameState.value.ball_holder;
  }
  const stateValues = gameState.value?.state_values;
  moveEntry.offensiveValue = stateValues?.offensive_value ?? null;
  moveEntry.defensiveValue = stateValues?.defensive_value ?? null;
  if (gameState.value && gameState.value.shot_clock !== undefined) {
    moveEntry.shotClock = gameState.value.shot_clock;
  }

  // Carry forward any MCTS selection info from the controls emit (so Moves table can show icons)
  if (moveEntry.mctsPlayers && Array.isArray(moveEntry.mctsPlayers)) {
    moveEntry.mctsPlayers = moveEntry.mctsPlayers.map(p => Number(p));
  } else {
    moveEntry.mctsPlayers = [];
  }

  // Ensure the row exists before any awaits so later updates can attach to it.
  moveEntry.passStealProbabilities = {};
  moveHistory.value.push(moveEntry);

  // Fetch pass steal probabilities before the action is taken (best-effort).
  try {
    const passStealProbs = await getPassStealProbabilities();
    moveEntry.passStealProbabilities = passStealProbs;
    console.log('[App] Added pass steal probs to move:', passStealProbs);
  } catch (err) {
    console.warn('[App] Failed to fetch pass steal probs for move:', err);
    moveEntry.passStealProbabilities = {};
  }
}

function handleBallHolderChanged(payload) {
  if (!payload) return;
  moveNoteCounter += 1;
  const noteText = payload.from !== null && payload.from !== undefined
    ? `Ball handler changed: Player ${payload.from} → Player ${payload.to}`
    : `Ball handler set: Player ${payload.to}`;
  moveHistory.value.push({
    id: `note-${moveNoteCounter}`,
    turn: getNextTurnNumber(),
    isNoteRow: true,
    noteText,
  });
}

// Handler for selections changed from PlayerControls
function handleSelectionsChanged(selections) {
  userSelections.value = selections;
}

// Handler for refresh policies request from PlayerControls
async function handleRefreshPolicies() {
  if (gameState.value?.run_id) {
    console.log('[App] Refreshing policies for run:', gameState.value.run_id);
    await refreshPolicyOptions(gameState.value.run_id);
    console.log('[App] Policy refresh complete, found', policyOptions.value.length, 'policies');
  }
}

function handleMctsOptionsChanged(options) {
  mctsOptionsForStep.value = options;
}

function handleMctsToggleChanged(val) {
  persistUseMcts.value = !!val;
}

function handleActiveTabChanged(tab) {
  activeControlsTab.value = tab || 'controls';
  if (activeControlsTab.value === 'template') {
    seedTemplateConfigFromGameState();
  }
}

function handlePlaybookAnalysisLoaded(result) {
  playbookAnalysis.value = result || null;
  const panels = Array.isArray(result?.panels) ? result.panels : [];
  if (panels.length === 0) {
    selectedPlaybookIntent.value = null;
    playbookPlayerFilter.value = 'all';
    return;
  }
  const current = Number(selectedPlaybookIntent.value);
  const hasCurrent = panels.some((panel) => Number(panel.intent_index) === current);
  if (!hasCurrent) {
    selectedPlaybookIntent.value = Number(panels[0].intent_index);
  }
  playbookPlayerFilter.value = 'all';
}

// Computed: which selections to show on board (user or self-play)
// During manual stepping (replay), show the stored actions_taken from the NEXT state
// (because actions_taken in state N shows what was done to GET to N, but we want to show
// what will be done FROM the current state N, which is stored in state N+1)
const boardSelectedActions = computed(() => {
  // During GIF capture, render action overlays from the state currently visible
  // on the board so transition frames don't show "next-step" action previews.
  if (disableTransitionsForCapture.value) {
    const visibleState =
      (gameHistory.value.length > 0
        ? gameHistory.value[gameHistory.value.length - 1]
        : gameState.value) || null;
    if (visibleState?.actions_taken) {
      return buildBoardSelectionActions(
        visibleState.actions_taken,
        visibleState.actions_taken_meta,
      );
    }
    return {};
  }

  // During animated replay, show the actions that led to the current state
  if (isReplaying.value && gameState.value?.actions_taken) {
    return buildBoardSelectionActions(
      gameState.value.actions_taken,
      gameState.value.actions_taken_meta,
    );
  }
  // During replay/manual stepping, show the stored actions from the next step
  if (isManualStepping.value && replayStates.value.length > 0) {
    const nextIndex = currentStepIndex.value + 1;
    // If we're at the last state, there are no more actions to show
    if (nextIndex >= replayStates.value.length) {
      return {};
    }
    const nextState = replayStates.value[nextIndex];
    if (nextState && nextState.actions_taken) {
      return buildBoardSelectionActions(
        nextState.actions_taken,
        nextState.actions_taken_meta,
      );
    }
    return {};
  }
  if (isSelfPlaying.value && currentSelections.value) {
    return currentSelections.value;
  }
  return userSelections.value;
});

const visibleBoardSelectedActions = computed(() => {
  const selections = boardSelectedActions.value || {};
  if (showOpponentActions.value) return selections;

  const state = gameState.value;
  if (!state) return selections;

  const userTeamName = String(state.user_team_name || 'OFFENSE').toUpperCase();
  const userTeamIds = Array.isArray(state.user_player_ids)
    ? state.user_player_ids
    : (userTeamName === 'DEFENSE' ? (state.defense_ids || []) : (state.offense_ids || []));
  const allowedIds = new Set(
    userTeamIds
      .map((id) => Number(id))
      .filter((id) => Number.isFinite(id)),
  );

  if (allowedIds.size === 0) return selections;

  const filtered = {};
  for (const [pid, action] of Object.entries(selections)) {
    const numericPid = Number(pid);
    if (!Number.isFinite(numericPid) || allowedIds.has(numericPid)) {
      filtered[pid] = action;
    }
  }
  return filtered;
});

// Handler for Self-Play button click
function handleSelfPlayButton(continueRecording = false) {
  if (situationDraft.value || situationBusy.value) return;
  if (templateSandboxMode.value || (!situationActive.value && (activeControlsTab.value === 'eval' || activeControlsTab.value === 'template'))) {
    console.log('[App] Self-play disabled in sandbox/editing modes');
    return;
  }
  if (!situationActive.value && fastSelfPlayMode.value && fastSelfPlayWarming.value) {
    console.log('[App] Self-play is waiting for the existing Fast Mode warmup to finish');
    return;
  }
  // Get current selections from PlayerControls. If self-play is configured
  // to reset onto a random template, discard stale actions from the old board.
  const resuming = continueRecording === true;
  const startTemplateOptions = resuming || situationActive.value ? null : getRandomStartTemplateOptionsFromControls();
  const preselected = resuming || startTemplateOptions ? null : (controlsRef.value?.getSelectedActions?.() || null);
  handleSelfPlay(preselected, startTemplateOptions);
}

function handleTemplateSelfPlay(options = {}) {
  if (templateSandboxMode.value || activeControlsTab.value === 'eval') {
    console.log('[App] Template self-play disabled in sandbox/eval modes');
    return;
  }
  handleSelfPlay(null, options || {});
}

function stopSelfPlay() {
  selfPlaySessionId += 1;
  selfPlayStarting.value = false;
  selfPlayLoadingMessage.value = '';
  isSelfPlaying.value = false;
  activeFastSelfPlay.value = false;
  currentSelections.value = null;
}

function isCurrentSelfPlaySession(sessionId) {
  return sessionId === selfPlaySessionId;
}

function isCurrentGameSession(sessionId) {
  return sessionId === gameSessionId;
}

function stopFastSelfPlayStatusPolling() {
  if (fastSelfPlayStatusPollTimer !== null) {
    clearInterval(fastSelfPlayStatusPollTimer);
    fastSelfPlayStatusPollTimer = null;
  }
}

function applyFastKernelStatus(status) {
  fastSelfPlayWarming.value = Boolean(status?.warming && !status?.ready);
  if (!fastSelfPlayWarming.value) stopFastSelfPlayStatusPolling();
}

function startFastSelfPlayStatusPolling() {
  if (fastSelfPlayStatusPollTimer !== null) return;
  const refresh = async () => {
    if (!fastSelfPlayMode.value) {
      stopFastSelfPlayStatusPolling();
      return;
    }
    try {
      applyFastKernelStatus(await prepareFastSelfPlay());
    } catch (err) {
      console.warn('[App] Could not read Fast Mode preparation status:', err);
      stopFastSelfPlayStatusPolling();
    }
  };
  void refresh();
  fastSelfPlayStatusPollTimer = setInterval(() => { void refresh(); }, 1000);
}

async function toggleFastSelfPlayMode() {
  fastSelfPlayMode.value = !fastSelfPlayMode.value;
  if (!fastSelfPlayMode.value) {
    fastSelfPlayWarming.value = false;
    stopFastSelfPlayStatusPolling();
    return;
  }
  try {
    applyFastKernelStatus(await prepareFastSelfPlay());
    if (fastSelfPlayWarming.value) startFastSelfPlayStatusPolling();
  } catch (err) {
    // Self-play remains available with the diagnostic-light eager fallback.
    console.warn('[App] Fast Mode preparation could not start:', err);
    fastSelfPlayWarming.value = false;
  }
}

async function handleSelfPlay(preselected = null, startTemplateOptions = null) {
  if (situationDraft.value || situationBusy.value) return;
  if (!gameState.value || !aiMode.value || selfPlayStarting.value || isSelfPlaying.value) return;
  if (!situationActive.value && fastSelfPlayMode.value && fastSelfPlayWarming.value) return;
  // The Self-Play click is also a direct user gesture, so use it to resume
  // music if the browser suspended media while the tab or game was idle.
  startBackgroundMusic();
  const sessionId = ++selfPlaySessionId;
  const activeGameSessionId = ++gameSessionId;
  const useFastMode = fastSelfPlayMode.value && !situationActive.value;
  const mctsOptions = (mctsOptionsForStep.value && mctsOptionsForStep.value.use_mcts) ? mctsOptionsForStep.value : null;
  activeFastSelfPlay.value = useFastMode;
  selfPlayStarting.value = true;
  selfPlayLoadingMessage.value = useFastMode ? 'Starting fast self-play…' : 'Starting self-play…';
  error.value = null;
  await nextTick();
  let replaySessionId = null;

  // Snapshot the backend state before beginning the first visible self-play step.
  try {
    const res = await startSelfPlay(startTemplateOptions, useFastMode);
    if (!isCurrentGameSession(activeGameSessionId)) return;
    if (!res || res.status !== 'success' || !res.state) {
      throw new Error(res?.message || 'Failed to start self-play.');
    }
    const startingState = useFastMode
      ? { ...(gameState.value || {}), ...res.state }
      : res.state;
    gameState.value = startingState;
    if (res.resumed && gameHistory.value.length) gameHistory.value[gameHistory.value.length - 1] = cloneState(startingState);
    else gameHistory.value = [cloneState(startingState)];
    replaySessionId = res.replay_session_id || res.state?.replay_session_id || null;
    if (!res.resumed) moveHistory.value = [];
    currentSelections.value = null;
    if (useFastMode) {
      const status = res.fast_kernel || res.state?.fast_kernel;
      applyFastKernelStatus(status);
      if (fastSelfPlayWarming.value) startFastSelfPlayStatusPolling();
    }
    if (isCurrentSelfPlaySession(sessionId)) {
      selfPlayLoadingMessage.value = useFastMode ? 'Preparing fast self-play…' : 'Preparing first self-play step…';
    }
  } catch (err) {
    if (!isCurrentGameSession(activeGameSessionId) || !isCurrentSelfPlaySession(sessionId)) return;
    error.value = err.message;
    console.error('[App] Failed to start self-play on backend:', err);
    selfPlayStarting.value = false;
    selfPlayLoadingMessage.value = '';
    activeFastSelfPlay.value = false;
    return;
  }

  if (!isCurrentGameSession(activeGameSessionId) || !isCurrentSelfPlaySession(sessionId)) return;
  isSelfPlaying.value = true;
  currentSelections.value = null;
  let firstSelfPlayStep = true;

  // Run full episode with AI controlling all players
  while (isCurrentGameSession(activeGameSessionId) && isCurrentSelfPlaySession(sessionId) && gameState.value && !gameState.value.done) {
    try {
      const visibleStepStartedAt = performance.now();
      const backendSelectsJointActions = usesBackendJointPolicyActions(gameState.value);
      // Get AI actions for user-controlled players
      let aiActions = {};
      const mctsTargets = new Set();
      if (mctsOptions) {
        if (Array.isArray(mctsOptions.player_ids)) {
          mctsOptions.player_ids.forEach(pid => { if (pid !== null && pid !== undefined) mctsTargets.add(Number(pid)); });
        } else if (mctsOptions.player_id !== null && mctsOptions.player_id !== undefined) {
          mctsTargets.add(Number(mctsOptions.player_id));
        } else if (gameState.value?.ball_holder !== null && gameState.value?.ball_holder !== undefined) {
          mctsTargets.add(Number(gameState.value.ball_holder));
        }
      }
      
      if (!useFastMode && !backendSelectsJointActions && policyProbs.value) {
        // Determine which players are user-controlled
        const userControlledIds = Array.isArray(gameState.value.user_player_ids)
          ? gameState.value.user_player_ids
          : (gameState.value.enable_multi_possession
            ? (gameState.value.team_a_ids || [])
            : (gameState.value.user_team_name === 'OFFENSE'
              ? gameState.value.offense_ids
              : gameState.value.defense_ids));
        
        // Get AI actions for user-controlled players
        for (const playerId of userControlledIds) {
          // If MCTS should override this player, skip explicit action
          if (mctsTargets.has(playerId)) {
            continue;
          }
          const probs = policyProbs.value[playerId];
          const actionMask = gameState.value.action_mask[playerId];
          const ballHolder = Number(gameState.value?.ball_holder);

          // If this is the first loop iteration and preselected is provided, honor it
          if (preselected && preselected[`$${playerId}`] === undefined && preselected[playerId] === undefined) {
            // normalize to string and numeric lookup
          }
          if (preselected) {
            let chosen = null;
            const preVal = preselected[playerId] ?? preselected[`$${playerId}`];
            if (typeof preVal === 'string') {
              const names = [
                "NOOP","MOVE_E","MOVE_NE","MOVE_NW","MOVE_W","MOVE_SW","MOVE_SE",
                "SHOOT","PASS_E","PASS_NE","PASS_NW","PASS_W","PASS_SW","PASS_SE"
              ];
              const idx = names.indexOf(preVal);
              if (idx >= 0 && actionMask[idx] === 1) chosen = idx;
            } else if (typeof preVal === 'number') {
              if (preVal >= 0 && preVal < actionMask.length && actionMask[preVal] === 1) chosen = preVal;
            }
            if (chosen != null) {
              aiActions[playerId] = chosen;
              continue; // do not override a valid preselection
            }
          }
          
          if (Array.isArray(probs) && Array.isArray(actionMask)) {
            const effectiveMask = [...actionMask];
            // Mirror frontend controls invariant: only current ball handler can SHOOT/PASS.
            if (Number.isFinite(ballHolder) && Number(playerId) !== ballHolder) {
              for (let idx = 7; idx <= 13 && idx < effectiveMask.length; idx += 1) {
                effectiveMask[idx] = 0;
              }
            }
            let selectedActionIndex = 0;
            
            if (playerDeterministic.value) {
              // Deterministic: Pick action with highest probability (argmax) among LEGAL actions only
              let bestProb = -1;
              
              for (let i = 0; i < probs.length && i < effectiveMask.length; i++) {
                // Only consider legal actions (action_mask[i] === 1)
                if (effectiveMask[i] === 1 && probs[i] > bestProb) {
                  bestProb = probs[i];
                  selectedActionIndex = i;
                }
              }
              console.log(`[App] Self-play DETERMINISTIC action ${selectedActionIndex} for player ${playerId} (prob: ${bestProb.toFixed(3)})`);
            } else {
              // Stochastic: Sample from probability distribution over LEGAL actions
              const legalIndices = [];
              const legalProbs = [];
              
              for (let i = 0; i < probs.length && i < effectiveMask.length; i++) {
                if (effectiveMask[i] === 1) {
                  legalIndices.push(i);
                  legalProbs.push(probs[i]);
                }
              }
              
              if (legalProbs.length > 0) {
                // Normalize probabilities
                const sum = legalProbs.reduce((a, b) => a + b, 0);
                const normalizedProbs = legalProbs.map(p => p / sum);
                
                // Sample from distribution
                const rand = Math.random();
                let cumulative = 0;
                for (let i = 0; i < normalizedProbs.length; i++) {
                  cumulative += normalizedProbs[i];
                  if (rand < cumulative) {
                    selectedActionIndex = legalIndices[i];
                    break;
                  }
                }
                console.log(`[App] Self-play STOCHASTIC action ${selectedActionIndex} for player ${playerId} (prob: ${probs[selectedActionIndex].toFixed(3)})`);
              }
            }
            
            aiActions[playerId] = selectedActionIndex;
          }
        }
      }
      // Clear preselected after applying for the first step
      preselected = null;
      
      if (!useFastMode) {
      // Track moves for AI self-play (even if all players are MCTS)
      const currentTurn = getNextTurnNumber();
      const teamMoves = {};
      const appliedSelections = {};
      const actionNames = [
        "NOOP", "MOVE_E", "MOVE_NE", "MOVE_NW", "MOVE_W", "MOVE_SW", "MOVE_SE", 
        "SHOOT", "PASS_E", "PASS_NE", "PASS_NW", "PASS_W", "PASS_SW", "PASS_SE"
      ];

      for (const playerId of gameState.value.offense_ids.concat(gameState.value.defense_ids)) {
        if (mctsTargets.has(playerId)) {
          teamMoves[`Player ${playerId}`] = 'MCTS';
          appliedSelections[playerId] = 'MCTS';
        } else if (aiActions[playerId] !== undefined) {
          const idx = aiActions[playerId];
          const actionName = actionNames[idx] || 'UNKNOWN';
          teamMoves[`Player ${playerId}`] = actionName;
          appliedSelections[playerId] = actionName;
        } else {
          teamMoves[`Player ${playerId}`] = 'NOOP';
          appliedSelections[playerId] = 'NOOP';
        }
      }

      currentSelections.value = appliedSelections;
      
      // Capture ball holder before the action is taken
      const ballHolder = gameState.value?.ball_holder;
      
      // Fetch pass steal probabilities before the action is taken
      let passStealProbs = {};
      try {
        passStealProbs = await getPassStealProbabilities();
      } catch (err) {
        console.warn('[App Self-play] Failed to fetch pass steal probs:', err);
      }
      if (!isCurrentGameSession(activeGameSessionId) || !isCurrentSelfPlaySession(sessionId)) break;
      
      // Push move to history (state values will be added after step response)
      const currentStateValues = gameState.value?.state_values;
      moveHistory.value.push({
        turn: currentTurn,
        moves: teamMoves,
        ballHolder: ballHolder,
        passStealProbabilities: passStealProbs,
        mctsPlayers: Array.from(mctsTargets),
        offensiveValue: currentStateValues?.offensive_value ?? null,
        defensiveValue: currentStateValues?.defensive_value ?? null
      });
      }
      
      if (useFastMode && firstSelfPlayStep) {
        selfPlayLoadingMessage.value = fastSelfPlayWarming.value
          ? 'Fast Mode is warming in the background; starting the episode…'
          : 'Preparing fast self-play…';
        await nextTick();
      }
      const response = await stepGame(
        (useFastMode || backendSelectsJointActions) ? {} : aiActions,
        playerDeterministic.value,
        opponentDeterministic.value,
        useFastMode ? null : mctsOptions,
        useFastMode,
        replaySessionId,
      );
      if (!isCurrentGameSession(activeGameSessionId)) break;
      if (response.status === 'success') {
        const nextState = useFastMode
          ? { ...(gameState.value || {}), ...response.state }
          : response.state;
        gameState.value = nextState;
        gameHistory.value.push(cloneState(nextState));
        if (useFastMode || backendSelectsJointActions) {
          currentSelections.value = buildDisplayActions(response.actions_taken, response.actions_taken_meta);
        }
        if (useFastMode) {
          if (response.fast_kernel) {
            applyFastKernelStatus(response.fast_kernel);
            if (fastSelfPlayWarming.value) startFastSelfPlayStatusPolling();
          }
        }
        if (firstSelfPlayStep) {
          firstSelfPlayStep = false;
          selfPlayStarting.value = false;
          selfPlayLoadingMessage.value = '';
        }
        
        // Update the last move with action results, shot clock, and state values BEFORE action
        if (!useFastMode && moveHistory.value.length > 0) {
          const lastMove = moveHistory.value[moveHistory.value.length - 1];
          if (response.state.last_action_results) {
            lastMove.actionResults = response.state.last_action_results;
          }
          if (response.mcts && typeof response.mcts === 'object') {
            lastMove.mctsPlayers = Object.keys(response.mcts).map(k => Number(k));
          } else if (!lastMove.mctsPlayers || lastMove.mctsPlayers.length === 0) {
            lastMove.mctsPlayers = Array.from(mctsTargets);
          }
          // Update moves with actual actions taken (including opponent)
          if (response.actions_taken) {
              console.log('[App] Actions taken:', response.actions_taken);
              const newMoves = {
                ...lastMove.moves,
                ...buildDisplayActions(response.actions_taken, response.actions_taken_meta),
              };
              lastMove.moves = appendReboundOutcomesToMoves(newMoves, response.state?.last_action_results);
          }
          // Store shot clock when action was decided (before execution): board + 1
          if (response.state.shot_clock !== undefined) {
            lastMove.shotClock = response.state.shot_clock + 1;
          }
          const stateValues = response.state?.state_values;
          if (stateValues) {
            lastMove.offensiveValue = stateValues.offensive_value;
            lastMove.defensiveValue = stateValues.defensive_value;
          } else if (response.pre_step_state_values) {
            lastMove.offensiveValue = response.pre_step_state_values.offensive_value;
            lastMove.defensiveValue = response.pre_step_state_values.defensive_value;
          }
        }
        
        // If game is done, add an END row
        if (!useFastMode && response.state.done && moveHistory.value.length > 0) {
          const allIds = [...(response.state.offense_ids || []), ...(response.state.defense_ids || [])];
          const endMoves = {};
          allIds.forEach(pid => {
            endMoves[`Player ${pid}`] = 'END';
          });
          moveHistory.value.push({
            turn: getNextTurnNumber(),
            moves: endMoves,
            shotClock: response.state.shot_clock,
            isEndRow: true
          });
        }
        if (!useFastMode) {
          try { controlsRef.value?.$refs?.phiRef?.refresh?.(); } catch (_) {}
        }
        if (!isCurrentSelfPlaySession(sessionId)) break;
        // Pace visible steps by their total wall time, not by an extra delay
        // after request/render work. This keeps a 1,000 ms setting close to
        // one real second per visible step on both fast and normal self-play.
        const targetIntervalMs = Math.max(0, Number(selfPlayStepIntervalMs.value) || 0);
        const remainingDelayMs = Math.max(
          0,
          targetIntervalMs - (performance.now() - visibleStepStartedAt),
        );
        await new Promise(resolve => setTimeout(resolve, remainingDelayMs));
        await waitForCourtAnimation(() => isCurrentGameSession(activeGameSessionId) && isCurrentSelfPlaySession(sessionId));
      } else {
        throw new Error(response.message || 'Failed to process step.');
      }
    } catch (err) {
      if (!isCurrentGameSession(activeGameSessionId) || !isCurrentSelfPlaySession(sessionId)) break;
      error.value = err.message;
      console.error(err);
      break;
    }
  }
  // Self-play finished
  if (!isCurrentGameSession(activeGameSessionId) || !isCurrentSelfPlaySession(sessionId)) return;
  selfPlayStarting.value = false;
  selfPlayLoadingMessage.value = '';
  isSelfPlaying.value = false;
  activeFastSelfPlay.value = false;
  currentSelections.value = null;
  canReplay.value = true;
}

function handleEvalConfigChanged(nextConfig) {
  const base = defaultEvalConfig();
  const current = evalConfig.value || base;
  const merged = {
    ...base,
    ...current,
    ...(nextConfig || {}),
    skills: {
      ...base.skills,
      ...(current.skills || {}),
      ...(nextConfig?.skills || {}),
    },
    playerSkills: {
      ...(current.playerSkills || {}),
      ...(nextConfig?.playerSkills || {}),
    },
    reboundSkillSampling: {
      ...base.reboundSkillSampling,
      ...(current.reboundSkillSampling || {}),
      ...(nextConfig?.reboundSkillSampling || {}),
    },
  };
  if (merged.mode !== 'custom') {
    merged.placementEditing = false;
  }
  evalConfig.value = merged;
  if (merged.mode === 'custom') {
    refreshPlacementPreview(merged.positions, merged.ballHolder);
  }
  if (merged.mode !== 'custom') {
    shotChartTarget.value = 'team';
  }
}

function seedTemplateConfigFromGameState() {
  if (!gameState.value) return;
  const positions = (gameState.value.positions || []).map((pos) => [pos[0], pos[1]]);
  const nPlayers = positions.length;
  const existing = templateConfig.value || defaultTemplateAuthoringConfig();
  const nextJitter = {};
  const nextRole = {};
  for (let pid = 0; pid < nPlayers; pid += 1) {
    nextJitter[pid] = Number(existing?.jitterByPlayer?.[pid] ?? existing?.jitterByPlayer?.[String(pid)] ?? 1);
    nextRole[pid] = String(existing?.roleByPlayer?.[pid] ?? existing?.roleByPlayer?.[String(pid)] ?? '');
  }
  templateConfig.value = {
    ...defaultTemplateAuthoringConfig(),
    ...existing,
    positions,
    ballHolder: gameState.value.ball_holder ?? existing.ballHolder ?? null,
    shotClock: Number(gameState.value.shot_clock ?? existing.shotClock ?? 24),
    jitterByPlayer: nextJitter,
    roleByPlayer: nextRole,
  };
}

function handleTemplateConfigChanged(nextConfig) {
  const current = templateConfig.value || defaultTemplateAuthoringConfig();
  const merged = {
    ...defaultTemplateAuthoringConfig(),
    ...current,
    ...(nextConfig || {}),
    jitterByPlayer: {
      ...(current.jitterByPlayer || {}),
      ...(nextConfig?.jitterByPlayer || {}),
    },
    roleByPlayer: {
      ...(current.roleByPlayer || {}),
      ...(nextConfig?.roleByPlayer || {}),
    },
  };
  templateConfig.value = merged;

  if (gameState.value && activeControlsTab.value === 'template') {
    const patchedState = cloneState(gameState.value);
    if (Array.isArray(merged.positions) && merged.positions.length === (patchedState.positions?.length || 0)) {
      patchedState.positions = merged.positions.map((pos) => [pos[0], pos[1]]);
    }
    if (merged.ballHolder !== null && merged.ballHolder !== undefined) {
      patchedState.ball_holder = Number(merged.ballHolder);
    }
    if (merged.shotClock !== null && merged.shotClock !== undefined) {
      patchedState.shot_clock = Number(merged.shotClock);
    }
    gameState.value = patchedState;
    if (gameHistory.value.length > 0) {
      gameHistory.value[gameHistory.value.length - 1] = cloneState(patchedState);
    } else {
      gameHistory.value = [cloneState(patchedState)];
    }
  }
}

function seedEvalConfigFromGameState(copySkills = true) {
  if (!gameState.value) return;
  const positions = (gameState.value.positions || []).map((pos) => [pos[0], pos[1]]);
  const base = defaultEvalConfig();
  const offenseCount = gameState.value.offense_ids?.length || 0;
  const sourceSkills =
    gameState.value.offense_shooting_pct_sampled ||
    gameState.value.offense_shooting_pct_by_player ||
    null;
  const skills = { ...base.skills };
  const liveReboundSkills = gameState.value.player_rebound_skills || {};
  const allIds = [
    ...(gameState.value.offense_ids || []),
    ...(gameState.value.defense_ids || []),
  ];
  const reboundSkills = allIds.map((pid) => {
    const value = liveReboundSkills?.[String(pid)] ?? liveReboundSkills?.[pid] ?? 0;
    const numeric = Number(value);
    return Number.isFinite(numeric) ? numeric : 0;
  });
  const existingReboundSkills = Array.isArray(evalConfig.value?.reboundSkills)
    ? evalConfig.value.reboundSkills
    : [];
  const preservePinnedReboundSkills = Boolean(evalConfig.value?.reboundSkillsPinned);
  if (copySkills && sourceSkills) {
    skills.layup = Array.from({ length: offenseCount }, (_, idx) => probToPercent(sourceSkills?.layup?.[idx]));
    skills.three_pt = Array.from({ length: offenseCount }, (_, idx) => probToPercent(sourceSkills?.three_pt?.[idx]));
    skills.dunk = Array.from({ length: offenseCount }, (_, idx) => probToPercent(sourceSkills?.dunk?.[idx]));
  }
  evalConfig.value = {
    ...base,
    ...evalConfig.value,
    positions,
    ballHolder: gameState.value.ball_holder ?? evalConfig.value.ballHolder,
    skills: copySkills ? skills : (evalConfig.value?.skills || skills),
    reboundSkills: preservePinnedReboundSkills && existingReboundSkills.length
      ? existingReboundSkills
      : reboundSkills,
    reboundSkillsPinned: preservePinnedReboundSkills,
  };
}

function ensureEvalPositionsInitialized() {
  if (!gameState.value) return;
  const nPlayers = (gameState.value.offense_ids?.length || 0) + (gameState.value.defense_ids?.length || 0);
  if (!Array.isArray(evalConfig.value.positions) || evalConfig.value.positions.length !== nPlayers) {
    seedEvalConfigFromGameState(false);
  }
}

function handleEvalPlacementUpdate({ playerId, q, r }) {
  if (playerId === undefined || playerId === null) return;
  ensureEvalPositionsInitialized();
  const positions = Array.isArray(evalConfig.value.positions)
    ? evalConfig.value.positions.map((pos) => [pos[0], pos[1]])
    : [];
  positions[playerId] = [q, r];
  handleEvalConfigChanged({ positions });
  refreshPlacementPreview(positions, evalConfig.value.ballHolder);
}

function ensureTemplatePositionsInitialized() {
  if (!gameState.value) return;
  const nPlayers = (gameState.value.offense_ids?.length || 0) + (gameState.value.defense_ids?.length || 0);
  if (!Array.isArray(templateConfig.value.positions) || templateConfig.value.positions.length !== nPlayers) {
    seedTemplateConfigFromGameState();
  }
}

function handleTemplatePlacementUpdate({ playerId, q, r }) {
  if (playerId === undefined || playerId === null) return;
  ensureTemplatePositionsInitialized();
  const positions = Array.isArray(templateConfig.value.positions)
    ? templateConfig.value.positions.map((pos) => [pos[0], pos[1]])
    : [];
  positions[playerId] = [q, r];
  handleTemplateConfigChanged({ positions });
}

function handlePassLabConfigChanged(config) {
  const positions = Array.isArray(config?.positions)
    ? config.positions.map((pos) => Array.isArray(pos) ? [Number(pos[0]) || 0, Number(pos[1]) || 0] : [0, 0])
    : [];
  passLabBoardConfig.value = {
    active: Boolean(config?.active),
    positions,
    ballHolder: config?.ballHolder ?? null,
    passProbs: config?.passProbs && typeof config.passProbs === 'object' ? { ...config.passProbs } : {},
  };
}

function handlePassLabPlacementUpdate({ playerId, q, r }) {
  if (playerId === undefined || playerId === null) return;
  const next = Array.isArray(passLabBoardConfig.value.positions)
    ? passLabBoardConfig.value.positions.map((pos) => [pos[0], pos[1]])
    : [];
  next[Number(playerId)] = [Number(q) || 0, Number(r) || 0];
  passLabBoardConfig.value = {
    ...passLabBoardConfig.value,
    positions: next,
  };
  controlsRef.value?.handlePassLabPlacementUpdate?.({ playerId, q, r });
}

function handleBoardPlacementUpdate(payload) {
  if (isTemplatePlacementMode.value) {
    handleTemplatePlacementUpdate(payload);
    return;
  }
  if (isPassLabPlacementMode.value) {
    handlePassLabPlacementUpdate(payload);
    return;
  }
  handleEvalPlacementUpdate(payload);
}

function buildCustomEvalSetup() {
  if (!gameState.value) return null;
  const reboundSkillSampling = evalConfig.value.reboundSkillSampling || {};
  const useConstrainedReboundSampling = String(reboundSkillSampling.mode || 'model') === 'constrained_gaussian';
  const isCustomMode = evalConfig.value.mode === 'custom';
  if (!isCustomMode && !useConstrainedReboundSampling) return null;
  const usePinnedPlacement = isCustomMode && !!evalConfig.value.placementEditing;
  const shootingMode = isCustomMode ? (evalConfig.value.shootingMode || 'random') : 'random';
  const payload = {
    shooting_mode: shootingMode,
  };

  if (isCustomMode && evalConfig.value.playerSkillsPinned) {
    const totalPlayers = Number(gameState.value.positions?.length || 0);
    const profiles = evalConfig.value.playerSkills || {};
    const requiredSkills = [
      'layup',
      'three_pt',
      'dunk',
      'rebound',
      'pressure',
      'shot_contest',
      'steal',
      'ball_handling',
      'passing',
    ];
    const shotDefense = gameState.value.shot_defense_parameters || {};
    const needsNewSkills = shotDefense.rim_protection_enabled || shotDefense.contested_shooting_enabled;
    const normalizedProfiles = {};
    for (let playerId = 0; playerId < totalPlayers; playerId += 1) {
      const raw = profiles[String(playerId)] ?? profiles[playerId];
      if (!raw || typeof raw !== 'object') {
        throw new Error(`Pinned roster is missing Player ${playerId}.`);
      }
      const profile = {};
      const profileSkills = [...requiredSkills, ...['rim_protection', 'contested_shooting'].filter(
        (name) => needsNewSkills || raw[name] !== undefined,
      )];
      for (const skillName of profileSkills) {
        const value = Number(raw[skillName]);
        if (!Number.isFinite(value)) {
          throw new Error(`Pinned roster has an invalid ${skillName} value for Player ${playerId}.`);
        }
        profile[skillName] = ['layup', 'three_pt', 'dunk'].includes(skillName)
          ? percentToProbClamp(value)
          : value;
      }
      normalizedProfiles[String(playerId)] = profile;
    }
    payload.player_skills = normalizedProfiles;
  }

  // In custom eval mode, placement editing controls whether we pin placement.
  // If disabled, backend reset uses randomized spawn positions + random offensive ball handler.
  if (usePinnedPlacement) {
    const nPlayers = (gameState.value.offense_ids?.length || 0) + (gameState.value.defense_ids?.length || 0);
    let positions = Array.isArray(evalConfig.value.positions) ? evalConfig.value.positions : [];
    if (positions.length !== nPlayers && gameState.value.positions) {
      positions = (gameState.value.positions || []).map((pos) => [pos[0], pos[1]]);
    }
    if (positions.length !== nPlayers) {
      throw new Error(`Custom setup requires ${nPlayers} positions (found ${positions.length}).`);
    }
    const offenseIds = gameState.value.offense_ids || [];
    const defaultBall = offenseIds.length ? offenseIds[0] : 0;
    const rawBh = evalConfig.value.ballHolder ?? gameState.value.ball_holder ?? defaultBall;
    const ballHolder = offenseIds.includes(rawBh) ? rawBh : defaultBall;
    payload.initial_positions = positions;
    payload.ball_holder = ballHolder;
  }

  if (!payload.player_skills && shootingMode === 'fixed') {
    const offenseCount = gameState.value.offense_ids?.length || 0;
    const skills = evalConfig.value.skills || {};
    const toProb = (arrKey) =>
      Array.from({ length: offenseCount }, (_, idx) => percentToProbClamp(skills?.[arrKey]?.[idx] ?? 0));
    payload.offense_skills = {
      layup: toProb('layup'),
      three_pt: toProb('three_pt'),
      dunk: toProb('dunk'),
    };
  }
  const reboundSkills = Array.isArray(evalConfig.value.reboundSkills) ? evalConfig.value.reboundSkills : [];
  const allReboundSkillIds = [
    ...(gameState.value.offense_ids || []),
    ...(gameState.value.defense_ids || []),
  ].map((pid) => Number(pid));
  const totalPlayers = (gameState.value.offense_ids?.length || 0) + (gameState.value.defense_ids?.length || 0);
  const usePinnedReboundSkills = isCustomMode && Boolean(evalConfig.value.reboundSkillsPinned) && reboundSkills.length;
  if (!payload.player_skills && usePinnedReboundSkills) {
    const skillsByPlayerId = Array.from({ length: totalPlayers }, () => 0);
    allReboundSkillIds.forEach((pid, idx) => {
      const numeric = Number(reboundSkills[idx] ?? 0);
      if (Number.isInteger(pid) && pid >= 0 && pid < totalPlayers && Number.isFinite(numeric)) {
        skillsByPlayerId[pid] = numeric;
      }
    });
    payload.rebound_skills = skillsByPlayerId;
  } else if (!payload.player_skills && useConstrainedReboundSampling) {
    payload.rebound_skill_sampling = {
      mode: 'constrained_gaussian',
      std: Math.max(0, Number(reboundSkillSampling.std ?? 1.0)),
      target_edge: Number(reboundSkillSampling.targetEdge ?? 0.0),
      tolerance: Math.max(0, Number(reboundSkillSampling.tolerance ?? 0.25)),
      max_attempts: Math.max(1, Math.floor(Number(reboundSkillSampling.maxAttempts ?? 5000))),
    };
  }
  return payload;
}

async function refreshPlacementPreview(positionsOverride = null, ballHolderOverride = null) {
  try {
    if (!gameState.value || evalConfig.value.mode !== 'custom') return;
    ensureEvalPositionsInitialized();
    const positions = positionsOverride || evalConfig.value.positions;
    const ballHolder = ballHolderOverride ?? evalConfig.value.ballHolder;
    if (!Array.isArray(positions) || ballHolder === null || ballHolder === undefined) return;
    const res = await previewPassSteal(positions, ballHolder);
    placementPassPreview.value = res?.pass_steal_probabilities || {};
  } catch (err) {
    console.warn('[App] Failed to refresh placement preview:', err);
  }
}

async function handleEvaluation() {
  if (!gameState.value || isEvaluating.value) return;
  
  const numEpisodes = Math.max(1, Math.min(evalNumEpisodes.value, 1000000));
  shotAccumulator.value = {};
  reboundAccumulator.value = {};
  positioningAccumulator.value = {};
  selectedReboundShotKey.value = '';
  selectedReboundShotKeys.value = [];
  assistLinksByPair.value = {};
  assistLinksByType.value = emptyAssistLinkTypeMap();
  passLinksByPair.value = {};
  completedPassLinksByPair.value = {};
  potentialAssistLinksByPair.value = {};
  potentialAssistLinksByType.value = emptyAssistLinkTypeMap();
  sankeyFlowMode.value = 'assisted';
  sankeyShotType.value = 'all';
  clearReboundPreview();
  evalVisualizationTeam.value = 'player';
  shotChartTarget.value = 'team';
  perPlayerEvalStats.value = {};
  perIntentEvalStats.value = {};
  
  // Reset stats at the beginning
  console.log('[App] Resetting stats before evaluation');
  if (controlsRef.value?.resetStats) {
    controlsRef.value.resetStats();
  }
  
  // Set UI state immediately to show we're evaluating
  isEvaluating.value = true;
  startEvaluationProgressPolling(numEpisodes);
  error.value = null;
  
  // Give UI a chance to update before blocking on API call
  await nextTick();
  
  try {
    console.log(`[App] Starting evaluation: ${numEpisodes} episodes, playerDeterministic=${playerDeterministic.value}, opponentDeterministic=${opponentDeterministic.value}`);
    
    let customSetup = null;
    try {
      customSetup = buildCustomEvalSetup();
    } catch (setupErr) {
      throw new Error(setupErr.message || 'Invalid custom eval setup');
    }
    
    // Run evaluation on backend (this will block until all episodes complete)
    const response = await runEvaluation(
      numEpisodes,
      playerDeterministic.value,
      opponentDeterministic.value,
      customSetup,
      !!evalConfig.value.randomizeOffensePermutation,
      evalConfig.value.intentSelectionMode || 'learned_sample',
      {
        mode: evalConfig.value.startTemplateMode || 'checkpoint',
        prob: Number(evalConfig.value.startTemplateProb ?? 1.0),
        jitterScale: Number(evalConfig.value.startTemplateJitterScale ?? 0.0),
        mirrorProb: Number(evalConfig.value.startTemplateMirrorProb ?? 0.0),
      },
      evalConfig.value.envOverrides || null,
      !!evalConfig.value.actionModeMatrix,
      null,
    );
    
  if (response.status === 'success' && Array.isArray(response.results)) {
    console.log(`[App] Evaluation completed: ${response.results.length} episodes - processing all results immediately`);

    const lastEpisodeState = response.results.length > 0
      ? response.results[response.results.length - 1]?.final_state
      : null;

    if (controlsRef.value?.applyEvaluationStats) {
      const teamName =
        response?.current_state?.user_team_name
        || gameState.value?.user_team_name
        || 'OFFENSE';
      controlsRef.value.applyEvaluationStats(
        response.results,
        response.per_player_stats || {},
        teamName,
        response.eval_diagnostics || {}
      );
    } else {
      for (const result of response.results) {
        if (controlsRef.value?.recordEpisodeStats && result.final_state?.done) {
          await controlsRef.value.recordEpisodeStats(result.final_state, true, result);
        }
      }
    }

    console.log('[App] Evaluation stats hydrated');
      if (!response.shot_accumulator) {
        console.warn('[App] No shot_accumulator returned from evaluation');
      }
      shotAccumulator.value = normalizeShotAccumulator(response.shot_accumulator || {});
      reboundAccumulator.value = normalizeReboundAccumulator(response.rebound_accumulator || {});
      positioningAccumulator.value = normalizePositioningAccumulator(response.positioning_accumulator || {});
      const selectedSourceMap = positioningHeatmapEnabled.value ? positioningAccumulator.value : reboundAccumulator.value;
      if (!selectedSourceMap[selectedReboundShotKey.value]) selectedReboundShotKey.value = '';
      const evalDiagnostics = response.eval_diagnostics || {};
      assistLinksByPair.value = normalizeAssistLinkMap(evalDiagnostics.assist_links);
      assistLinksByType.value = normalizeAssistLinkMapByType(evalDiagnostics.assist_links_by_type);
      passLinksByPair.value = normalizeAssistLinkMap(evalDiagnostics.pass_links);
      completedPassLinksByPair.value = normalizeAssistLinkMap(evalDiagnostics.completed_pass_links);
      potentialAssistLinksByPair.value = normalizeAssistLinkMap(
        evalDiagnostics.potential_assist_links,
      );
      potentialAssistLinksByType.value = normalizeAssistLinkMapByType(
        evalDiagnostics.potential_assist_links_by_type,
      );
      perPlayerEvalStats.value = response.per_player_stats || {};
      perIntentEvalStats.value = response.per_intent_stats || {};
      await nextTick();
      if (controlsRef.value?.showStatsTab) {
        controlsRef.value.showStatsTab();
      }
      try {
        const totals = Object.values(perPlayerEvalStats.value || {}).reduce(
          (acc, row) => {
            acc.shots += Number(row?.shots || 0);
            acc.makes += Number(row?.makes || 0);
            return acc;
          },
          { shots: 0, makes: 0 },
        );
        console.log('[App] Eval aggregate (all players):', totals);
      } catch (_) {
        // no-op
      }
      console.log('[App] Shot accumulator keys:', Object.keys(shotAccumulator.value || {}).length, 'data:', shotAccumulator.value);
      
      // Update game state to the fresh state from backend (after evaluation reset)
      // This ensures the UI shows a playable game, not the last episode's final state
      if (response.current_state) {
        console.log('[App] Updating gameState to fresh state from backend');
        gameState.value = response.current_state;
        gameHistory.value = [response.current_state];
        // Exit placement/preview mode so shot charts and live controls render normally
        evalConfig.value = defaultEvalConfig();
        placementPassPreview.value = {};
      } else if (lastEpisodeState) {
        // Fallback for older backend versions
        console.log('[App] Updating gameState to show last episode (isEvaluating still true)');
        gameState.value = lastEpisodeState;
        gameHistory.value = [lastEpisodeState];
      }
      
      // Wait for Vue to process all reactive updates (including watchers) before setting isEvaluating to false
      await nextTick();
      console.log('[App] nextTick completed, watchers should have run with isEvaluating=true');
    } else {
      throw new Error('Invalid evaluation response');
    }
  } catch (err) {
    evalProgress.value = {
      ...evalProgress.value,
      running: false,
      status: 'failed',
      error: err.message,
    };
    error.value = `Evaluation failed: ${err.message}`;
    console.error('[App] Evaluation error:', err);
  } finally {
    stopEvaluationProgressPolling();
    if (!evalProgress.value.error) {
      const total = Number(evalProgress.value.total || numEpisodes || 0);
      const completed = Math.max(Number(evalProgress.value.completed || 0), total);
      evalProgress.value = {
        ...evalProgress.value,
        running: false,
        completed,
        total,
        fraction: total > 0 ? 1 : 0,
        status: 'completed',
      };
    }
    console.log('[App] Setting isEvaluating to false');
    isEvaluating.value = false;
  }
}

function handleEvalRunRequested(payload) {
  if (payload?.numEpisodes) {
    evalNumEpisodes.value = payload.numEpisodes;
  }
  if (payload?.config) {
    handleEvalConfigChanged(payload.config);
  }
  refreshPlacementPreview(payload?.config?.positions, payload?.config?.ballHolder);
  handleEvaluation();
}

const liveButtonsDisabled = computed(() =>
  Boolean(situationDraft.value) || situationBusy.value || isManualStepping.value || isReplaying.value || transportBusy.value || templateSandboxMode.value || (!situationActive.value && (activeControlsTab.value === 'eval' || activeControlsTab.value === 'template'))
);

function animatedFlashKindsForState(state) {
  const results = state?.last_action_results;
  if (!results) return { hasShot: false, hasPass: false, hasRebound: false };

  const hasShot = Boolean(results.shots && Object.keys(results.shots).length > 0);
  const hasRebound = Boolean(results.rebound)
    || (Array.isArray(results.rebounds) && results.rebounds.length > 0);
  const hasPass = Boolean(
    results.passes &&
    Object.values(results.passes).some(
      (passRes) =>
        passRes &&
        passRes.success &&
        Number.isFinite(Number(passRes.target))
    ),
  ) || Boolean(
    Array.isArray(results.turnovers)
    && results.turnovers.some((turnover) => String(turnover?.reason || '').toLowerCase() === 'steal')
  );

  return { hasShot, hasPass, hasRebound };
}

function reboundResultForState(state) {
  const results = state?.last_action_results;
  return results?.rebound || (Array.isArray(results?.rebounds) ? results.rebounds[0] : null);
}

function actionDistanceForState(state, kind) {
  const positions = state?.last_action_results?.pre_action_positions || state?.positions;
  if (!Array.isArray(positions)) return 0;

  if (kind === 'pass') {
    const results = state?.last_action_results;
    const passes = results?.passes && typeof results.passes === 'object' ? results.passes : {};
    const successfulPass = Object.entries(passes).find(([rawPasserId, pass]) => (
      Number.isFinite(Number(rawPasserId))
      && pass?.success
      && Number.isFinite(Number(pass.target))
    ));
    if (successfulPass) {
      const [rawPasserId, pass] = successfulPass;
      return hexDistance(positions[Number(rawPasserId)], positions[Number(pass.target)]);
    }
    const steal = Array.isArray(results?.turnovers)
      ? results.turnovers.find((turnover) => (
        String(turnover?.reason || '').toLowerCase() === 'steal'
        && Number.isFinite(Number(turnover?.player_id))
        && Number.isFinite(Number(turnover?.stolen_by))
      ))
      : null;
    return steal
      ? hexDistance(positions[Number(steal.player_id)], positions[Number(steal.stolen_by)])
      : 0;
  }

  if (kind === 'shot') {
    const shots = state?.last_action_results?.shots;
    const shot = shots && typeof shots === 'object'
      ? Object.entries(shots).find(([rawShooterId]) => Number.isFinite(Number(rawShooterId)))
      : null;
    if (!shot) return 0;
    return hexDistance(positions[Number(shot[0])], state?.basket_position);
  }

  if (kind === 'rebound') {
    const rebound = reboundResultForState(state);
    const winnerId = Number(rebound?.winner ?? rebound?.winner_player_id ?? rebound?.player_id);
    return hexDistance(state?.basket_position, positions[winnerId]);
  }

  return 0;
}

function gifActionTimingForState(state, kind) {
  const baseDurationMs = kind === 'rebound'
    ? Math.max(moveTransitionMs.value, REBOUND_STEP_DURATION_MS)
    : Math.max(200, moveTransitionMs.value);
  return actionAnimationTiming(kind, actionDistanceForState(state, kind), baseDurationMs);
}

function captureOffsets(durationMs, frameCount) {
  const duration = Math.max(0, Number(durationMs) || 0);
  const count = Math.max(1, Math.trunc(Number(frameCount) || 1));
  if (count === 1) return [duration];
  return Array.from({ length: count }, (_, index) => Math.round(duration * index / (count - 1)));
}

function stateHasPositionChange(previousState, state) {
  const previous = previousState?.positions;
  const current = state?.positions;
  if (!Array.isArray(previous) || !Array.isArray(current) || previous.length !== current.length) {
    return false;
  }
  return current.some((position, index) => (
    !Array.isArray(position)
    || !Array.isArray(previous[index])
    || position[0] !== previous[index][0]
    || position[1] !== previous[index][1]
  ));
}

function captureOffsetsForState(previousState, state) {
  if (gameBoardRef.value?.isThreeActive()) {
    const duration = gifPlaybackDurationForState(state);
    const fps = ({ fast: 12, standard: 20, smooth: 30 }[gifAnimationDetail.value] || 20);
    return captureOffsets(duration, Math.max(2, Math.ceil(duration / 1000 * fps)));
  }
  const { hasShot, hasPass, hasRebound } = animatedFlashKindsForState(state);
  const moveEnd = moveTransitionMs.value;
  const detail = GIF_CAPTURE_DETAIL[gifAnimationDetail.value] || GIF_CAPTURE_DETAIL.standard;
  if (hasRebound) {
    const timing = gifActionTimingForState(state, 'rebound');
    return captureOffsets(
      timing.durationMs,
      actionAnimationFrameCount('rebound', timing.distance, detail.rebound),
    );
  }
  if (hasShot) {
    const timing = gifActionTimingForState(state, 'shot');
    return captureOffsets(
      timing.durationMs,
      actionAnimationFrameCount('shot', timing.distance, detail.action),
    );
  }
  if (hasPass) {
    const timing = gifActionTimingForState(state, 'pass');
    return captureOffsets(
      timing.durationMs,
      actionAnimationFrameCount('pass', timing.distance, detail.action),
    );
  }
  return captureOffsets(moveEnd, stateHasPositionChange(previousState, state) ? detail.movement : 1);
}

function gifPlaybackDurationForState(state) {
  if (gameBoardRef.value?.isThreeActive()) return transitionDurationMs(state, moveTransitionMs.value);
  const { hasShot, hasPass, hasRebound } = animatedFlashKindsForState(state);
  if (hasRebound) return gifActionTimingForState(state, 'rebound').durationMs;
  if (hasShot) return gifActionTimingForState(state, 'shot').durationMs;
  if (hasPass) return gifActionTimingForState(state, 'pass').durationMs;
  const baseDurationMs = Math.max(200, gifStepDurationMs.value || BASE_STEP_DURATION_MS);
  return baseDurationMs;
}

function isCompletedMultiPossessionGame(state) {
  return state?.enable_multi_possession === true && state?.done === true;
}

function reboundProgressForStateOffset(state, offsetMs) {
  const { hasRebound } = animatedFlashKindsForState(state);
  if (!hasRebound) return 1;
  const durationMs = gifPlaybackDurationForState(state);
  return durationMs > 0 ? Math.min(1, offsetMs / durationMs) : 1;
}

function movementAnimationDurationForState(state) {
  const { hasShot, hasPass } = animatedFlashKindsForState(state);
  if (hasShot) return gifActionTimingForState(state, 'shot').durationMs;
  if (hasPass) return gifActionTimingForState(state, 'pass').durationMs;
  return moveTransitionMs.value;
}

function interpolateState(prevState, currState, t) {
  if (!currState) return null;
  const clampedT = Math.max(0, Math.min(1, t));
  if (!prevState || !prevState.positions || !currState.positions) {
    return currState;
  }
  const positions = currState.positions.map((pos, idx) => {
    const prev = prevState.positions?.[idx] || pos;
    const [q1, r1] = prev;
    const [q2, r2] = pos;
    return [
      q1 + (q2 - q1) * clampedT,
      r1 + (r2 - r1) * clampedT,
    ];
  });
  return {
    ...currState,
    positions,
  };
}

const isSavingEpisode = ref(false);
const episodeSaveProgress = ref('');

function previewGifRangeFrame(frameNumber) {
  const states = episodeStatesForExport();
  if (states.length === 0) return;

  cancelReplayAnimation();
  if (replayStates.value !== states) {
    replayStates.value = hydrateEpisodeSkillMetadata(states).map(cloneState);
  }
  isManualStepping.value = true;
  applyReplayStateAtIndex(frameNumber - 1);
}

function handleGifRangeBoundaryInput(boundary, event) {
  const range = updateEpisodeFrameBoundary(
    {
      start: gifRangeStartFrame.value,
      end: gifRangeEndFrame.value,
    },
    boundary,
    event?.target?.value,
    episodeFrameCount.value,
  );
  applyGifFrameRange(range);
  previewGifRangeFrame(boundary === 'start' ? range.start : range.end);
}

async function handleSaveEpisode() {
  if (situationDraft.value || situationBusy.value) return;
  if (isSavingEpisode.value || isSelfPlaying.value || selfPlayStarting.value || isStepRunning.value) return;
  isSavingEpisode.value = true;
  cancelEpisodeExport.value = false;
  const savedReplayPaused = isReplayPaused.value;
  isReplayPaused.value = true;
  const exportThree = Boolean(gameBoardRef.value?.isThreeActive());
  let writer;
  const savedStepIndex = currentStepIndex.value;
  const savedHistory = gameHistory.value;
  try {
    disableTransitionsForCapture.value = true;
    moveProgressForCapture.value = 1;
    reboundProgressForCapture.value = 1;
    showEndGameOutcomeForCapture.value = false;
    await nextTick();
    // Check if we have episode states to render. Prefer the longest history so
    // self-play possessions that continue after offensive rebounds are not truncated
    // by a shorter/manual replay buffer.
    const states = episodeStatesForExport();
    
    if (!states || states.length === 0) {
      alert('No episode states available to save');
      return;
    }
    
    const selection = buildEpisodeFrameSelection(
      states,
      gifRangeStartFrame.value,
      gifRangeEndFrame.value,
    );
    applyGifFrameRange(selection.range);
    console.log(
      `[handleSaveEpisode] Generating episode frames ${selection.range.start}`
      + `–${selection.range.end} of ${states.length}...`,
    );
    
    // Capture binary PNGs and transfer bounded batches. This avoids both
    // base64 expansion and an HTTP round trip for every animation frame.
    writer = await startEpisodeExport(episodeExportFormat.value, {
      includeAudio: episodeExportFormat.value === 'mp4' && episodeIncludeMusic.value,
      audioVolume: musicVolume.value,
    });
    let frameCount = 0;
    // Absolute presentation time keeps the dribble phase continuous across
    // states, including variable shot/rebound durations and partial exports.
    let elapsedMs = 0;
    const stateStartTimes = states.map(state => {
      const start = elapsedMs; elapsedMs += gifPlaybackDurationForState(state); return start;
    });
    let pendingFrames = [];
    const flushPendingFrames = async () => {
      if (pendingFrames.length === 0) return;
      const first = pendingFrames[0].index + 1;
      const last = pendingFrames[pendingFrames.length - 1].index + 1;
      episodeSaveProgress.value = `Uploading frames ${first}–${last}`;
      await writer.appendBatch(pendingFrames);
      pendingFrames = [];
    };
    for (const entry of selection.entries) {
      const i = entry.index;
      try {
        episodeSaveProgress.value = `Saving frame ${entry.frameNumber}/${states.length}`;
        // Update currentStepIndex so boardSelectedActions shows correct actions for this frame
        currentStepIndex.value = i;
        
        // Temporarily set the game history to show this state
        const tempHistory = states.slice(0, i + 1);
        gameHistory.value = tempHistory;
        
        const previousState = entry.previousState;
        const offsets = captureOffsetsForState(previousState, entry.state);
        const stepDurationMs = gifPlaybackDurationForState(entry.state);
        const frameDurationMs = stepDurationMs / offsets.length;
        const isFinalGameState = i === states.length - 1 && isCompletedMultiPossessionGame(entry.state);

        for (const offset of offsets) {
          // Capture uses explicit progress props while CSS transitions are
          // disabled. The offsets define the visual state and GIF timing; they
          // do not require waiting through the live animation in real time.
          const moveDurationMs = movementAnimationDurationForState(entry.state);
          const moveT = moveDurationMs > 0 ? Math.min(1, offset / moveDurationMs) : 1;
          const reboundT = reboundProgressForStateOffset(entry.state, offset);
          const isFinalCaptureFrame = isFinalGameState && offset === offsets[offsets.length - 1];
          if (cancelEpisodeExport.value) throw new Error('Export cancelled');
          threeProgressForCapture.value = stepDurationMs > 0 ? Math.min(1, offset / stepDurationMs) : 1;
          threeTimeForCapture.value = stateStartTimes[i] + offset;
          moveProgressForCapture.value = moveT;
          reboundProgressForCapture.value = reboundT;
          // Keep terminal actions visible during their animation. End Game is
          // rendered only for the final one-second hold after that action.
          showEndGameOutcomeForCapture.value = isFinalCaptureFrame;
          const interpState = exportThree ? entry.state : interpolateState(previousState, entry.state, moveT);
          const tempHistory = [...states.slice(0, i), interpState];
          gameHistory.value = tempHistory;
          // Vue must commit the explicit visual state before it is cloned into
          // a PNG, but no timer is necessary after this DOM update.
          // eslint-disable-next-line no-await-in-loop
          await nextTick();

          // Render this state as PNG
          if (gameBoardRef.value && gameBoardRef.value.renderStateToPngBlob) {
            if (Boolean(gameBoardRef.value.isThreeActive()) !== exportThree) {
              throw new Error('Court view changed during export. Please retry in the selected view.');
            }
            // eslint-disable-next-line no-await-in-loop
            const png = await gameBoardRef.value.renderStateToPngBlob({
              width: normalizedGifWidthPx(),
            });
            if (!png) throw new Error('Board renderer returned an empty image');
            pendingFrames.push({
              index: frameCount,
              png,
              duration: isFinalCaptureFrame ? END_GAME_GIF_HOLD_SECONDS : frameDurationMs / 1000,
            });
            frameCount += 1;
            if (pendingFrames.length >= GIF_EXPORT_BATCH_SIZE) {
              // eslint-disable-next-line no-await-in-loop
              await flushPendingFrames();
            }
          } else {
            throw new Error('Game board is unavailable for capture');
          }
        }
      } catch (err) {
        throw new Error(`Could not capture frame ${entry.frameNumber}: ${err.message}`);
      }
    }
    
    // Restore the original state
    currentStepIndex.value = savedStepIndex;
    gameHistory.value = savedHistory;
    moveProgressForCapture.value = 1;
    reboundProgressForCapture.value = 1;
    showEndGameOutcomeForCapture.value = true;
    
    if (frameCount === 0) {
      alert('Failed to generate any frames');
      return;
    }
    
    await flushPendingFrames();
    if (cancelEpisodeExport.value) throw new Error('Export cancelled');
    episodeEncoding.value = true;
    episodeSaveProgress.value = `Encoding ${frameCount} frames as ${episodeExportFormat.value.toUpperCase()}…`;
    const res = await writer.finish();
    alert(`Episode saved to ${res.file_path}`);
  } catch (e) {
    if (!cancelEpisodeExport.value) console.error('Failed to save episode:', e);
    if (!cancelEpisodeExport.value) alert(`Failed to save episode: ${e.message}`);
  } finally {
    await writer?.abort().catch((error) => console.warn('Could not clean up episode export:', error));
    currentStepIndex.value = savedStepIndex;
    gameHistory.value = savedHistory;
    disableTransitionsForCapture.value = false;
    moveProgressForCapture.value = 1;
    reboundProgressForCapture.value = 1;
    showEndGameOutcomeForCapture.value = true;
    isSavingEpisode.value = false;
    episodeSaveProgress.value = '';
    threeProgressForCapture.value = 1;
    episodeEncoding.value = false;
    isReplayPaused.value = savedReplayPaused;
  }
}

async function handleReplay() {
  if (situationDraft.value || situationBusy.value) return;
  try {
    const res = await replayLastEpisode();
    if (res.status === 'success' && Array.isArray(res.states) && res.states.length > 0) {
      await animateReplayStates(res.states);
    } else {
      throw new Error('Invalid replay response');
    }
  } catch (e) {
    alert(`Failed to replay episode: ${e.message}`);
  }
}

function applyReplayStateAtIndex(index) {
  if (!Array.isArray(replayStates.value) || replayStates.value.length === 0) return;
  const clampedIndex = Math.max(0, Math.min(replayStates.value.length - 1, Number(index) || 0));
  currentStepIndex.value = clampedIndex;
  const currentState = replayStates.value[clampedIndex];
  gameState.value = currentState;
  syncPolicyProbsFromState(currentState);
  gameHistory.value = replayStates.value.slice(0, clampedIndex + 1).map(cloneState);
}

function cancelReplayAnimation() {
  replayAnimationRunId += 1;
  isReplaying.value = false;
  isReplayPaused.value = false;
}

async function waitForReplayStep(durationMs, runId) {
  const pollMs = 50;
  let remainingMs = Math.max(0, Number(durationMs) || 0);
  while (remainingMs > 0) {
    if (runId !== replayAnimationRunId) return false;
    if (isReplayPaused.value) {
      // eslint-disable-next-line no-await-in-loop
      await new Promise((resolve) => setTimeout(resolve, pollMs));
      continue;
    }
    const chunkMs = Math.min(pollMs, remainingMs);
    // eslint-disable-next-line no-await-in-loop
    await new Promise((resolve) => setTimeout(resolve, chunkMs));
    remainingMs -= chunkMs;
  }
  return runId === replayAnimationRunId;
}

async function waitForCourtAnimation(shouldContinue) {
  await nextTick();
  // A fast policy response must not cut off the pass, release, flight or catch.
  // Use actual presentation completion, including pauses and delayed frames.
  while (shouldContinue() && gameBoardRef.value?.isThreeActive()
    && gameBoardRef.value?.getPresentationSnapshot()?.progress < 1) {
    await new Promise(resolve => setTimeout(resolve, 50));
  }
}

async function animateReplayStates(states, startIndex = 0, fromCurrentRecording = false) {
  if (!Array.isArray(states) || states.length === 0) {
    throw new Error('Invalid replay state sequence');
  }

  const runId = ++replayAnimationRunId;
  const replayGameSession = gameSessionId;
  replayStates.value = hydrateEpisodeSkillMetadata(states).map(cloneState);
  liveReplay.value = fromCurrentRecording;
  isReplaying.value = true;
  isReplayPaused.value = false;
  isManualStepping.value = false;
  gameHistory.value = replayStates.value.slice(0, startIndex).map(cloneState);
  const stepDurationMs = fromCurrentRecording
    ? Math.max(0, Number(selfPlayStepIntervalMs.value) || 0)
    : Math.max(200, gifStepDurationMs.value || BASE_STEP_DURATION_MS);
  let completed = true;

  try {
    for (let idx = startIndex; idx < replayStates.value.length; idx += 1) {
      if (runId !== replayAnimationRunId) {
        completed = false;
        return;
      }
      applyReplayStateAtIndex(idx);
      // eslint-disable-next-line no-await-in-loop
      const shouldContinue = await waitForReplayStep(stepDurationMs, runId);
      if (!shouldContinue) {
        completed = false;
        return;
      }
      await waitForCourtAnimation(() => runId === replayAnimationRunId);
      // Pause at the final frame must also pause the handoff to live play,
      // including zero-delay playback or an already-finished 3D animation.
      while (isReplayPaused.value && runId === replayAnimationRunId) {
        await new Promise(resolve => setTimeout(resolve, 50));
      }
    }
  } finally {
    if (runId === replayAnimationRunId) {
      isReplaying.value = false;
      isReplayPaused.value = false;
    }
  }

  if (!completed || runId !== replayAnimationRunId || replayGameSession !== gameSessionId) return;
  isManualStepping.value = true;
  applyReplayStateAtIndex(replayStates.value.length - 1);
  if (fromCurrentRecording && !gameState.value?.done) {
    isManualStepping.value = false;
    handleSelfPlayButton(true);
  }
}

async function handleCounterfactualReplayLoaded(payload) {
  try {
    await animateReplayStates(payload?.states || []);
  } catch (e) {
    alert(`Failed to replay counterfactual branch: ${e.message}`);
  }
}

async function handleManualReplay(showAlert = false, keepCurrentView = true) {
  const replayGameSession = gameSessionId;
  try {
    const res = await replayLastEpisode();
    if (replayGameSession !== gameSessionId) return;
    if (res.status === 'success' && Array.isArray(res.states) && res.states.length > 0) {
      // Store states for manual stepping
      replayStates.value = hydrateEpisodeSkillMetadata(res.states).map(cloneState);
      liveReplay.value = Boolean(replayStates.value.at(-1)?.situation_frame_id);
      resetGifFrameRange(replayStates.value.length);
      isManualStepping.value = true;
      isReplayPaused.value = false;
      
      // Debug: check if policy probs are stored
      console.log('[handleManualReplay] First state has policy_probabilities:', !!res.states[0].policy_probabilities);
      console.log('[handleManualReplay] Last state has policy_probabilities:', !!res.states[res.states.length - 1].policy_probabilities);
      
      if (keepCurrentView) {
        // Keep showing current state (usually the final state), start from end
        applyReplayStateAtIndex(replayStates.value.length - 1);
      } else {
        // Reset to beginning
        applyReplayStateAtIndex(0);
      }
    } else {
      throw new Error('Invalid replay response');
    }
  } catch (e) {
    console.error('[App] Failed to load episode for manual stepping:', e);
    if (showAlert) {
      alert(`Failed to load episode for manual stepping: ${e.message}`);
    }
    throw e; // Re-throw so caller knows it failed
  }
}

async function stepForward() {
  if (transportBusy.value || situationDraft.value || situationBusy.value || isStepRunning.value) return;
  if (isLoading.value || isBallHolderUpdating.value || isPolicySwapping.value || isEvaluating.value || templateSandboxMode.value) return;
  if (!isManualStepping.value && !isReplaying.value && liveButtonsDisabled.value) return;
  stopSelfPlay();
  if (isReplaying.value) { cancelReplayAnimation(); isManualStepping.value = true; }
  if (isManualStepping.value && currentStepIndex.value < replayStates.value.length - 1) {
    applyReplayStateAtIndex(currentStepIndex.value + 1);
    return;
  }
  if (isManualStepping.value && !liveReplay.value) return;
  if (gameState.value?.done) return;
  transportBusy.value = true;
  const stepGameSession = gameSessionId;
  try {
    await waitForGameRequests();
    if (stepGameSession !== gameSessionId) return;
    isManualStepping.value = false;
    await handleActionsSubmitted({}, { fastMode: fastSelfPlayMode.value && !situationActive.value });
  } finally { transportBusy.value = false; }
}

async function stepBackward() {
  if (transportBusy.value || situationActive.value || situationBusy.value || isStepRunning.value) return;
  if (isLoading.value || isBallHolderUpdating.value || isPolicySwapping.value || isEvaluating.value || templateSandboxMode.value) return;
  transportBusy.value = true;
  const stepGameSession = gameSessionId;
  stopSelfPlay();
  if (isReplaying.value) { cancelReplayAnimation(); isManualStepping.value = true; }
  try {
    await waitForGameRequests();
    if (stepGameSession !== gameSessionId) return;
    if (!isManualStepping.value) await handleManualReplay(false, true);
    if (stepGameSession !== gameSessionId) return;
    if (currentStepIndex.value > 0) applyReplayStateAtIndex(currentStepIndex.value - 1);
  } catch (err) { error.value = err.message; }
  finally { transportBusy.value = false; }
}

async function togglePlayback() {
  if (transportBusy.value || situationDraft.value || situationBusy.value) return;
  if (isReplaying.value) { toggleReplayPause(); return; }
  if (isSelfPlaying.value || selfPlayStarting.value) { stopSelfPlay(); return; }
  if (isManualStepping.value) {
    if (currentStepIndex.value < replayStates.value.length - 1 || !liveReplay.value || gameState.value?.done) {
      const nextIndex = currentStepIndex.value < replayStates.value.length - 1 ? currentStepIndex.value + 1 : 0;
      await animateReplayStates(replayStates.value, nextIndex, liveReplay.value);
      return;
    }
    // Only the recorded live edge may resume simulation. Earlier frames replay
    // their saved outcomes unless explicitly opened as a Situation branch.
    isManualStepping.value = false;
    handleSelfPlayButton(true);
    return;
  }
  handleSelfPlayButton();
}

function rewindReplay() {
  if (situationDraft.value || situationBusy.value) return;
  if (replayStates.value.length === 0) return;
  if (isReplaying.value) {
    cancelReplayAnimation();
  }
  isManualStepping.value = true;
  applyReplayStateAtIndex(0);
}

function toggleReplayPause() {
  if (!isReplaying.value) return;
  isReplayPaused.value = !isReplayPaused.value;
}

async function handleLoadLeagueRosters(payload) {
  await restartCurrentGame(() => loadLeagueRosters(payload), initialSetup.value);
}

async function handlePlayAgain() {
  if (situationBusy.value) return;
  if (situationDraft.value) {
    // Drain read-only inference before replacing the live runtime/session.
    await handleSituation('cancel');
    if (situationDraft.value) return;
  }
  if (gameState.value?.league_rosters?.player_roster_id) {
    const roster = gameState.value.league_rosters;
    await handleLoadLeagueRosters({
      run_id: gameState.value.run_id,
      policy_name: gameState.value.unified_policy_name,
      league_sha256: roster.sha256,
      player_roster_id: roster.player_roster_id,
      opponent_roster_id: roster.opponent_roster_id,
    });
    return;
  }
  const startTemplateOptions = situationActive.value ? null : getRandomStartTemplateOptionsFromControls();
  const currentMultiPossessionLimit = Number(gameState.value?.multi_possession_limit);
  const canRestartCurrentMultiPossessionGame = (
    gameState.value?.enable_multi_possession
    && initialSetup.value
    && initialSetup.value.mode !== 'template_sandbox'
    && Number.isFinite(currentMultiPossessionLimit)
    && currentMultiPossessionLimit >= 1
  );

  // Multi-possession games already have the selected policies and a possibly
  // prepared Fast Mode JIT kernel in memory. Reset that runtime rather than
  // calling init_game, which would construct a fresh runtime and warm again.
  if (canRestartCurrentMultiPossessionGame) {
    await handleMultiPossessionLimitRequested(currentMultiPossessionLimit, { forceRestart: true });
    return;
  }

  stopSelfPlay();
  cancelReplayAnimation();
  gameState.value = null;
  gameHistory.value = [];
  policyProbs.value = null;
  shotAccumulator.value = {};
  reboundAccumulator.value = {};
  positioningAccumulator.value = {};
  selectedReboundShotKey.value = '';
  selectedReboundShotKeys.value = [];
  assistLinksByPair.value = {};
  assistLinksByType.value = emptyAssistLinkTypeMap();
  passLinksByPair.value = {};
  completedPassLinksByPair.value = {};
  potentialAssistLinksByPair.value = {};
  potentialAssistLinksByType.value = emptyAssistLinkTypeMap();
  sankeyFlowMode.value = 'assisted';
  sankeyShotType.value = 'all';
  clearReboundPreview();
  placementPassPreview.value = {};
  evalConfig.value = defaultEvalConfig();
  activePlayerId.value = null;
  currentSelections.value = null;
  userSelections.value = {};
  isSelfPlaying.value = false;
  controlsKey.value += 1;
  // Reset manual stepping state
  isManualStepping.value = false;
  replayStates.value = [];
  resetGifFrameRange(0);
  currentStepIndex.value = 0;
  isReplayPaused.value = false;
  isEvaluating.value = false;
  evalVisualizationTeam.value = 'player';
  shotChartTarget.value = 'team';
  perPlayerEvalStats.value = {};
  perIntentEvalStats.value = {};
  evalNumEpisodes.value = 100;
  if (initialSetup.value) {
    if (initialSetup.value.mode === 'template_sandbox') {
      await handleTemplateSandboxStarted(initialSetup.value);
    } else {
      await handleGameStarted(initialSetup.value);
      if (startTemplateOptions) {
        try {
          await applyStartTemplateOptionsToCurrentState(startTemplateOptions);
        } catch (err) {
          console.error('[App] Failed to apply random start template after New Game:', err);
          alert(`Failed to apply random start template: ${err.message}`);
        }
      }
    }
  }
}

async function handleMultiPossessionLimitRequested(requested, { forceRestart = false } = {}) {
  if (!gameState.value?.enable_multi_possession || !initialSetup.value) return;
  const request = requested && typeof requested === 'object'
    ? requested
    : { multiPossessionLimit: requested };
  const limit = request.multiPossessionLimit ?? request.limit;
  const parsed = Math.trunc(Number(limit));
  if (!Number.isFinite(parsed) || parsed < 1) return;
  const restartMode = String(
    request.madeBasketRestartMode
      ?? gameState.value.made_basket_restart_mode
      ?? 'baseline_inbound',
  );
  const checkDeadline = Math.trunc(Number(
    request.checkDeadlineSteps
      ?? gameState.value.check_deadline_steps
      ?? 5,
  ));
  if (!Number.isFinite(checkDeadline) || checkDeadline < 1) return;
  const checkSetup = Math.trunc(Number(
    request.checkSetupSteps
      ?? gameState.value.check_setup_steps
      ?? 0,
  ));
  if (!Number.isFinite(checkSetup) || checkSetup < 0) return;
  if (
    !forceRestart
    && parsed === Number(gameState.value.multi_possession_limit)
    && restartMode === String(gameState.value.made_basket_restart_mode ?? 'baseline_inbound')
    && checkDeadline === Number(gameState.value.check_deadline_steps ?? 5)
    && checkSetup === Number(gameState.value.check_setup_steps ?? 0)
  ) return;

  // This is an episode-length setting, not a policy or court change. Restart
  // the current game in-place so a prepared Fast Mode JIT kernel stays warm.
  const nextSetup = {
    ...initialSetup.value,
    multiPossessionLimit: parsed,
    madeBasketRestartMode: restartMode,
    checkDeadlineSteps: checkDeadline,
    checkSetupSteps: checkSetup,
  };
  await restartCurrentGame(
    () => setMultiPossessionLimit(parsed, restartMode, checkDeadline, checkSetup),
    nextSetup,
  );
}

async function restartCurrentGame(makeRequest, nextSetup) {
  const sessionId = ++gameSessionId;
  stopSelfPlay();
  cancelReplayAnimation();
  isLoading.value = true;
  error.value = null;
  policyProbs.value = null;
  lastMctsResults.value = null;
  currentSelections.value = null;
  userSelections.value = {};
  activePlayerId.value = null;
  moveHistory.value = [];
  clearEvaluationArtifacts();
  playbookAnalysis.value = null;
  selectedPlaybookIntent.value = null;
  gameHistory.value = [];
  replayStates.value = [];
  resetGifFrameRange(0);
  currentStepIndex.value = 0;
  canReplay.value = false;
  isManualStepping.value = false;
  clearReboundPreview();
  try {
    const response = await makeRequest();
    if (sessionId !== gameSessionId) return;
    if (response.status !== 'success' || !response.state) {
      throw new Error(response.message || 'Failed to start a new game.');
    }
    gameState.value = response.state;
    gameHistory.value = [cloneState(response.state)];
    initialSetup.value = nextSetup;
    controlsKey.value += 1;
    applyFastKernelStatus(response.fast_kernel);
    refreshPolicyOptions(response.state.run_id);
  } catch (err) {
    if (sessionId !== gameSessionId) return;
    error.value = err.message;
    console.error('[App] Failed to restart game:', err);
  } finally {
    if (sessionId === gameSessionId) isLoading.value = false;
  }
}

function clearEvaluationArtifacts() {
  shotAccumulator.value = {};
  reboundAccumulator.value = {};
  positioningAccumulator.value = {};
  selectedReboundShotKey.value = '';
  selectedReboundShotKeys.value = [];
  assistLinksByPair.value = {};
  assistLinksByType.value = emptyAssistLinkTypeMap();
  passLinksByPair.value = {};
  completedPassLinksByPair.value = {};
  potentialAssistLinksByPair.value = {};
  potentialAssistLinksByType.value = emptyAssistLinkTypeMap();
  evalVisualizationTeam.value = 'player';
  shotChartTarget.value = 'team';
  perPlayerEvalStats.value = {};
  perIntentEvalStats.value = {};
  evalProgress.value = {
    running: false,
    completed: 0,
    total: 0,
    fraction: 0,
    status: 'idle',
    error: null,
  };
}

function handleStatsReset() {
  clearEvaluationArtifacts();
}

function stopEvaluationProgressPolling() {
  if (evalProgressPollHandle !== null) {
    clearInterval(evalProgressPollHandle);
    evalProgressPollHandle = null;
  }
}

async function refreshEvaluationProgress() {
  try {
    const payload = await getEvaluationProgress();
    evalProgress.value = {
      running: Boolean(payload?.running),
      completed: Number(payload?.completed || 0),
      total: Number(payload?.total || 0),
      fraction: Number(payload?.fraction || 0),
      status: String(payload?.status || 'idle'),
      error: payload?.error || null,
    };
  } catch (_) {
    // Ignore transient failures while the main evaluation request is in flight.
  }
}

function startEvaluationProgressPolling(expectedTotal) {
  stopEvaluationProgressPolling();
  evalProgress.value = {
    running: true,
    completed: 0,
    total: Number(expectedTotal || 0),
    fraction: 0,
    status: 'running',
    error: null,
  };
  evalProgressPollHandle = window.setInterval(() => {
    refreshEvaluationProgress();
  }, 1000);
  window.setTimeout(() => {
    refreshEvaluationProgress();
  }, 250);
}

// --- Global keyboard shortcuts ---
function onKeydown(e) {
  if (e.key === 'Shift' && sourceHeatmapNeedsSelection.value) isReboundMultiSelecting.value = true;
  const tag = (e.target?.tagName || '').toLowerCase();
  if (tag === 'input' || tag === 'textarea') return; // avoid typing conflicts
  const key = e.key?.toLowerCase();
  // Numeric keys: select player by exact ID if present on current team; otherwise by team index
  if (/^[0-9]$/.test(key)) {
    if (gameState.value) {
      const idx = Number(key);
      const allIds = [...(gameState.value.offense_ids || []), ...(gameState.value.defense_ids || [])];
      // Prefer exact player ID match on ANY team (useful when IDs are 2,3,...)
      if (allIds.includes(idx)) {
        activePlayerId.value = idx;
        return;
      }
    }
  }
  if (key === 'n') {
    // New Game
    handlePlayAgain();
  } else if (key === 'p') {
    void togglePlayback();
  } else if (key === 's') {
    // Save Episode
    if (gameState.value?.done) handleSaveEpisode();
  } else if (key === 'y') {
    // Replay
    if (gameState.value?.done && canReplay.value) handleReplay();
  } else if (key === 'r') {
    // Reset Stats
    try { controlsRef.value?.resetStats?.(); } catch (_) {}
  } else if (key === 'c') {
    // Copy stats as Markdown
    try { controlsRef.value?.copyStatsMarkdown?.(); } catch (_) {}
  } else if (key === 't') {
    // Submit Turn
    if (isStepRunning.value || isBallHolderUpdating.value) return;
    try { controlsRef.value?.submitActions?.(); } catch (_) {}
  } else if (key === 'arrowright') {
    void stepForward();
  } else if (key === 'arrowleft') {
    void stepBackward();
  } else if (key === 'x') {
    // Reset Positions
    try { handleResetPositions(); } catch (_) {}
  }
}

function onKeyup(e) {
  if (e.key === 'Shift') isReboundMultiSelecting.value = false;
}

onMounted(() => {
  // Clear persisted stats once per app load
  try { resetStatsStorage(); } catch (_) {}
  if (musicAudioRef.value) musicAudioRef.value.volume = musicVolume.value;
  window.addEventListener('keydown', onKeydown);
  window.addEventListener('keyup', onKeyup);
});
onBeforeUnmount(() => {
  situationPreviewDisposed = true;
  clearTimeout(situationPreviewTimer);
  clearTimeout(attentionTimer);
  attentionRequestVersion++;
  stopSelfPlay();
  stopFastSelfPlayStatusPolling();
  stopEvaluationProgressPolling();
  musicAudioRef.value?.pause();
  window.removeEventListener('keydown', onKeydown);
  window.removeEventListener('keyup', onKeyup);
});
</script>

<template>
  <main>
    <audio
      ref="musicAudioRef"
      src="/roundball-rock-playback.wav"
      loop
      preload="auto"
      aria-hidden="true"
    ></audio>
    <div v-if="!gameState" class="header-container">
      <img src="@/assets/basketworld-logo.jpg" alt="BasketWorld Logo" class="logo" />

      <div class="header-content">
        <!-- Only render setup when no initialSetup has been chosen -->
        <GameSetup
          v-if="!initialSetup"
          @game-started="handleGameStarted"
          @template-sandbox-started="handleTemplateSandboxStarted"
        />
      </div>
    </div>

    <div v-if="isLoading" class="loading">Loading Game...</div>
    <div v-if="error" class="error-message">{{ error }}</div>

    <div v-if="gameState" class="game-container">
      <div
        id="dev-bottom-tabs"
        ref="tabsMountEl"
        class="bottom-tabs-panel"
        :class="{ 'skill-ratings-panel': activeControlsTab === 'skill_ratings' }"
      ></div>
      <div class="top-row">
      <div class="board-area">
        <div v-if="(activeControlsTab !== 'playbook' && (showShotChartSelector || showSankeySelector || showReboundHeatmapSelector || showPositioningHeatmapSelector)) || (activeControlsTab === 'playbook' && playbookIntentOptions.length > 0)" class="shot-chart-selector">
          <template v-if="activeControlsTab !== 'playbook' && (showShotChartSelector || showSankeySelector)">
            <label>Side:</label>
            <select v-model="evalVisualizationTeam">
              <option value="player">{{ teamNames.player }}</option>
              <option value="ai">{{ teamNames.ai }}</option>
            </select>
          </template>
          <template v-if="activeControlsTab !== 'playbook' && showShotChartSelector">
            <label>Shot chart:</label>
            <select v-model="shotChartTarget" :disabled="sourceHeatmapEnabled">
              <option v-for="opt in shotChartOptions" :key="opt.value" :value="opt.value">
                {{ opt.label }}
              </option>
            </select>
          </template>
          <template v-if="activeControlsTab !== 'playbook' && showReboundHeatmapSelector">
            <label class="inline-check">
              <input type="checkbox" v-model="reboundHeatmapEnabled" />
              <span>Rebound mode</span>
            </label>
            <select v-model="reboundHeatmapKind" :disabled="!reboundHeatmapEnabled">
              <option value="targets">Catch target</option>
              <option value="rebounders">Rebounder location</option>
            </select>
            <select v-model="reboundHeatmapPlayer" :disabled="!reboundHeatmapEnabled">
              <option v-for="opt in reboundHeatmapPlayerOptions" :key="`rebound-player-${opt.value}`" :value="opt.value">
                {{ opt.label }}
              </option>
            </select>
            <button
              v-if="reboundHeatmapEnabled && selectedReboundShotKeysDisplay.length > 0"
              class="small-action-button"
              type="button"
              @click="clearSelectedReboundShot"
            >
              Change source ({{ selectedReboundShotLabel }})
            </button>
            <span v-else-if="reboundHeatmapEnabled" class="status-note">Click a shot hex, or hold Shift and click multiple</span>
          </template>
          <template v-if="activeControlsTab !== 'playbook' && showPositioningHeatmapSelector">
            <label class="inline-check">
              <input type="checkbox" v-model="positioningHeatmapEnabled" />
              <span>Positioning mode</span>
            </label>
            <select v-model="positioningHeatmapKind" :disabled="!positioningHeatmapEnabled">
              <option value="offense_non_shooter">Offense non-shooters</option>
              <option value="defense">Defense</option>
              <option value="offense_minus_defense">Offense - defense</option>
              <option value="source_advantage">Shot-source advantage</option>
            </select>
            <button
              v-if="positioningHeatmapEnabled && !positioningAdvantageMode && selectedReboundShotKeysDisplay.length > 0"
              class="small-action-button"
              type="button"
              @click="clearSelectedReboundShot"
            >
              Change source ({{ selectedReboundShotLabel }})
            </button>
            <span v-else-if="positioningHeatmapEnabled && !positioningAdvantageMode" class="status-note">Click a shot hex, or hold Shift and click multiple</span>
          </template>
          <template v-if="activeControlsTab !== 'playbook' && showSankeySelector">
            <label>Sankey:</label>
            <select v-model="sankeyFlowMode">
              <option value="assisted">Assisted makes</option>
              <option value="potential">Potential assists (missed)</option>
              <option value="pass_attempts">Pass attempts</option>
              <option value="completed_passes">Completed passes</option>
            </select>
            <label>Type:</label>
            <select v-model="sankeyShotType">
              <option value="all">All</option>
              <option value="dunk">Dunk</option>
              <option value="two">2PT</option>
              <option value="three">3PT</option>
            </select>
          </template>
          <template v-if="activeControlsTab === 'playbook' && playbookIntentOptions.length > 0">
            <label>Playbook:</label>
            <select v-model.number="selectedPlaybookIntent">
              <option v-for="opt in playbookIntentOptions" :key="opt.value" :value="opt.value">
                {{ opt.label }}
              </option>
            </select>
            <label>Player:</label>
            <select v-model="playbookPlayerFilter">
              <option v-for="opt in playbookPlayerOptions" :key="opt.value" :value="opt.value">
                {{ opt.label }}
              </option>
            </select>
            <label class="inline-check">
              <input type="checkbox" v-model="playbookShowPlayerPaths" />
              <span>Players</span>
            </label>
            <label class="inline-check">
              <input type="checkbox" v-model="playbookShowBallPaths" />
              <span>Ball</span>
            </label>
            <label class="inline-check">
              <input type="checkbox" v-model="playbookShowPassPaths" />
              <span>Passes</span>
            </label>
            <label class="inline-check">
              <input type="checkbox" v-model="playbookShowShotHeatmap" />
              <span>Shots</span>
            </label>
            <span class="status-note">{{ playbookSummaryLabel }}</span>
          </template>
        </div>
        <GameBoard 
          :key="boardRenderKey"
          ref="gameBoardRef"
          :allow3d="true"
          :animation-paused="isReplayPaused || !!situationDraft || situationBusy"
          :playback-running="transportPlaying || isStepRunning"
          :animation-duration="isSelfPlaying ? Math.max(120, Number(selfPlayStepIntervalMs) || 0) : moveTransitionMs"
          :capture-progress="threeProgressForCapture"
          :capture-time-ms="threeTimeForCapture"
          :game-history="boardGameHistory"
          :situation-editing="!!situationDraft" :situation-selected="situationSelected"
          @situation-select="situationSelected = $event; if (!situationDiagnostics) scheduleSituationPreview()" @situation-place="placeSituationPlayer"
          :show-ghost-trails="showGhostTrails"
          :player-ai="aiMode"
          :player-deterministic="playerDeterministic"
          :opponent-deterministic="opponentDeterministic"
          :fast-self-play-mode="fastSelfPlayMode"
          :fast-self-play-warming="fastSelfPlayWarming"
          :fast-mode-locked="isSelfPlaying || selfPlayStarting"
          :show-opponent-actions="showOpponentActions"
          :show-ghost-trails-control="showGhostTrails"
          :music-enabled="musicEnabled"
          :music-volume="musicVolume"
          :show-episode-outcome="activeControlsTab !== 'stats'"
          :playbook-overlay="boardPlaybookOverlay"
          v-model:activePlayerId="activePlayerId"
          :policy-probabilities="boardPolicyProbabilities"
          :is-manual-stepping="isManualStepping"
          :selected-actions="boardSelectedActionsDisplay"
          :shot-accumulator="boardShotAccumulatorDisplay"
          :shot-chart-label="boardShotChartLabelDisplay"
          :shot-cells-clickable="sourceHeatmapNeedsSelection && (selectedReboundShotKeysDisplay.length === 0 || isReboundMultiSelecting)"
          :shot-chart-count-only="sourceHeatmapNeedsSelection && (selectedReboundShotKeysDisplay.length === 0 || isReboundMultiSelecting)"
          :selected-shot-cells="sourceHeatmapNeedsSelection ? selectedReboundShotKeysDisplay : []"
          :hide-players="sourceHeatmapEnabled"
          :hide-clock-overlays="sourceHeatmapEnabled"
          :show-rebound-skills="!situationActive && evalConfig.showReboundSkillsOnBoard"
          :rebound-skill-overrides="boardReboundSkillOverrides"
          :rebound-target-overlay="boardReboundTargetOverlay"
          :show-rebound-distribution="showLastReboundDistribution"
          :hide-pass-rays="!situationActive && reboundPreviewEnabled"
          :show-rebound-preview-shot-trajectory="!situationActive && reboundPreviewEnabled"
          :placement-mode="isBoardEditingMode"
          :placement-editable="boardPlacementEditable"
          :placement-positions="boardPlacementPositions"
          :placement-ball-holder="boardPlacementBallHolder"
          :placement-pass-probs="boardPlacementPassProbs"
          :show-coordinates="boardShowCoordinates"
          :player-display-names="playerDisplayNames"
          :player-jersey-numbers="playerJerseyNumbers"
          @update-player-position="handlePlayerPositionUpdate"
          @update-placement="handleBoardPlacementUpdate"
          @select-shot-cell="handleReboundShotSelected"
          @adjust-shot-clock="handleShotClockAdjustment"
          @toggle-player-ai="aiMode = !aiMode"
          @toggle-player-deterministic="playerDeterministic = !playerDeterministic"
          @toggle-opponent-deterministic="opponentDeterministic = !opponentDeterministic"
          @toggle-fast-self-play="toggleFastSelfPlayMode"
          @toggle-show-opponent-actions="showOpponentActions = !showOpponentActions"
          @toggle-show-ghost-trails="showGhostTrails = !showGhostTrails"
          @toggle-music="toggleBackgroundMusic"
          @update-music-volume="updateBackgroundMusicVolume"
          :is-shot-clock-updating="isShotClockUpdating"
          :disable-transitions="disableTransitionsForCapture"
          :move-progress="moveProgressForCapture"
          :rebound-progress="reboundProgressForCapture"
          :show-end-game-outcome="showEndGameOutcomeForCapture"
          :disable-backend-value-fetches="boardDisableBackendValueFetches"
          :allow-position-drag="!isPlaybookBoardPreviewActive && !situationActive && !situationBusy"
          :allow-shot-clock-adjustment="!isPlaybookBoardPreviewActive && !situationDraft && !situationBusy"
        >
          <template #situation>
            <SituationPanel :state="situationPanelState" v-model:draft="situationDraft" :busy="situationBusy" :error="situationError || situationPreviewError" :updating="situationUpdating"
              :selected="situationSelected" :names="playerDisplayNames" :numbers="playerJerseyNumbers"
              :playing="isSelfPlaying || selfPlayStarting"
              :can-play="aiMode"
              :disabled="isLoading || isStepRunning || isBallHolderUpdating || (isReplaying && !isReplayPaused) || ((isManualStepping || isReplaying) && !gameState.situation_frame_id) || transportBusy || isEvaluating || isPolicySwapping || templateSandboxMode || disableTransitionsForCapture"
              @select="situationSelected = $event; if (!situationDiagnostics) scheduleSituationPreview()" @command="handleSituation"
              @step="handleActionsSubmitted({})" @play="handleSelfPlayButton" @pause="stopSelfPlay" />
          </template>
        </GameBoard>
        <KeyboardLegend />
        <SituationAnalysis :state="gameState" :draft="situationDraft" :selected="situationSelected"
          :token="situationSession.token" :active="situationActive"
          :names="playerDisplayNames" :numbers="playerJerseyNumbers"
          :player-deterministic="playerDeterministic" :opponent-deterministic="opponentDeterministic"
          :disabled="situationBusy || situationUpdating || isStepRunning || isSelfPlaying || selfPlayStarting || isLoading || isPolicySwapping" />
        <div class="game-details-row">
          <LiveBoxScore
            v-if="gameState?.enable_multi_possession && gameState?.box_score"
            :box-score="gameState.box_score"
            :player-display-names="playerDisplayNames"
            :player-jersey-numbers="playerJerseyNumbers"
          />
          <div id="dev-attention-panel" ref="attentionMountEl" class="attention-panel"></div>
        </div>
        <AssistSankey
          v-if="!isBoardEditingMode && hasAssistSankeyData && !isPlaybookBoardPreviewActive"
          :links="assistSankeyLinks"
          :player-ids="assistSankeyPlayerIds"
          :title="assistSankeyTitle"
          :total-label="assistSankeyTotalLabel"
        />
      </div>
      <div class="controls-area">
        <PlayerControls 
            :key="controlsKey"
            :game-state="controlsGameState"
            v-model:activePlayerId="activePlayerId"
            :disabled="situationBusy || !!situationDraft"
            :is-replaying="isReplaying"
            :is-manual-stepping="isManualStepping"
            :is-evaluating="isEvaluating"
            :is-policy-swapping="isPolicySwapping"
            :multi-possession-restarting="isLoading"
            :policy-options="policyOptions"
            :policies-loading="policiesLoading"
            :policy-load-error="policyLoadError"
            :mcts-results="lastMctsResults"
            :initial-use-mcts="persistUseMcts"
          :mcts-step-running="isMctsStepRunning"
          :ai-mode="aiMode"
          :fast-self-play="fastSelfPlayActive"
          :deterministic="playerDeterministic"
          :opponent-deterministic="opponentDeterministic"
          :show-opponent-actions="showOpponentActions"
          :move-history="moveHistory"
          :current-shot-clock="currentShotClock"
          :pressure-exposure="pressureExposure"
          :external-selections="isSelfPlaying ? currentSelections : null"
          :initial-active-tab="initialControlsTab"
          :eval-config="evalConfig"
          :template-config="templateConfig"
          :eval-num-episodes="evalNumEpisodes"
          :eval-progress="evalProgress"
          :per-player-eval-stats="perPlayerEvalStats"
          :per-intent-eval-stats="perIntentEvalStats"
          :player-display-names="playerDisplayNames"
          :player-jersey-numbers="playerJerseyNumbers"
          :tabs-mount-el="tabsMountEl"
          :tabs-mount-selector="'#dev-bottom-tabs'"
          :attention-mount-el="attentionMountEl"
          @actions-submitted="handleActionsSubmitted" 
          @move-recorded="handleMoveRecorded"
          @ball-holder-updating="isBallHolderUpdating = $event"
          @ball-holder-changed="handleBallHolderChanged"
          @policy-swap-requested="handlePolicySwap"
          @swap-teams-requested="handleSwapTeams"
          @selections-changed="handleSelectionsChanged"
          @refresh-policies="handleRefreshPolicies"
          @mcts-options-changed="handleMctsOptionsChanged"
          @mcts-toggle-changed="handleMctsToggleChanged"
          @state-updated="handlePatchedGameState"
          @counterfactual-replay-loaded="handleCounterfactualReplayLoaded"
          @playbook-analysis-loaded="handlePlaybookAnalysisLoaded"
          @eval-config-changed="handleEvalConfigChanged"
          @template-config-changed="handleTemplateConfigChanged"
          @eval-run="handleEvalRunRequested"
          @template-self-play="handleTemplateSelfPlay"
          @active-tab-changed="handleActiveTabChanged"
          @pass-lab-config-changed="handlePassLabConfigChanged"
          @multi-possession-limit-requested="handleMultiPossessionLimitRequested"
          @stats-reset="handleStatsReset"
          ref="controlsRef"
        />

        <TrainingLeagueRosters
          v-if="gameState && !isBoardEditingMode"
          :game-state="gameState"
          :disabled="isLoading || isStepRunning || isBallHolderUpdating || isSelfPlaying || selfPlayStarting || isReplaying || isEvaluating || isPolicySwapping || liveButtonsDisabled"
          @load="handleLoadLeagueRosters"
        />
        <div class="action-buttons">
          <button 
            @click="controlsRef?.submitActions?.()" 
            class="action-button submit-button" 
            :disabled="gameState.done || liveButtonsDisabled || isStepRunning || isBallHolderUpdating"
          >
            {{ gameState.done ? 'Game Over' : 'Submit Turn' }}
          </button>
          
          <button class="action-button transport-step" @click="stepBackward"
            :disabled="transportBusy || situationActive || situationBusy || isStepRunning || !canTransportBack"
            title="Step backward to the start of the previous recorded step (←)" aria-label="Step backward">
            <font-awesome-icon :icon="['fas', 'backward-step']" aria-hidden="true" />
          </button>
          <button
            @click="togglePlayback"
            class="action-button self-play-button"
            :disabled="transportBusy || !!situationDraft || situationBusy || (!transportPlaying && !isManualStepping && !isReplaying && (!aiMode || gameState.done || liveButtonsDisabled || (fastSelfPlayMode && fastSelfPlayWarming)))"
            :title="transportPlaying ? 'Pause playback (P)' : (isManualStepping || isReplaying) ? 'Play recorded outcomes; at the live edge, continue self-play (P)' : 'Play the current game with policy actions (P)'"
            :aria-label="transportPlaying ? 'Pause playback' : 'Play playback'"
          >
            <font-awesome-icon :icon="['fas', transportPlaying ? 'pause' : 'play']" aria-hidden="true" class="self-play-icon" />
            {{ transportPlaying
              ? 'Pause'
              : (transportBusy && isStepRunning ? 'Stepping…' : ((!isManualStepping && !isReplaying && fastSelfPlayMode && fastSelfPlayWarming) ? 'Warming…' : 'Play')) }}
          </button>
          <button class="action-button transport-step" @click="stepForward"
            :disabled="transportBusy || !!situationDraft || situationBusy || isStepRunning || transportPlaying || !canTransportForward"
            title="Step forward through the recording, or run one policy step at the live edge (→)" aria-label="Step forward">
            <font-awesome-icon :icon="['fas', 'forward-step']" aria-hidden="true" />
          </button>
          
          <button 
            v-if="gameState && !gameState.done"
            @click="handleResetPositions" 
            class="action-button reset-button" 
            title="Reset player positions to start of turn"
            :disabled="liveButtonsDisabled"
          >
            Reset Pos
          </button>

          <button 
            @click="handlePlayAgain" 
            class="action-button new-game-button"
            :disabled="situationBusy"
          >
            New Game
          </button>
        </div>
        <div v-if="timelineStates.length" class="playback-timeline">
          <div class="timeline-caption">
            <span>Step {{ timelineIndex }} / {{ timelineStates.length - 1 }} · Game {{ timelineClock(gameState.game_clock_remaining) }} · Shot {{ gameState.shot_clock ?? '—' }}s</span>
            <button type="button" @click="scrubTimeline(timelineStates.length - 1)" :disabled="situationActive || situationBusy || isStepRunning || transportBusy || timelineIndex === timelineStates.length - 1">Jump to live</button>
          </div>
          <div class="timeline-track">
            <div class="timeline-markers">
              <button v-for="event in timelineEvents" :key="event.index" type="button" class="timeline-marker" :class="event.kind" :style="{ left: `${100 * event.index / Math.max(1, timelineStates.length - 1)}%` }" :title="event.title" :aria-label="`Go to step ${event.index}: ${event.title}`" :disabled="transportPlaying || transportBusy || situationActive || situationBusy || isStepRunning" @click="jumpToTimelineEvent(event.index)"></button>
            </div>
            <input type="range" min="0" :max="Math.max(0, timelineStates.length - 1)" step="1" :value="timelineIndex" :disabled="situationActive || situationBusy || isStepRunning || timelineStates.length < 2" @input="scrubTimeline($event.target.value)" aria-label="Recorded game timeline" />
          </div>
          <small>{{ liveReplay || (!isManualStepping && !isReplaying) ? 'LIVE' : 'Recording end' }} · Markers: shot attempts, turnovers and violations</small>
        </div>
        <div class="self-play-speed-row">
          <label
            class="turn-self-play-speed-control"
            title="Target wall-clock interval between visible self-play steps"
          >
            <span class="turn-self-play-speed-label">Self-Play Speed</span>
            <input
              v-model.number="selfPlayStepIntervalMs"
              type="range"
              min="0"
              max="2400"
              step="50"
              aria-label="Self-play speed"
            >
            <span class="turn-self-play-speed-value">{{ Math.round(selfPlayStepIntervalMs) }} ms per step</span>
          </label>
        </div>
        <div
          v-if="selfPlayStarting"
          class="self-play-loading"
          role="status"
          aria-live="polite"
        >
          <span class="self-play-spinner" aria-hidden="true"></span>
          <span>{{ selfPlayLoadingMessage }}</span>
        </div>



        <div v-if="gameState && !isBoardEditingMode && !isPlaybookBoardPreviewActive" class="rebound-preview-panel">
          <div class="rebound-preview-header">
            <div class="rebound-preview-toggles">
              <label class="inline-check rebound-preview-toggle">
                <input type="checkbox" v-model="reboundPreviewEnabled" />
                <span>Rebound preview for current ball holder</span>
              </label>
              <label class="inline-check rebound-preview-toggle">
                <input type="checkbox" v-model="showLastReboundDistribution" />
                <span>Show last rebound distribution</span>
              </label>
            </div>
            <button
              v-if="reboundPreviewEnabled"
              class="rebound-preview-refresh"
              @click="refreshReboundPreview"
              :disabled="reboundPreviewLoading"
            >
              Refresh
            </button>
          </div>
          <div v-if="reboundPreviewEnabled" class="rebound-preview-controls">
            <label>
              Target temp
              <input type="number" min="0.1" max="5" step="0.05" v-model.number="reboundPreviewParams.targetTemperature" />
            </label>
            <label>
              Uniform mix
              <input type="number" min="0" max="1" step="0.05" v-model.number="reboundPreviewParams.targetUniformMix" />
            </label>
            <label>
              Distance wt
              <input type="number" min="0" max="5" step="0.05" v-model.number="reboundPreviewParams.targetDistanceWeight" />
            </label>
            <label>
              Winner temp
              <input type="number" min="0.1" max="5" step="0.05" v-model.number="reboundPreviewParams.winnerTemperature" />
            </label>
          </div>
          <div v-if="reboundPreviewEnabled && reboundPreviewStatusText" class="rebound-preview-status">
            {{ reboundPreviewStatusText }}
          </div>
          <div v-if="reboundPreviewEnabled && reboundPreview?.available" class="rebound-preview-summary">
            <div class="rebound-preview-meta">
              <span>{{ reboundPreview.shot?.source === 'terminal_missed_shot' ? 'Missed shot' : 'Preview shot' }}: {{ reboundPlayerLabel(reboundPreview.shot) }} {{ reboundPreview.shot?.shot_type }}</span>
              <span>Target: {{ reboundPreview.sampled_target?.q }},{{ reboundPreview.sampled_target?.r }} ({{ reboundPct(reboundPreview.sampled_target?.prob) }})</span>
              <span>Winner: {{ reboundPlayerLabel(reboundPreview.sampled_winner) }} {{ reboundPct(reboundPreview.sampled_winner?.conditional_prob) }}</span>
            </div>
            <div class="rebound-winner-list">
              <div class="rebound-winner-list-title">Win probability given sampled target</div>
              <div v-for="row in reboundPreviewWinnerRows" :key="`rebound-winner-${row.player_id}`" class="rebound-winner-row">
                <span class="rebound-winner-player">{{ reboundPlayerLabel(row) }}</span>
                <span class="rebound-winner-bar"><span :style="{ width: reboundPct(row.conditional_prob) }"></span></span>
                <span class="rebound-winner-prob">{{ reboundPct(row.conditional_prob) }}</span>
              </div>
            </div>
          </div>
        </div>
        <div v-if="gameState.done || isManualStepping" class="save-episode-panel">
          <div class="save-episode-row">
            <label class="gif-detail-control" for="episode-export-format">
              Format
              <select id="episode-export-format" :disabled="isSavingEpisode" v-model="episodeExportFormat">
                <option value="mp4">MP4 video</option>
                <option value="gif">GIF animation</option>
              </select>
            </label>
            <label
              v-if="episodeExportFormat === 'mp4'"
              class="gif-detail-control episode-music-control"
            >
              <input type="checkbox" v-model="episodeIncludeMusic" />
              Include music ({{ Math.round(musicVolume * 100) }}%)
            </label>
            <div class="gif-speed-control">
              <label for="gif-speed-slider">Playback speed</label>
              <input
                id="gif-speed-slider"
                type="range"
                min="300"
                max="2400"
                step="100"
                v-model.number="gifStepDurationMs"
              />
              <span class="gif-speed-label">{{ (gifStepDurationMs / 1000).toFixed(2) }}s / step</span>
            </div>
            <label class="gif-width-control" for="gif-width-input">
              Output width
              <input
                id="gif-width-input"
                type="number"
                min="240"
                max="3840"
                step="10"
                v-model.number="gifWidthPx"
                :disabled="isSavingEpisode"
              />
              <span>px</span>
            </label>
            <label class="gif-detail-control" for="gif-detail-select">
              Animation detail
              <select id="gif-detail-select" :disabled="isSavingEpisode" v-model="gifAnimationDetail">
                <option value="fast">Fast</option>
                <option value="standard">Standard</option>
                <option value="smooth">Smooth</option>
              </select>
            </label>
            <button v-if="isSavingEpisode" type="button" @click="cancelEpisodeExport = true" :disabled="cancelEpisodeExport || episodeEncoding" :title="episodeEncoding ? 'Encoding is finishing' : 'Cancel frame capture and upload'">Cancel export</button>
            <button @click="handleSaveEpisode" class="save-episode-button" :disabled="isSavingEpisode || isSelfPlaying || selfPlayStarting || isStepRunning || !!situationDraft || situationBusy" :title="isSelfPlaying ? 'Pause self-play before exporting' : 'Export the selected recorded frames'">
              {{ isSavingEpisode ? episodeSaveProgress : `Save ${episodeExportFormat.toUpperCase()}` }}
            </button>
          </div>
          <div
            v-if="episodeFrameCount > 0"
            class="gif-frame-range-control"
            role="group"
            aria-label="Episode export frame range"
          >
            <div class="gif-frame-range-header">
              <span>Episode trim</span>
              <strong>
                Frames {{ gifRangeStartFrame }}–{{ gifRangeEndFrame }} of {{ episodeFrameCount }}
                <small>({{ gifSelectedFrameCount }} selected)</small>
              </strong>
            </div>
            <div class="gif-dual-range" :style="gifRangeTrackStyle">
              <div class="gif-dual-range-track"></div>
              <input
                id="gif-range-start"
                class="gif-range-input gif-range-start"
                type="range"
                min="1"
                :max="episodeFrameCount"
                step="1"
                :value="gifRangeStartFrame"
                :disabled="isSavingEpisode || episodeFrameCount <= 1"
                :aria-valuetext="`Start frame ${gifRangeStartFrame} of ${episodeFrameCount}`"
                aria-label="GIF start frame"
                @input="handleGifRangeBoundaryInput('start', $event)"
              />
              <input
                id="gif-range-end"
                class="gif-range-input gif-range-end"
                type="range"
                min="1"
                :max="episodeFrameCount"
                step="1"
                :value="gifRangeEndFrame"
                :disabled="isSavingEpisode || episodeFrameCount <= 1"
                :aria-valuetext="`End frame ${gifRangeEndFrame} of ${episodeFrameCount}`"
                aria-label="GIF end frame"
                @input="handleGifRangeBoundaryInput('end', $event)"
              />
            </div>
            <div class="gif-frame-range-legend">
              <label for="gif-range-start"><span class="gif-range-dot start"></span>Start {{ gifRangeStartFrame }}</label>
              <span>Drag either handle to preview that frame</span>
              <label for="gif-range-end"><span class="gif-range-dot end"></span>End {{ gifRangeEndFrame }}</label>
            </div>
          </div>
        </div>
        
        <div v-if="(isManualStepping || isReplaying) && canReplay" class="replay-controls">
          <button @click="handleReplay" class="replay-button" :disabled="isReplaying || !!situationDraft || situationBusy" title="Replay (animated)">
            <font-awesome-icon :icon="['fas', 'redo']" />
          </button>
          <button @click="rewindReplay" class="replay-button" :disabled="replayStates.length === 0 || !!situationDraft || situationBusy" title="Rewind to first step">
            <font-awesome-icon :icon="['fas', 'backward-step']" />
          </button>
        </div>

        <PlayByPlayPanel :rows="devPlayByPlay" :game-state="gameState" />

      </div>
      </div>
    </div>
  </main>
</template>

<style scoped>
main {
  display: flex;
  flex-direction: column;
  gap: 1.5rem;
  margin: 0;
  padding: 0;
  border: 0;
  border-radius: 0;
  background: transparent;
  box-shadow: none;
}

.header-container {
  display: flex;
  align-items: flex-start;
  gap: 2rem;
  margin-bottom: 0.5rem;
}

.logo {
  width: 200px;
  height: 200px;
  object-fit: contain;
  border-radius: 20px;
  box-shadow: 0 8px 24px rgba(56, 189, 248, 0.35);
  flex-shrink: 0;
}

.header-content {
  flex: 1;
  display: flex;
  flex-direction: column;
  gap: 0.5rem;
}

.loading,
.error-message {
  text-align: center;
  font-size: 0.95rem;
  color: var(--app-text-muted);
}

.error-message {
  color: #fb7185;
}

.panel {
  background: var(--app-panel);
  border: 1px solid var(--app-panel-border);
  border-radius: 24px;
  padding: 1.5rem;
  box-shadow: 0 20px 45px rgba(2, 6, 23, 0.45);
}

.eval-controls {
  display: flex;
  flex-wrap: wrap;
  justify-content: center;
  gap: 0.8rem;
  margin-bottom: 0.5rem;
}

.toggle-btn {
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
  transition: color 0.15s ease, border 0.15s ease;
}

.toggle-btn:hover:not(:disabled) {
  color: var(--app-accent);
  border-color: var(--app-accent-strong);
}

.toggle-btn:disabled {
  opacity: 0.35;
  cursor: not-allowed;
}

.eval-controls-row {
  display: flex;
  align-items: center;
  gap: 0.75rem;
}

.eval-input {
  width: 110px;
  padding: 0.55rem 0.8rem;
  border-radius: 16px;
  border: 1px solid rgba(56, 189, 248, 0.35);
  background: rgba(13, 20, 38, 0.85);
  color: var(--app-text);
  letter-spacing: 0.05em;
  font-size: 1rem;
}

.eval-button {
  border-radius: 999px;
  border: 1px solid rgba(148, 163, 184, 0.4);
  background: transparent;
  color: var(--app-text);
  padding: 0.5rem 1.2rem;
  text-transform: uppercase;
  letter-spacing: 0.1em;
  font-size: 1rem;
}

.eval-button:hover:not(:disabled) {
  border-color: var(--app-success);
  color: var(--app-success);
}

.eval-button:disabled {
  opacity: 0.4;
}

.eval-status {
  color: var(--app-text-muted);
  font-size: 0.85rem;
}

.eval-progress-bar {
  width: 260px;
  height: 6px;
  background: rgba(15, 23, 42, 0.7);
  border-radius: 999px;
  border: 1px solid rgba(148, 163, 184, 0.35);
  overflow: hidden;
}

.eval-progress-fill {
  height: 100%;
  background: linear-gradient(90deg, var(--app-success), var(--app-accent));
}

.eval-progress-fill.indeterminate {
  animation: indeterminate-progress 1.5s linear infinite;
}

@keyframes indeterminate-progress {
  0% {
    transform: translateX(-100%);
    width: 35%;
  }
  50% {
    transform: translateX(150%);
  }
  100% {
    transform: translateX(-100%);
    width: 35%;
  }
}

.game-container {
  display: flex;
  flex-direction: column;
  gap: 1.5rem;
}

.game-details-row {
  display: grid;
  width: 100%;
  grid-template-columns: repeat(auto-fit, minmax(min(100%, 360px), 1fr));
  align-items: start;
  gap: 1rem;
  min-width: 0;
}
.game-details-row > * { min-width: 0; }
.attention-panel { min-width: 0; container-type: inline-size; border: 1px solid var(--app-panel-border); padding: 0.75rem; }

.top-row {
  order: 1;
  display: grid;
  grid-template-columns: minmax(0, 1fr) minmax(360px, 460px);
  align-items: start;
  gap: 1.5rem;
}

.bottom-tabs-panel {
  order: 2;
  min-height: 2rem;
  background: var(--app-panel);
  border: 1px solid var(--app-panel-border);
  border-radius: 24px;
  padding: 1rem 1.25rem;
  box-shadow: 0 20px 45px rgba(2, 6, 23, 0.45);
}

.bottom-tabs-panel:empty {
  display: none;
}

/* Skill Ratings supplies its own restrained result cards.  Let it sit directly
   on the app surface instead of wrapping it in a second, concentric panel. */
.bottom-tabs-panel.skill-ratings-panel {
  padding: 0;
  border: 0;
  border-radius: 0;
  background: transparent;
  box-shadow: none;
}

.board-area {
  display: flex;
  flex-direction: column;
  gap: 0.6rem;
  align-items: center;
  min-width: 0;
}

.shot-chart-selector {
  margin: -0.25rem 0 0.25rem;
  display: flex;
  align-items: center;
  gap: 0.5rem;
  flex-wrap: wrap;
  justify-content: center;
}
.shot-chart-selector label {
  color: var(--app-text-muted);
  font-size: 0.9rem;
}
.shot-chart-selector select {
  background: rgba(13, 20, 38, 0.85);
  border: 1px solid rgba(56, 189, 248, 0.35);
  color: var(--app-text);
  border-radius: 10px;
  padding: 0.25rem 0.5rem;
}
.shot-chart-selector .inline-check {
  display: inline-flex;
  align-items: center;
  gap: 0.35rem;
  color: var(--app-text-muted);
  font-size: 0.9rem;
}
.shot-chart-selector .inline-check input {
  accent-color: #38bdf8;
}
.shot-chart-selector .status-note {
  color: var(--app-text-muted);
  font-size: 0.85rem;
}
.shot-chart-selector .small-action-button {
  border: 1px solid rgba(56, 189, 248, 0.35);
  border-radius: 999px;
  background: rgba(13, 20, 38, 0.85);
  color: var(--app-text);
  padding: 0.25rem 0.6rem;
  font-size: 0.85rem;
}

.controls-area {
  display: flex;
  flex-direction: column;
  gap: 1rem;
  min-width: 0;
  background: var(--app-panel);
  border: 1px solid var(--app-panel-border);
  border-radius: 24px;
  padding: 1rem;
  box-shadow: 0 20px 45px rgba(2, 6, 23, 0.45);
}

.action-buttons {
  display: flex;
  flex-wrap: wrap;
  gap: 0.6rem;
  justify-content: center;
}

.self-play-speed-row {
  display: flex;
  justify-content: center;
  margin-top: -0.4rem;
}

.turn-self-play-speed-control {
  display: inline-flex;
  align-items: center;
  gap: 0.55rem;
  max-width: 100%;
  padding: 0.36rem 0.7rem;
  border: 1px solid rgba(148, 163, 184, 0.35);
  border-radius: 10px;
  background: rgba(15, 23, 42, 0.4);
  color: var(--app-text-muted);
  font-size: 0.76rem;
  text-transform: uppercase;
  letter-spacing: 0.06em;
}

.turn-self-play-speed-control input[type='range'] {
  width: min(13rem, 34vw);
  accent-color: var(--app-accent);
  cursor: pointer;
}

.turn-self-play-speed-value {
  min-width: 6.5rem;
  color: var(--app-text);
  font-variant-numeric: tabular-nums;
  text-align: right;
}

.self-play-loading {
  display: inline-flex;
  align-items: center;
  align-self: center;
  gap: 0.55rem;
  color: var(--app-text-muted);
  font-size: 0.85rem;
}

.self-play-spinner {
  width: 0.9rem;
  height: 0.9rem;
  border: 2px solid rgba(56, 189, 248, 0.25);
  border-top-color: var(--app-accent);
  border-radius: 50%;
  animation: self-play-spin 0.75s linear infinite;
}

@keyframes self-play-spin {
  to { transform: rotate(360deg); }
}

.save-episode-panel {
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 0.8rem;
  width: 100%;
}

.save-episode-row {
  display: flex;
  align-items: center;
  gap: 0.9rem;
  justify-content: center;
  flex-wrap: wrap;
}

.gif-frame-range-control {
  width: min(760px, calc(100% - 2rem));
  padding: 0.7rem 1rem 0.65rem;
  border: 1px solid rgba(148, 163, 184, 0.3);
  border-radius: 14px;
  background: rgba(8, 11, 19, 0.84);
  color: var(--app-text-muted);
}

.gif-frame-range-header,
.gif-frame-range-legend {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 1rem;
}

.gif-frame-range-header {
  text-transform: uppercase;
  letter-spacing: 0.075em;
  font-size: 0.78rem;
}

.gif-frame-range-header strong {
  color: var(--app-text);
  font-variant-numeric: tabular-nums;
}

.gif-frame-range-header small {
  color: var(--app-text-muted);
  font-size: 0.72rem;
  font-weight: 500;
}

.gif-dual-range {
  position: relative;
  height: 34px;
  margin: 0.35rem 2px 0.15rem;
}

.gif-dual-range-track {
  position: absolute;
  top: 50%;
  right: 9px;
  left: 9px;
  height: 5px;
  border-radius: 999px;
  transform: translateY(-50%);
  background: linear-gradient(
    to right,
    rgba(71, 85, 105, 0.75) 0 var(--gif-range-start),
    var(--app-accent) var(--gif-range-start) var(--gif-range-end),
    rgba(71, 85, 105, 0.75) var(--gif-range-end) 100%
  );
  box-shadow: inset 0 0 0 1px rgba(148, 163, 184, 0.22);
}

.gif-range-input {
  position: absolute;
  inset: 0;
  width: 100%;
  height: 34px;
  margin: 0;
  appearance: none;
  -webkit-appearance: none;
  pointer-events: none;
  background: transparent;
}

.gif-range-input::-webkit-slider-runnable-track {
  height: 5px;
  background: transparent;
}

.gif-range-input::-webkit-slider-thumb {
  width: 18px;
  height: 18px;
  margin-top: -6.5px;
  border: 2px solid #07111f;
  border-radius: 50%;
  appearance: none;
  -webkit-appearance: none;
  pointer-events: auto;
  cursor: ew-resize;
  box-shadow: 0 0 0 2px rgba(255, 255, 255, 0.82), 0 0 10px currentColor;
}

.gif-range-start::-webkit-slider-thumb {
  color: var(--app-accent);
  background: var(--app-accent);
  transform: translateY(-3px);
}

.gif-range-end::-webkit-slider-thumb {
  color: #fbbf24;
  background: #fbbf24;
  transform: translateY(3px);
}

.gif-range-input::-moz-range-track {
  height: 5px;
  background: transparent;
}

.gif-range-input::-moz-range-thumb {
  width: 16px;
  height: 16px;
  border: 2px solid #07111f;
  border-radius: 50%;
  pointer-events: auto;
  cursor: ew-resize;
  box-shadow: 0 0 0 2px rgba(255, 255, 255, 0.82), 0 0 10px currentColor;
}

.gif-range-start::-moz-range-thumb {
  color: var(--app-accent);
  background: var(--app-accent);
  transform: translateY(-3px);
}

.gif-range-end::-moz-range-thumb {
  color: #fbbf24;
  background: #fbbf24;
  transform: translateY(3px);
}

.gif-range-input:focus-visible {
  outline: 1px solid rgba(255, 255, 255, 0.82);
  outline-offset: 3px;
  border-radius: 999px;
}

.gif-range-input:disabled::-webkit-slider-thumb {
  cursor: not-allowed;
  opacity: 0.45;
}

.gif-range-input:disabled::-moz-range-thumb {
  cursor: not-allowed;
  opacity: 0.45;
}

.gif-frame-range-legend {
  font-size: 0.72rem;
  font-variant-numeric: tabular-nums;
}

.gif-frame-range-legend label {
  display: inline-flex;
  align-items: center;
  gap: 0.35rem;
  color: var(--app-text);
  cursor: pointer;
}

.gif-range-dot {
  width: 0.55rem;
  height: 0.55rem;
  border-radius: 50%;
}

.gif-range-dot.start {
  background: var(--app-accent);
}

.gif-range-dot.end {
  background: #fbbf24;
}

.gif-speed-control {
  display: flex;
  align-items: center;
  gap: 0.5rem;
  padding: 0.4rem 0.8rem;
  border: 1px solid rgba(148, 163, 184, 0.35);
  border-radius: 10px;
  background: rgba(15, 23, 42, 0.4);
  color: var(--app-text-muted);
}

.gif-width-control {
  display: flex;
  align-items: center;
  gap: 0.45rem;
  padding: 0.4rem 0.8rem;
  border: 1px solid rgba(148, 163, 184, 0.35);
  border-radius: 10px;
  background: rgba(15, 23, 42, 0.4);
  color: var(--app-text-muted);
}

.gif-width-control input {
  width: 5.25rem;
  border: 1px solid rgba(148, 163, 184, 0.45);
  border-radius: 5px;
  background: rgba(2, 6, 23, 0.75);
  color: var(--app-text);
  padding: 0.2rem 0.35rem;
}

.gif-detail-control {
  display: flex;
  align-items: center;
  gap: 0.45rem;
  padding: 0.4rem 0.8rem;
  border: 1px solid rgba(148, 163, 184, 0.35);
  border-radius: 10px;
  background: rgba(15, 23, 42, 0.4);
  color: var(--app-text-muted);
}

.gif-detail-control select {
  border: 1px solid rgba(148, 163, 184, 0.45);
  border-radius: 5px;
  background: rgba(2, 6, 23, 0.75);
  color: var(--app-text);
  padding: 0.2rem 0.35rem;
}

.gif-speed-control input[type='range'] {
  accent-color: var(--app-accent);
}

.gif-speed-label {
  font-weight: 600;
  color: var(--app-text);
  min-width: 84px;
  text-align: right;
}

.action-button,
.save-episode-button,
.replay-button,
.step-button {
  flex: 1;
  border-radius: 999px;
  border: 1px solid rgba(148, 163, 184, 0.4);
  background: transparent;
  color: var(--app-text);
  padding: 0.55rem 1rem;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  font-size: 1rem;
  transition: border 0.15s ease, color 0.15s ease;
}

.self-play-icon { margin-right: 0.5em; }
.action-button.transport-step { flex: 0 0 48px; }
.playback-timeline { max-width: 760px; margin: 0.7rem auto; color: var(--app-text); font-size: 12px; }
.timeline-caption { display: flex; justify-content: space-between; align-items: center; gap: 1rem; }
.timeline-track { position: relative; padding-top: 9px; }
.timeline-track input { width: 100%; margin: 0; }
.timeline-markers { position: absolute; left: 8px; right: 8px; top: 2px; height: 10px; z-index: 1; pointer-events: none; }
.timeline-marker { position: absolute; width: 9px; height: 10px; padding: 0; border: 0; transform: translateX(-50%); background: #db8a00; border-radius: 2px; pointer-events: auto; cursor: pointer; }
.timeline-marker:disabled { cursor: default; }
.timeline-marker:focus-visible { outline: 2px solid var(--app-text); outline-offset: 2px; }
.timeline-marker.shot { background: #278a47; }
.timeline-marker.block { background: #278a47; }
.timeline-marker.violation { background: #c33434; }
.playback-timeline small { display: block; text-align: right; }

.action-button:hover:not(:disabled),
.save-episode-button:hover,
.replay-button:hover,
.step-button:hover:not(:disabled) {
  border-color: var(--app-accent);
  color: var(--app-accent);
}

.action-button:disabled,
.save-episode-button:disabled,
.replay-button:disabled,
.step-button:disabled {
  opacity: 0.3;
  cursor: not-allowed;
}

.replay-controls {
  display: flex;
  align-items: center;
  gap: 1rem;
  padding: 1rem;
  background: rgba(8, 11, 19, 0.85);
  border-radius: 24px;
  border: 1px solid rgba(148, 163, 184, 0.2);
  justify-content: center;
}

.step-controls-inline {
  display: flex;
  align-items: center;
  gap: 0.5rem;
  color: var(--app-text-muted);
}

.step-indicator {
  font-size: 0.85rem;
  min-width: 60px;
  text-align: center;
}

@media (max-width: 1260px) {
  .top-row {
    grid-template-columns: 1fr;
  }

  .turn-self-play-speed-control input[type='range'] {
    width: min(15rem, 44vw);
  }
}

@media (max-width: 640px) {
  .gif-frame-range-header,
  .gif-frame-range-legend {
    align-items: flex-start;
    flex-direction: column;
    gap: 0.35rem;
  }

  .gif-frame-range-legend > span {
    order: 3;
  }
}

.rebound-preview-panel {
  margin-top: 1rem;
  padding: 1rem;
  border: 1px solid rgba(56, 189, 248, 0.25);
  border-radius: 18px;
  background: rgba(15, 23, 42, 0.62);
}

.rebound-preview-header,
.rebound-preview-meta,
.rebound-preview-controls {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.75rem;
}

.rebound-preview-toggles {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 0.45rem 0.9rem;
}

.rebound-preview-header {
  justify-content: space-between;
}

.rebound-preview-toggle {
  color: var(--app-text);
}

.rebound-preview-refresh {
  border: 1px solid rgba(56, 189, 248, 0.45);
  border-radius: 999px;
  background: transparent;
  color: var(--app-accent);
  padding: 0.35rem 0.8rem;
}

.rebound-preview-controls {
  margin-top: 0.75rem;
}

.rebound-preview-controls label {
  display: flex;
  flex-direction: column;
  gap: 0.2rem;
  color: var(--app-text-muted);
  font-size: 0.75rem;
}

.rebound-preview-controls input {
  width: 92px;
  padding: 0.35rem 0.5rem;
  border: 1px solid rgba(56, 189, 248, 0.3);
  border-radius: 10px;
  background: rgba(2, 6, 23, 0.65);
  color: var(--app-text);
}

.rebound-preview-status {
  margin-top: 0.75rem;
  color: var(--app-text-muted);
  font-size: 0.85rem;
}

.rebound-preview-summary {
  margin-top: 0.8rem;
}

.rebound-preview-meta {
  color: var(--app-text);
  font-size: 0.84rem;
}

.rebound-winner-list {
  display: grid;
  gap: 0.35rem;
  margin-top: 0.75rem;
}

.rebound-winner-list-title {
  color: var(--app-text-muted);
  font-size: 0.76rem;
  letter-spacing: 0.02em;
}

.rebound-winner-row {
  display: grid;
  grid-template-columns: 44px minmax(80px, 1fr) 48px;
  align-items: center;
  gap: 0.5rem;
  font-size: 0.8rem;
}

.rebound-winner-player {
  color: var(--app-text);
  font-weight: 700;
}

.rebound-winner-bar {
  height: 7px;
  border-radius: 999px;
  background: rgba(30, 41, 59, 0.9);
  overflow: hidden;
}

.rebound-winner-bar span {
  display: block;
  height: 100%;
  border-radius: inherit;
  background: linear-gradient(90deg, #38bdf8, #fbbf24);
}

.rebound-winner-prob {
  color: var(--app-accent);
  text-align: right;
}
</style>
