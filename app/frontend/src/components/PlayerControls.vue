<script setup>
import { ref, computed, watch, onMounted, onBeforeUnmount, nextTick } from 'vue';
import { defineExpose } from 'vue';
import { teamDisplayNames } from '../utils/teamIdentity';
import HexagonControlPad from './HexagonControlPad.vue';
import MathEquation from './MathEquation.vue';
import SkillRatingsWorkbench from './SkillRatingsWorkbench.vue';
import {
  applyStartTemplate,
  cancelPlaybookAnalysis,
  getActionValues,
  getPlaybookProgress,
  getRewards,
  importStartTemplateLibrary,
  loadStartTemplateLibrary,
  mctsAdvise,
  runPlaybookAnalysis,
  saveStartTemplateLibrary,
  sampleEvalPlayerSkills,
  setOffenseSkills,
  setPassTargetStrategy,
  setPassLogitBias,
  setBallHolder,
  setIntentState,
  setStartTemplateLibrary,
  captureCounterfactualSnapshot,
  restoreCounterfactualSnapshot,
  replayCounterfactualSnapshot,
  setCurrentReboundSkills,
  setShotPressureParams,
  setPassInterceptionParams,
  setDefenderPressureParams,
  setReboundParams,
} from '@/services/api';
import {
  addEpisodeCheckPickupStats,
  countTeamOffensivePossessions,
  ensureCheckPickupStats,
  getEpisodeMultiPossessionScoreTotals,
  getNativeMultiPossessionScoreTotals,
  loadStats,
  saveStats,
  resetStatsStorage,
} from '@/services/stats';
import { isJaxModelState } from '@/utils/modelBackend';

function formatParamCount(n) {
  if (n === null || n === undefined) return 'N/A';
  const num = Number(n);
  if (Number.isNaN(num)) return 'N/A';
  if (num >= 1_000_000) return `${(num / 1_000_000).toFixed(2)}M`;
  if (num >= 1_000) return `${(num / 1_000).toFixed(1)}k`;
  return String(num);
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

function deepCloneJson(value, fallback = null) {
  try {
    return JSON.parse(JSON.stringify(value));
  } catch {
    return fallback;
  }
}

function prettyJson(value) {
  if (value === null || value === undefined) return 'N/A';
  try {
    return JSON.stringify(value, null, 2);
  } catch {
    return String(value);
  }
}

const props = defineProps({
  gameState: Object,
  activePlayerId: Number,
  playerDisplayNames: {
    type: Object,
    default: () => ({}),
  },
  playerJerseyNumbers: {
    type: Object,
    default: () => ({}),
  },
  disabled: {
    type: Boolean,
    default: false,
  },
  isReplaying: {
    type: Boolean,
    default: false,
  },
  isManualStepping: {
    type: Boolean,
    default: false,
  },
  isEvaluating: {
    type: Boolean,
    default: false,
  },
  aiMode: {
    type: Boolean,
    default: false,
  },
  fastSelfPlay: {
    type: Boolean,
    default: false,
  },
  deterministic: {
    type: Boolean,
    default: true,
  },
  opponentDeterministic: {
    type: Boolean,
    default: true,
  },
  showOpponentActions: {
    type: Boolean,
    default: true,
  },
  moveHistory: {
    type: Array,
    default: () => [],
  },
  // Current shot clock value (for highlighting in moves table)
  currentShotClock: {
    type: Number,
    default: null,
    required: false,
  },
  // Cumulative defender pressure exposure for the current episode
  pressureExposure: {
    type: Number,
    default: 0,
  },
  // When provided, overrides internal selections to reflect actual applied actions
  externalSelections: {
    type: Object,
    default: null,
  },
  policyOptions: {
    type: Array,
    default: () => [],
  },
  policiesLoading: {
    type: Boolean,
    default: false,
  },
  policyLoadError: {
    type: String,
    default: null,
  },
  isPolicySwapping: {
    type: Boolean,
    default: false,
  },
  multiPossessionRestarting: {
    type: Boolean,
    default: false,
  },
  initialUseMcts: {
    type: Boolean,
    default: false,
  },
  initialActiveTab: {
    type: String,
    default: 'environment',
  },
  mctsStepRunning: {
    type: Boolean,
    default: false,
  },
  // MCTS results returned from the last step (when backend ran MCTS)
  mctsResults: {
    type: Object,
    default: null,
  },
  evalConfig: {
    type: Object,
    default: null,
  },
  templateConfig: {
    type: Object,
    default: null,
  },
  evalNumEpisodes: {
    type: Number,
    default: 100,
  },
  evalProgress: {
    type: Object,
    default: null,
  },
  perPlayerEvalStats: {
    type: Object,
    default: null,
  },
  perIntentEvalStats: {
    type: Object,
    default: null,
  },
  tabsMountEl: {
    type: null,
    default: null,
  },
  tabsMountSelector: {
    type: String,
    default: '',
  },
  attentionMountEl: { type: null, default: null },
});

const teamNames = computed(() => teamDisplayNames(props.gameState, { nicknameOnly: true }));

function formatPlayerIdentity(playerId) {
  const id = Number(playerId);
  if (!Number.isFinite(id)) return 'Unknown player';
  const names = props.playerDisplayNames || {};
  const numbers = props.playerJerseyNumbers || {};
  const rawName = names[id] ?? names[String(id)];
  const rawNumber = numbers[id] ?? numbers[String(id)] ?? id;
  const name = typeof rawName === 'string' ? rawName.trim().split(/\s+/).at(-1).toUpperCase() : '';
  const jersey = String(rawNumber ?? '').trim();
  if (name && jersey) return `${name} #${jersey}`;
  if (name) return name;
  return `Player #${jersey || id}`;
}

function playerTeamName(playerId) {
  const state = props.gameState || {};
  const belongsTo = key => (state[key] || []).some(value => Number(value) === Number(playerId));
  return belongsTo('team_a_ids') ? teamNames.value.team_a
    : belongsTo('team_b_ids') ? teamNames.value.team_b
    : belongsTo('user_player_ids') ? teamNames.value.player
    : belongsTo('ai_player_ids') ? teamNames.value.ai : '';
}

function observationPlayerLabel(playerId) {
  return [formatPlayerIdentity(playerId), playerTeamName(playerId)].filter(Boolean).join(' · ');
}

function groupSkillRowsByTeam(rows) {
  const userIds = new Set((props.gameState?.user_player_ids || []).map(Number));
  const aiIds = new Set((props.gameState?.ai_player_ids || []).map(Number));
  const groups = new Map();
  rows.forEach((row, inputIndex) => {
    const id = Number(row.playerId);
    const key = userIds.has(id) ? 'player' : aiIds.has(id) ? 'ai' : (row.teamClass || 'unknown');
    if (!groups.has(key)) {
      groups.set(key, { key, name: teamNames.value[key] || 'Unknown team', rows: [] });
    }
    // Preserve the original input index when grouping editable rebound rows.
    groups.get(key).rows.push({ ...row, inputIndex });
  });
  return ['player', 'ai', 'unknown'].flatMap(key => groups.has(key) ? [groups.get(key)] : []);
}

const emit = defineEmits(['actions-submitted', 'update:activePlayerId', 'move-recorded', 'policy-swap-requested', 'swap-teams-requested', 'selections-changed', 'refresh-policies', 'mcts-options-changed', 'mcts-toggle-changed', 'state-updated', 'eval-config-changed', 'template-config-changed', 'eval-run', 'template-self-play', 'active-tab-changed', 'ball-holder-updating', 'ball-holder-changed', 'stats-reset', 'counterfactual-replay-loaded', 'playbook-analysis-loaded', 'pass-lab-config-changed', 'multi-possession-limit-requested']);

const hasExternalTabsMount = computed(() => String(props.tabsMountSelector || '').trim().length > 0);
const resolvedTabsMount = computed(() => {
  return String(props.tabsMountSelector || '').trim();
});
const tabsTeleportEnabled = ref(false);
const tabsMountTargetEl = computed(() => props.tabsMountEl || null);
const resolvedTabsTeleportTarget = computed(() => {
  return tabsMountTargetEl.value || resolvedTabsMount.value || 'body';
});
const useExternalTabsTeleport = computed(() => {
  return Boolean(tabsMountTargetEl.value) || (hasExternalTabsMount.value && tabsTeleportEnabled.value);
});

function refreshTabsTeleportTarget() {
  if (tabsMountTargetEl.value) {
    tabsTeleportEnabled.value = true;
    return;
  }
  if (!hasExternalTabsMount.value || typeof document === 'undefined') {
    tabsTeleportEnabled.value = false;
    return;
  }
  tabsTeleportEnabled.value = Boolean(document.querySelector(resolvedTabsMount.value));
}

const selectedActions = ref({});
const selectedPassTargets = ref({});
const passMode = computed(() => String(props.gameState?.pass_mode || 'directional').toLowerCase());
const isPointerPassMode = computed(() => passMode.value === 'pointer_targeted');
const POINTER_PASS_SLOT_ACTIONS = ['PASS_E', 'PASS_NE', 'PASS_NW', 'PASS_W', 'PASS_SW', 'PASS_SE'];

function isBallHolderPlayer(playerId) {
  const bh = props.gameState?.ball_holder;
  if (bh === null || bh === undefined) return false;
  return String(playerId) === String(bh);
}

function getPointerPassTeammatesForPlayer(playerId) {
  const pid = Number(playerId);
  if (!Number.isFinite(pid)) return [];
  const offense = props.gameState?.offense_ids || [];
  const defense = props.gameState?.defense_ids || [];
  const sameTeam = offense.includes(pid) ? offense : defense.includes(pid) ? defense : [];
  const teammates = sameTeam
    .map((id) => Number(id))
    .filter((id) => Number.isFinite(id) && id !== pid);
  teammates.sort((a, b) => a - b);
  return teammates.slice(0, POINTER_PASS_SLOT_ACTIONS.length);
}

function resolvePointerPassTarget(playerId, actionName) {
  if (!isPointerPassMode.value) return null;
  const pid = Number(playerId);
  if (!Number.isFinite(pid)) return null;
  const teammates = getPointerPassTeammatesForPlayer(pid);
  const isValidTarget = (targetId) => teammates.includes(Number(targetId));

  const action = typeof actionName === 'string' ? actionName : '';
  if (action.startsWith('PASS->')) {
    const parsed = Number(action.replace('PASS->', ''));
    return Number.isFinite(parsed) && isValidTarget(parsed) ? parsed : null;
  }
  if (!action.startsWith('PASS_')) return null;

  const explicitTarget = selectedPassTargets.value?.[pid];
  if (Number.isFinite(Number(explicitTarget)) && isValidTarget(explicitTarget)) {
    return Number(explicitTarget);
  }

  const slotIdx = POINTER_PASS_SLOT_ACTIONS.indexOf(action);
  if (slotIdx < 0) return null;
  if (slotIdx >= teammates.length) return null;
  return Number(teammates[slotIdx]);
}

function getResolvedPointerPassTarget(playerId) {
  const effectiveAction = getEffectiveSelectedAction(playerId);
  return resolvePointerPassTarget(playerId, effectiveAction);
}

const activeResolvedPassTarget = computed(() => {
  const active = props.activePlayerId;
  if (active === null || active === undefined) return null;
  const resolved = getResolvedPointerPassTarget(active);
  return Number.isFinite(Number(resolved)) ? Number(resolved) : null;
});

const activeEffectiveAction = computed(() => {
  const active = props.activePlayerId;
  if (active === null || active === undefined) return '';
  return String(getEffectiveSelectedAction(active) || '');
});

const activeHasPassSelection = computed(() => {
  const action = activeEffectiveAction.value;
  return action.startsWith('PASS_') || action.startsWith('PASS->');
});

function isPointerPassButtonSelected(targetId) {
  if (!activeHasPassSelection.value) return false;
  return activeResolvedPassTarget.value !== null && activeResolvedPassTarget.value === Number(targetId);
}

function buildDisplaySelections(selections) {
  const displaySelections = {};
  for (const [pid, actionName] of Object.entries(selections || {})) {
    const action = typeof actionName === 'string' ? actionName : '';
    const isPassAction = action.startsWith('PASS_') || action.startsWith('PASS->');
    const numericPid = Number(pid);
    if (!isPassAction) {
      displaySelections[pid] = actionName;
      continue;
    }

    if (isPointerPassMode.value && !isBallHolderPlayer(pid)) {
      continue;
    }

    const resolvedTarget = resolvePointerPassTarget(numericPid, action);
    if (Number.isFinite(Number(resolvedTarget))) {
      displaySelections[pid] = `PASS->${Number(resolvedTarget)}`;
    } else {
      displaySelections[pid] = action;
    }
  }
  return displaySelections;
}

function normalizeTrainingParamsForUi(params) {
  if (!params || typeof params !== 'object') return {};
  const normalized = { ...params };
  for (const [rawKey, value] of Object.entries(params)) {
    const key = String(rawKey);
    if (key.startsWith('jax/env/')) {
      const alias = key.slice('jax/env/'.length);
      if (alias && normalized[alias] === undefined) normalized[alias] = value;
      continue;
    }
    if (key.startsWith('jax/')) {
      const alias = key.slice('jax/'.length);
      if (alias && normalized[alias] === undefined) normalized[alias] = value;
    }
  }
  return normalized;
}

function coerceTrainingBool(value, fallback = false) {
  if (value === null || value === undefined || value === '') return fallback;
  if (typeof value === 'boolean') return value;
  if (typeof value === 'number') return value !== 0;
  const text = String(value).trim().toLowerCase();
  if (['1', 'true', 'yes', 'y', 't', 'on'].includes(text)) return true;
  if (['0', 'false', 'no', 'n', 'f', 'off'].includes(text)) return false;
  return fallback;
}

const trainingParamsForUi = computed(() => normalizeTrainingParamsForUi(props.gameState?.training_params || {}));
const paramCounts = computed(() => trainingParamsForUi.value?.param_counts || null);
const selectorTrainingParams = computed(() => trainingParamsForUi.value || {});
function formatProbabilityPercent(value, digits = 1) {
  if (value === null || value === undefined || value === '') return 'N/A';
  const numeric = Number(value);
  if (!Number.isFinite(numeric)) return String(value);
  const pct = Math.abs(numeric) <= 1 ? numeric * 100 : numeric;
  return `${pct.toFixed(digits)}%`;
}
const opponentDeterministicEpisodeSummary = computed(() => {
  const params = trainingParamsForUi.value || {};
  const start = params.opponent_deterministic_episode_prob_start;
  const end = params.opponent_deterministic_episode_prob_end;
  const base = params.opponent_deterministic_episode_prob;
  if (start !== null && start !== undefined && start !== '') {
    if (end !== null && end !== undefined && end !== '' && Number(end) !== Number(start)) {
      return `${formatProbabilityPercent(start)} → ${formatProbabilityPercent(end)}`;
    }
    return formatProbabilityPercent(start);
  }
  if (base !== null && base !== undefined && base !== '') {
    return formatProbabilityPercent(base);
  }
  if (params.deterministic_opponent !== null && params.deterministic_opponent !== undefined && params.deterministic_opponent !== '') {
    return coerceTrainingBool(params.deterministic_opponent, false) ? '100.0%' : '0.0%';
  }
  return 'N/A';
});
const opponentDeterministicEpisodeObservedSummary = computed(() => {
  const params = trainingParamsForUi.value || {};
  return formatProbabilityPercent(params.opponent_deterministic_episode_rate);
});
const opponentDeterministicEpisodeIsScheduled = computed(() => {
  const params = trainingParamsForUi.value || {};
  return (
    params.opponent_deterministic_episode_prob_start !== null
    && params.opponent_deterministic_episode_prob_start !== undefined
    && params.opponent_deterministic_episode_prob_start !== ''
  ) || (
    params.opponent_deterministic_episode_prob_end !== null
    && params.opponent_deterministic_episode_prob_end !== undefined
    && params.opponent_deterministic_episode_prob_end !== ''
  );
});
const opponentDeterministicEpisodeScheduleSummary = computed(() => (
  opponentDeterministicEpisodeIsScheduled.value
    ? formatScheduleWindow(trainingParamsForUi.value || {}, 'opponent_deterministic_episode_prob')
    : ''
));
const selectorEnabled = computed(() =>
  coerceTrainingBool(selectorTrainingParams.value?.intent_selector_enabled, false)
);
const selectorAlphaSummary = computed(() => {
  if (!selectorEnabled.value) return 'Disabled';
  const start = selectorTrainingParams.value?.intent_selector_alpha_start;
  const end = selectorTrainingParams.value?.intent_selector_alpha_end;
  if (start === null || start === undefined) return 'N/A';
  if (end === null || end === undefined || Number(start) === Number(end)) {
    return String(start);
  }
  return `${start} → ${end}`;
});
const selectorScheduleSummary = computed(() => {
  if (!selectorEnabled.value) return 'Disabled';
  return formatScheduleWindow(selectorTrainingParams.value, 'intent_selector_alpha');
});
const selectorEpsSummary = computed(() => {
  if (!selectorEnabled.value) return 'Disabled';
  const start = selectorTrainingParams.value?.intent_selector_eps_start;
  const end = selectorTrainingParams.value?.intent_selector_eps_end;
  if (start === null || start === undefined) return 'N/A';
  if (end === null || end === undefined || Number(start) === Number(end)) {
    return String(start);
  }
  return `${start} → ${end}`;
});
const selectorEpsScheduleSummary = computed(() => {
  if (!selectorEnabled.value) return 'Disabled';
  return formatScheduleWindow(selectorTrainingParams.value, 'intent_selector_eps');
});
const selectorMultiselectEnabled = computed(() =>
  coerceTrainingBool(selectorTrainingParams.value?.intent_selector_multiselect_enabled, false)
);
const selectorMinPlayStepsSummary = computed(() => {
  if (!selectorEnabled.value) return 'Disabled';
  if (!selectorMultiselectEnabled.value) return 'N/A (multiselect off)';
  return selectorTrainingParams.value?.intent_selector_min_play_steps ?? 'N/A';
});
const selectorDecisionBoundaryLabel = computed(() => {
  if (!selectorEnabled.value) return 'Disabled';
  if (selectorMultiselectEnabled.value) {
    return 'Possession start + completed-pass reselection';
  }
  return 'Possession start only';
});
const taskRewardScaleSummary = computed(() => {
  const start = selectorTrainingParams.value?.task_reward_scale_start;
  const end = selectorTrainingParams.value?.task_reward_scale_end;
  if (start === null || start === undefined) return 'Disabled';
  if (end === null || end === undefined || Number(start) === Number(end)) {
    return String(start);
  }
  return `${start} → ${end}`;
});
const taskRewardScheduleSummary = computed(() => {
  const start = selectorTrainingParams.value?.task_reward_scale_start;
  if (start === null || start === undefined) return 'Disabled';
  return formatScheduleWindow(selectorTrainingParams.value, 'task_reward_scale');
});
const selectorHeadContextLabel = computed(() => {
  const policyClass = String(selectorTrainingParams.value?.policy_class || '');
  return policyClass.includes('SetAttention') ? 'Shared set-attention encoder' : 'Shared policy encoder';
});
const selectorMode = computed(() =>
  String(selectorTrainingParams.value?.intent_selector_mode || 'callback').toLowerCase()
);
const selectorUsesIntegratedPath = computed(() => selectorMode.value === 'integrated');
const selectorImplementationLabel = computed(() => {
  return selectorUsesIntegratedPath.value ? 'Integrated PPO path' : 'Callback prototype';
});
const selectorValueCoef = computed(() => selectorTrainingParams.value?.intent_selector_value_coef);
const selectorCriticEnabled = computed(() =>
  Boolean(
    selectorEnabled.value
    && selectorUsesIntegratedPath.value
    && selectorValueCoef.value !== null
    && selectorValueCoef.value !== undefined
  )
);
const selectorHeadSummary = computed(() => {
  if (!selectorEnabled.value) return 'N/A';
  if (selectorCriticEnabled.value) return 'Intent logits + selector value head';
  return 'Intent logits head';
});
const selectorObjectiveLabel = computed(() => {
  if (!selectorEnabled.value) return 'Disabled';
  if (selectorCriticEnabled.value) return 'Clipped PPO selector loss + full-possession value baseline';
  if (selectorUsesIntegratedPath.value) return 'Integrated selector policy loss';
  return 'Callback-side selector prototype';
});
const selectorCreditAssignmentLabel = computed(() => {
  if (!selectorEnabled.value) return 'Disabled';
  return selectorCriticEnabled.value
    ? 'Full-possession return against selector value baseline'
    : 'Full-possession return';
});
const movesColumnCount = computed(() => (allPlayerIds.value?.length || 0) + 4);
const pressureExposureDisplay = computed(() => {
  const val = Number(props.pressureExposure);
  return Number.isFinite(val) ? val.toFixed(3) : '0.000';
});

watch(selectedActions, (newActions) => {
  emit('selections-changed', buildDisplaySelections(newActions));
}, { deep: true });

watch(selectedPassTargets, () => {
  emit('selections-changed', buildDisplaySelections(selectedActions.value));
}, { deep: true });

const actionValues = ref(null);
const valueRange = ref({ min: 0, max: 0 });

function applyStoredActionValues(storedValues) {
  if (!storedValues) {
    actionValues.value = null;
    valueRange.value = { min: 0, max: 0 };
    return;
  }

  const converted = {};
  const numericValues = [];

  Object.entries(storedValues).forEach(([playerId, actionDict]) => {
    const playerValues = {};
    Object.entries(actionDict || {}).forEach(([actionName, value]) => {
      const numeric = Number(value);
      if (!Number.isNaN(numeric)) {
        playerValues[actionName] = numeric;
        numericValues.push(numeric);
      }
    });
    converted[playerId] = playerValues;
  });

  actionValues.value = converted;
  if (numericValues.length > 0) {
    valueRange.value = {
      min: Math.min(...numericValues),
      max: Math.max(...numericValues),
    };
  } else {
    valueRange.value = { min: 0, max: 0 };
  }
}
// shot probability is displayed on the board, not in controls
const policyProbabilities = ref(null);

const availablePolicies = computed(() => props.policyOptions || []);
const policiesLoading = computed(() => props.policiesLoading);
const policyLoadError = computed(() => props.policyLoadError);
const userPolicySelection = ref('');
const opponentPolicySelection = ref('');
const isMultiPossessionGame = computed(() => Boolean(props.gameState?.enable_multi_possession));
const isGameClockGame = computed(() => props.gameState?.episode_end_mode === 'game_clock');
const multiPossessionLimitInput = ref(25);
const madeBasketRestartModeInput = ref('baseline_inbound');
const checkDeadlineStepsInput = ref(5);
const checkSetupStepsInput = ref(0);
const normalizedMultiPossessionLimit = computed(() => {
  const value = Math.trunc(Number(multiPossessionLimitInput.value));
  return Number.isFinite(value) && value >= 1 ? value : 1;
});
const multiPossessionLimitIsCurrent = computed(() => (
  (isGameClockGame.value
    || normalizedMultiPossessionLimit.value === Number(props.gameState?.multi_possession_limit))
  && madeBasketRestartModeInput.value === String(
    props.gameState?.made_basket_restart_mode ?? 'baseline_inbound'
  )
  && Math.trunc(Number(checkDeadlineStepsInput.value))
    === Number(props.gameState?.check_deadline_steps ?? 5)
  && Math.trunc(Number(checkSetupStepsInput.value))
    === Number(props.gameState?.check_setup_steps ?? 0)
));

watch(
  () => props.gameState?.multi_possession_limit,
  (value) => {
    const parsed = Math.trunc(Number(value));
    multiPossessionLimitInput.value = Number.isFinite(parsed) && parsed >= 1 ? parsed : 25;
  },
  { immediate: true },
);

watch(
  () => [
    props.gameState?.made_basket_restart_mode,
    props.gameState?.check_deadline_steps,
    props.gameState?.check_setup_steps,
  ],
  ([mode, deadline, setup]) => {
    madeBasketRestartModeInput.value = String(mode ?? 'baseline_inbound');
    const parsed = Math.trunc(Number(deadline));
    checkDeadlineStepsInput.value = Number.isFinite(parsed) && parsed >= 1 ? parsed : 5;
    const parsedSetup = Math.trunc(Number(setup));
    checkSetupStepsInput.value = Number.isFinite(parsedSetup) && parsedSetup >= 0
      ? parsedSetup
      : 0;
  },
  { immediate: true },
);

function requestMultiPossessionLimitRestart() {
  if (!isMultiPossessionGame.value || multiPossessionLimitIsCurrent.value) return;
  emit('multi-possession-limit-requested', {
    multiPossessionLimit: normalizedMultiPossessionLimit.value,
    madeBasketRestartMode: madeBasketRestartModeInput.value,
    checkDeadlineSteps: Math.max(1, Math.trunc(Number(checkDeadlineStepsInput.value) || 5)),
    checkSetupSteps: Math.max(0, Math.trunc(Number(checkSetupStepsInput.value) || 0)),
  });
}

const playerPolicyLabel = computed(() => {
  if (props.gameState?.league_rosters?.teams) return teamNames.value.player;
  if (isMultiPossessionGame.value) return 'Player team';
  return `Player (${props.gameState?.user_team_name || 'OFFENSE'})`;
});
const opponentPolicyLabel = computed(() => {
  if (props.gameState?.league_rosters?.teams) return teamNames.value.ai;
  if (isMultiPossessionGame.value) return 'Opponent team';
  return `Opponent (${props.gameState?.user_team_name === 'OFFENSE' ? 'DEFENSE' : 'OFFENSE'})`;
});
const playerPolicyTooltip = computed(() => (
  isMultiPossessionGame.value
    ? 'Select the neural network policy for the player team. It controls that team on both offense and defense.'
    : 'Select the neural network policy controlling the player\'s team.'
));
const opponentPolicyTooltip = computed(() => (
  isMultiPossessionGame.value
    ? 'Select the neural network policy for the opponent team. Mirror uses the player policy; any other checkpoint is used on both offense and defense.'
    : 'Select the neural network policy controlling the opponent team. Mirror uses the same policy as the player.'
));

watch(
  () => props.gameState?.unified_policy_name,
  (name) => {
    userPolicySelection.value = name || '';
  },
  { immediate: true }
);

watch(
  () => props.gameState?.opponent_unified_policy_name,
  (name) => {
    opponentPolicySelection.value = name || '';
  },
  { immediate: true }
);

function handlePolicySelection(type, event) {
  if (props.isPolicySwapping || props.policiesLoading) return;
  const value = event?.target?.value ?? '';
  if (type === 'user') {
    if (value === (userPolicySelection.value || '')) return;
    if (!value) return;
    userPolicySelection.value = value;
    emit('policy-swap-requested', { target: 'user', policyName: value });
    return;
  }

  if (value === (opponentPolicySelection.value || '')) return;
  opponentPolicySelection.value = value;
  emit('policy-swap-requested', { target: 'opponent', policyName: value });
}

function formatCheckpointLabel(policyName) {
  const name = String(policyName || '').trim();
  if (!name) return 'Unknown checkpoint';
  const updateMatch = name.match(/(?:phase_a_)?update_(\d+)/);
  if (updateMatch) {
    return `Update ${Number(updateMatch[1]).toLocaleString()} (${name})`;
  }
  if (name === 'latest' || name === 'phase_a_latest') {
    return `Latest (${name})`;
  }
  return name;
}

// Offense skill overrides (Environment tab)
const offenseSkillInputs = ref({ layup: [], three_pt: [], dunk: [] });
const offenseSkillSampled = ref({ layup: [], three_pt: [], dunk: [] });
const skillsUpdating = ref(false);
const skillsError = ref(null);
const reboundSkillInputs = ref([]);
const reboundSkillUpdating = ref(false);
const reboundSkillError = ref(null);
const passStrategyUpdating = ref(false);
const passStrategyError = ref(null);
const passLogitBiasInput = ref(0);
const passLogitBiasDefault = 0.0;
const passLogitBiasUpdating = ref(false);
const passLogitBiasError = ref(null);
const intentStateInput = ref({
  active: false,
  intent_index: 0,
  intent_age: 0,
});
const intentStateUpdating = ref(false);
const intentStateError = ref(null);
const counterfactualSnapshotUpdating = ref(false);
const counterfactualSnapshotError = ref(null);
const playbookIntentInput = ref('');
const PLAYBOOK_DEFAULT_ROLLOUTS_PER_INTENT = 24;
const PLAYBOOK_MAX_ROLLOUTS_PER_INTENT = 512;
const playbookNumRollouts = ref(24);
const playbookMaxSteps = ref(8);
const playbookRunToEnd = ref(false);
const playbookUseSnapshot = ref(true);
const playbookPlayerDeterministic = ref(false);
const playbookOpponentDeterministic = ref(true);
const playbookRunning = ref(false);
const playbookError = ref(null);
const playbookResult = ref(null);
const playbookProgress = ref({
  running: false,
  completed: 0,
  total: 0,
  fraction: 0,
  status: 'idle',
  error: null,
});
let playbookProgressPollHandle = null;
let playbookProgressPollBusy = false;
const pressureParamsInput = ref({
  three_pt_extra_hex_decay: 0.05,
  shot_pressure_enabled: true,
  shot_pressure_max: 0.5,
  shot_pressure_lambda: 1.0,
  shot_pressure_arc_degrees: 60.0,
  shot_contest_skill_mean: 0.0,
  shot_contest_skill_std: 0.0,
  shot_contest_skill_effect_weight: 0.0,
  base_steal_rate: 0.35,
  steal_perp_decay: 1.5,
  steal_distance_factor: 0.08,
  steal_position_weight_min: 0.3,
  pass_interception_model: 'line',
  pass_passer_pressure_weight: 0.0,
  pass_receiver_pressure_weight: 0.0,
  pass_lob_lane_multiplier: 0.35,
  pass_lob_receiver_distance: 1.0,
  pass_speed: 3.5,
  defender_reaction_time: 0.35,
  defender_speed: 1.25,
  defender_reach_radius: 0.65,
  reaction_softness: 0.55,
  base_passer_risk: 0.06,
  passer_pressure_decay: 1.35,
  base_receiver_risk: 0.35,
  receiver_alignment_min: 0.35,
  receiver_alignment_width: 2.0,
  max_receiver_hazard: 0.85,
  lane_weight: 0.0,
  rebound_winner_distance_weight: 1.0,
  rebound_basket_position_weight: 0.0,
  rebound_winner_temperature: 1.0,
  rebound_skill_std: 0.0,
  rebound_skill_sampling_mode: 'gaussian',
  rebound_skill_high: 1.0,
  rebound_skill_low: -0.25,
  rebound_skill_weight: 0.0,
  rebound_contest_mode: 'global_contest',
  rebound_contest_radius: 1,
  defender_pressure_distance: 1,
  defender_pressure_turnover_chance: 0.05,
  defender_pressure_decay_lambda: 1.0,
});
const pressureParamsUpdating = ref(false);
const pressureParamsError = ref(null);
const pendingPressureSyncKeys = ref(null);
const suppressNextPressurePropsSync = ref(false);
const activePressureUpdateSection = ref(null);
const SHOT_PRESSURE_PARAM_KEYS = [
  'three_pt_extra_hex_decay',
  'shot_pressure_enabled',
  'shot_pressure_max',
  'shot_pressure_lambda',
  'shot_pressure_arc_degrees',
  'shot_contest_skill_mean',
  'shot_contest_skill_std',
  'shot_contest_skill_effect_weight',
];
const DEFENDER_PRESSURE_PARAM_KEYS = [
  'defender_pressure_distance',
  'defender_pressure_turnover_chance',
  'defender_pressure_decay_lambda',
];
const PASS_INTERCEPTION_PARAM_KEYS = [
  'base_steal_rate',
  'steal_perp_decay',
  'steal_distance_factor',
  'steal_position_weight_min',
  'pass_interception_model',
  'pass_passer_pressure_weight',
  'pass_receiver_pressure_weight',
  'pass_lob_lane_multiplier',
  'pass_lob_receiver_distance',
  'pass_speed',
  'defender_reaction_time',
  'defender_speed',
  'defender_reach_radius',
  'reaction_softness',
  'base_passer_risk',
  'passer_pressure_decay',
  'base_receiver_risk',
  'receiver_alignment_min',
  'receiver_alignment_width',
  'max_receiver_hazard',
  'lane_weight',
];
const REBOUND_PARAM_KEYS = [
  'rebound_winner_distance_weight',
  'rebound_basket_position_weight',
  'rebound_winner_temperature',
  'rebound_skill_std',
  'rebound_skill_sampling_mode',
  'rebound_skill_high',
  'rebound_skill_low',
  'rebound_skill_weight',
  'rebound_contest_mode',
  'rebound_contest_radius',
];

const activePassInterceptionModel = computed(() =>
  String(pressureParamsInput.value?.pass_interception_model || 'line').trim().toLowerCase()
);
const envPassUsesReactionModel = computed(() => (
  ['reaction', 'speed', 'speed_based', 'speed-based'].includes(activePassInterceptionModel.value)
));
const envPassUsesLobAwareModel = computed(() => (
  ['lob_aware', 'lob-aware', 'lob'].includes(activePassInterceptionModel.value)
));
const envPassUsesLineModel = computed(() => (
  activePassInterceptionModel.value === 'line' || envPassUsesLobAwareModel.value
));
function normalizeReboundContestModeValue(value) {
  const rawValue = value && typeof value === 'object'
    ? (value.value ?? value.mode ?? value.label)
    : value;
  if (rawValue === 1 || rawValue === '1') return 'local_contest';
  if (rawValue === 0 || rawValue === '0') return 'global_contest';
  const normalized = String(rawValue || 'global_contest')
    .trim()
    .toLowerCase()
    .replace('-', '_')
    .replace(' ', '_');
  if (['local', 'local_contest'].includes(normalized)) return 'local_contest';
  return 'global_contest';
}

function normalizeReboundSkillSamplingModeValue(value) {
  const rawValue = value && typeof value === 'object'
    ? (value.value ?? value.mode ?? value.label)
    : value;
  const normalized = String(rawValue || 'gaussian')
    .trim()
    .toLowerCase()
    .replace('-', '_')
    .replace(' ', '_');
  if (['one_high', 'one_high_per_team', 'specialist', 'specialist_per_team'].includes(normalized)) {
    return 'one_high_per_team';
  }
  return 'gaussian';
}

const activeReboundContestMode = computed(() =>
  normalizeReboundContestModeValue(pressureParamsInput.value?.rebound_contest_mode)
);
const reboundUsesLocalContest = computed(() => activeReboundContestMode.value === 'local_contest');
const activeReboundSkillSamplingMode = computed(() =>
  normalizeReboundSkillSamplingModeValue(pressureParamsInput.value?.rebound_skill_sampling_mode)
);
const reboundUsesOneHighPerTeamSkill = computed(() => activeReboundSkillSamplingMode.value === 'one_high_per_team');

function isPressureSectionUpdating(section) {
  return (
    pressureParamsUpdating.value &&
    activePressureUpdateSection.value === section
  );
}
const PASS_TARGET_STRATEGIES = [
  { value: 'nearest', label: 'Nearest (legacy)' },
  { value: 'best_ev', label: 'Best EV' },
];
const intentIndexMax = computed(() =>
  Math.max(0, Number(props.gameState?.num_intents || 1) - 1)
);
const currentPlayOptions = computed(() => {
  const count = Math.max(0, Number(props.gameState?.num_intents || 0));
  return Array.from({ length: count }, (_, idx) => ({
    value: idx,
    label: formatPlayLabel(idx, props.gameState?.play_name_map),
  }));
});
const intentAgeMax = computed(() =>
  Math.max(0, Number(props.gameState?.intent_commitment_steps || 0))
);
const intentControlsDisabled = computed(() =>
  intentStateUpdating.value ||
  !props.gameState ||
  !props.gameState.enable_intent_learning ||
  props.gameState.done ||
  props.isEvaluating ||
  props.isReplaying ||
  props.isManualStepping
);
const counterfactualSnapshotAvailable = computed(() =>
  Boolean(props.gameState?.counterfactual_snapshot_available)
);
const counterfactualSnapshotStep = computed(() =>
  props.gameState?.counterfactual_snapshot_step ?? null
);
const counterfactualSnapshotShotClock = computed(() =>
  props.gameState?.counterfactual_snapshot_shot_clock ?? null
);
const counterfactualSnapshotBallHolder = computed(() =>
  props.gameState?.counterfactual_snapshot_ball_holder ?? null
);
const counterfactualSnapshotIntentSummary = computed(() => {
  if (!counterfactualSnapshotAvailable.value) return 'None';
  const active = Boolean(props.gameState?.counterfactual_snapshot_intent_active);
  if (!active) return 'Inactive';
  const idx = props.gameState?.counterfactual_snapshot_intent_index ?? 0;
  const age = props.gameState?.counterfactual_snapshot_intent_age ?? 0;
  return `${formatPlayLabel(idx, props.gameState?.play_name_map)}, age=${age}`;
});
const counterfactualSnapshotControlsDisabled = computed(() =>
  counterfactualSnapshotUpdating.value ||
  !props.gameState ||
  props.isEvaluating ||
  props.isReplaying
);
const playbookControlsDisabled = computed(() =>
  playbookRunning.value ||
  !props.gameState ||
  props.isEvaluating
);

const passTargetStrategyValue = computed(() => {
  const val = props.gameState?.pass_target_strategy || 'nearest';
  return String(val).toLowerCase();
});

function percentFromProb(prob) {
  const num = Number(prob ?? 0);
  if (Number.isNaN(num)) return 0;
  return Math.max(0, Math.min(100, Number((num * 100).toFixed(1))));
}

function fillOffenseSkills(targetRef, sourceSkills) {
  const count = props.gameState?.offense_ids?.length || 0;
  const safe = sourceSkills || {};
  targetRef.value = {
    layup: Array.from({ length: count }, (_, idx) => percentFromProb(safe?.layup?.[idx] ?? 0)),
    three_pt: Array.from({ length: count }, (_, idx) => percentFromProb(safe?.three_pt?.[idx] ?? 0)),
    dunk: Array.from({ length: count }, (_, idx) => percentFromProb(safe?.dunk?.[idx] ?? 0)),
  };
}

function fillReboundSkillInputsFromGameState() {
  const liveSkills = props.gameState?.player_rebound_skills || {};
  reboundSkillInputs.value = allPlayerIds.value.map((pid) => {
    const raw = liveSkills?.[String(pid)] ?? liveSkills?.[pid] ?? 0;
    const numeric = Number(raw);
    return Number.isFinite(numeric) ? numeric : 0;
  });
}

watch(() => props.gameState?.offense_shooting_pct_by_player, (skills) => {
  fillOffenseSkills(offenseSkillInputs, skills);
}, { immediate: true, deep: true });

watch(() => props.gameState?.offense_shooting_pct_sampled, (skills) => {
  fillOffenseSkills(
    offenseSkillSampled,
    skills || props.gameState?.offense_shooting_pct_by_player || null
  );
}, { immediate: true, deep: true });

watch(() => props.gameState?.offense_shooting_pct_by_player, (skills) => {
  if (!props.gameState?.offense_shooting_pct_sampled) {
    fillOffenseSkills(offenseSkillSampled, skills);
  }
}, { deep: true });

watch(() => props.gameState?.pass_logit_bias, (val) => {
  if (val === null || val === undefined) return;
  if (!passLogitBiasUpdating.value) {
    const num = Number(val);
    passLogitBiasInput.value = Number.isFinite(num) ? num : 0;
  }
}, { immediate: true });

watch(
  () => [
    props.gameState?.intent_active_current,
    props.gameState?.intent_index_current,
    props.gameState?.intent_age,
    props.gameState?.num_intents,
    props.gameState?.intent_commitment_steps,
  ],
  () => {
    intentStateInput.value = {
      active: Boolean(props.gameState?.intent_active_current),
      intent_index: Math.max(
        0,
        Math.min(intentIndexMax.value, Number(props.gameState?.intent_index_current ?? 0) || 0),
      ),
      intent_age: Math.max(
        0,
        Math.min(intentAgeMax.value, Number(props.gameState?.intent_age ?? 0) || 0),
      ),
    };
  },
  { immediate: true }
);

function syncPressureParamsInputs(state) {
  const src = state || {};
  const reboundRuntime = src.rebound_runtime || {};
  const nextValues = {
    three_pt_extra_hex_decay: Number(src.three_pt_extra_hex_decay ?? 0.05),
    shot_pressure_enabled: Boolean(src.shot_pressure_enabled ?? true),
    shot_pressure_max: Number(src.shot_pressure_max ?? 0.5),
    shot_pressure_lambda: Number(src.shot_pressure_lambda ?? 1.0),
    shot_pressure_arc_degrees: Number(src.shot_pressure_arc_degrees ?? 60.0),
    shot_contest_skill_mean: Number(src.shot_contest_skill_mean ?? 0.0),
    shot_contest_skill_std: Number(src.shot_contest_skill_std ?? 0.0),
    shot_contest_skill_effect_weight: Number(src.shot_contest_skill_effect_weight ?? 0.0),
    base_steal_rate: Number(src.base_steal_rate ?? 0.35),
    steal_perp_decay: Number(src.steal_perp_decay ?? 1.5),
    steal_distance_factor: Number(src.steal_distance_factor ?? 0.08),
    steal_position_weight_min: Number(src.steal_position_weight_min ?? 0.3),
    pass_interception_model: String(src.pass_interception_model || 'line'),
    pass_passer_pressure_weight: Number(src.pass_passer_pressure_weight ?? 0.0),
    pass_receiver_pressure_weight: Number(src.pass_receiver_pressure_weight ?? 0.0),
    pass_lob_lane_multiplier: Number(src.pass_lob_lane_multiplier ?? 0.35),
    pass_lob_receiver_distance: Number(src.pass_lob_receiver_distance ?? 1.0),
    pass_speed: Number(src.pass_speed ?? 3.5),
    defender_reaction_time: Number(src.defender_reaction_time ?? 0.35),
    defender_speed: Number(src.defender_speed ?? 1.25),
    defender_reach_radius: Number(src.defender_reach_radius ?? 0.65),
    reaction_softness: Number(src.reaction_softness ?? 0.55),
    base_passer_risk: Number(src.base_passer_risk ?? 0.06),
    passer_pressure_decay: Number(src.passer_pressure_decay ?? 1.35),
    base_receiver_risk: Number(src.base_receiver_risk ?? 0.35),
    receiver_alignment_min: Number(src.receiver_alignment_min ?? 0.35),
    receiver_alignment_width: Number(src.receiver_alignment_width ?? 2.0),
    max_receiver_hazard: Number(src.max_receiver_hazard ?? 0.85),
    lane_weight: Number(src.lane_weight ?? 0.0),
    rebound_winner_distance_weight: Number(src.rebound_winner_distance_weight ?? reboundRuntime.winner_distance_weight ?? 1.0),
    rebound_basket_position_weight: Number(src.rebound_basket_position_weight ?? reboundRuntime.basket_position_weight ?? 0.0),
    rebound_winner_temperature: Number(src.rebound_winner_temperature ?? reboundRuntime.winner_temperature ?? 1.0),
    rebound_skill_std: Number(src.rebound_skill_std ?? reboundRuntime.skill_std ?? 0.0),
    rebound_skill_sampling_mode: normalizeReboundSkillSamplingModeValue(src.rebound_skill_sampling_mode ?? reboundRuntime.skill_sampling_mode ?? 'gaussian'),
    rebound_skill_high: Number(src.rebound_skill_high ?? reboundRuntime.skill_high ?? 1.0),
    rebound_skill_low: Number(src.rebound_skill_low ?? reboundRuntime.skill_low ?? -0.25),
    rebound_skill_weight: Number(src.rebound_skill_weight ?? reboundRuntime.skill_weight ?? 0.0),
    rebound_contest_mode: normalizeReboundContestModeValue(src.rebound_contest_mode ?? reboundRuntime.contest_mode ?? 'global_contest'),
    rebound_contest_radius: Math.round(Number(src.rebound_contest_radius ?? reboundRuntime.contest_radius ?? 1)),
    defender_pressure_distance: Number(src.defender_pressure_distance ?? 1),
    defender_pressure_turnover_chance: Number(src.defender_pressure_turnover_chance ?? 0.05),
    defender_pressure_decay_lambda: Number(src.defender_pressure_decay_lambda ?? 1.0),
  };
  const scopedKeys = Array.isArray(pendingPressureSyncKeys.value)
    ? pendingPressureSyncKeys.value
    : null;
  if (scopedKeys && scopedKeys.length > 0) {
    const merged = { ...(pressureParamsInput.value || {}) };
    for (const key of scopedKeys) {
      if (Object.prototype.hasOwnProperty.call(nextValues, key)) {
        merged[key] = nextValues[key];
      }
    }
    pressureParamsInput.value = merged;
    pendingPressureSyncKeys.value = null;
    return;
  }
  pressureParamsInput.value = nextValues;
}

watch(
  () => [
    props.gameState?.three_pt_extra_hex_decay,
    props.gameState?.shot_pressure_enabled,
    props.gameState?.shot_pressure_max,
    props.gameState?.shot_pressure_lambda,
    props.gameState?.shot_pressure_arc_degrees,
    props.gameState?.shot_contest_skill_mean,
    props.gameState?.shot_contest_skill_std,
    props.gameState?.shot_contest_skill_effect_weight,
    props.gameState?.base_steal_rate,
    props.gameState?.steal_perp_decay,
    props.gameState?.steal_distance_factor,
    props.gameState?.steal_position_weight_min,
    props.gameState?.pass_interception_model,
    props.gameState?.pass_passer_pressure_weight,
    props.gameState?.pass_receiver_pressure_weight,
    props.gameState?.pass_lob_lane_multiplier,
    props.gameState?.pass_lob_receiver_distance,
    props.gameState?.pass_speed,
    props.gameState?.defender_reaction_time,
    props.gameState?.defender_speed,
    props.gameState?.defender_reach_radius,
    props.gameState?.reaction_softness,
    props.gameState?.base_passer_risk,
    props.gameState?.passer_pressure_decay,
    props.gameState?.base_receiver_risk,
    props.gameState?.receiver_alignment_min,
    props.gameState?.receiver_alignment_width,
    props.gameState?.max_receiver_hazard,
    props.gameState?.lane_weight,
    props.gameState?.rebound_winner_distance_weight,
    props.gameState?.rebound_basket_position_weight,
    props.gameState?.rebound_winner_temperature,
    props.gameState?.rebound_skill_std,
    props.gameState?.rebound_skill_sampling_mode,
    props.gameState?.rebound_skill_high,
    props.gameState?.rebound_skill_low,
    props.gameState?.rebound_skill_weight,
    props.gameState?.rebound_contest_mode,
    props.gameState?.rebound_contest_radius,
    props.gameState?.rebound_runtime?.winner_distance_weight,
    props.gameState?.rebound_runtime?.basket_position_weight,
    props.gameState?.rebound_runtime?.winner_temperature,
    props.gameState?.rebound_runtime?.skill_std,
    props.gameState?.rebound_runtime?.skill_sampling_mode,
    props.gameState?.rebound_runtime?.skill_high,
    props.gameState?.rebound_runtime?.skill_low,
    props.gameState?.rebound_runtime?.skill_weight,
    props.gameState?.rebound_runtime?.contest_mode,
    props.gameState?.rebound_runtime?.contest_radius,
    props.gameState?.defender_pressure_distance,
    props.gameState?.defender_pressure_turnover_chance,
    props.gameState?.defender_pressure_decay_lambda,
  ],
  () => {
    if (suppressNextPressurePropsSync.value) {
      suppressNextPressurePropsSync.value = false;
      return;
    }
    if (pressureParamsUpdating.value && !pendingPressureSyncKeys.value) return;
    syncPressureParamsInputs(props.gameState || {});
  },
  { immediate: true }
);


const PASS_LAB_SQRT3 = Math.sqrt(3);
const passLabPositions = ref([]);
const passLabBallHolder = ref(null);
const passLabParams = ref({});
const passLabInitialized = ref(false);

const PASS_LAB_PARAM_META = {
  pass_speed: {
    symbol: 'v_pass',
    tooltip: 'Pass speed in board hexes per decision step. Higher values reduce pass flight time and give defenders less reaction time.',
  },
  defender_reaction_time: {
    symbol: 't_react',
    tooltip: 'Defender reaction delay before they can move toward the catch point. Higher values make long passes safer.',
  },
  defender_speed: {
    symbol: 'v_d',
    tooltip: 'Defender closing speed after reaction time elapses, measured in board hexes per decision step.',
  },
  defender_reach_radius: {
    symbol: 'r_d',
    tooltip: 'Extra catch-point radius a defender can contest without needing to move into the exact receiver hex.',
  },
  reaction_softness: {
    symbol: 's_react',
    tooltip: 'Sigmoid softness for converting defender reach surplus into receiver-side interception probability.',
  },
  base_passer_risk: {
    symbol: 'b_p',
    tooltip: 'Base noisy-or hazard contributed by a defender pressuring the passer at close range.',
  },
  passer_pressure_decay: {
    symbol: 'lambda_p',
    tooltip: 'Exponential decay rate for passer pressure as defenders move farther from the passer.',
  },
  base_receiver_risk: {
    symbol: 'b_r',
    tooltip: 'Base receiver-side hazard multiplier applied to each defender who can react into the catch window.',
  },
  receiver_alignment_min: {
    symbol: 'a_min',
    tooltip: 'Minimum alignment multiplier for receiver pressure when the defender is not directly in the pass lane.',
  },
  receiver_alignment_width: {
    symbol: 'w_a',
    tooltip: 'Perpendicular-distance width over which receiver alignment fades from direct-lane pressure toward the floor.',
  },
  max_receiver_hazard: {
    symbol: 'h_max',
    tooltip: 'Maximum per-defender receiver-side interception hazard before noisy-or aggregation.',
  },
  lane_weight: {
    symbol: 'w_lane',
    tooltip: 'Weight on the legacy line-interception term inside the speed/reaction model. Zero disables the legacy lane term.',
  },
  base_steal_rate: {
    symbol: 'b_legacy',
    tooltip: 'Legacy line-model base steal contribution before distance, perpendicular, and position modifiers.',
  },
  steal_perp_decay: {
    symbol: 'k_perp',
    tooltip: 'Legacy line-model exponential decay as a defender moves farther perpendicular to the pass line.',
  },
  steal_distance_factor: {
    symbol: 'k_dist',
    tooltip: 'Legacy line-model multiplier for longer passes. Higher values increase turnover risk with pass distance.',
  },
  steal_position_weight_min: {
    symbol: 'w_min',
    tooltip: 'Legacy line-model minimum position weight along the pass path before ramping toward the receiver side.',
  },
  pass_passer_pressure_weight: {
    symbol: 'w_passer',
    tooltip: 'Legacy lob-aware passer-pressure multiplier. Only used by the production lob-aware model.',
  },
  pass_receiver_pressure_weight: {
    symbol: 'w_receiver',
    tooltip: 'Legacy lob-aware receiver-pressure multiplier. Only used by the production lob-aware model.',
  },
  pass_lob_lane_multiplier: {
    symbol: 'm_lob',
    tooltip: 'Legacy lob-aware multiplier applied to line-lane risk for passes to near-basket receivers.',
  },
  pass_lob_receiver_distance: {
    symbol: 'd_lob',
    tooltip: 'Receiver-to-basket distance threshold for treating a pass target as a lob candidate in the legacy lob-aware model.',
  },
};

function passLabParamMeta(key) {
  return PASS_LAB_PARAM_META[key] || { symbol: '', tooltip: '' };
}


function passLabClamp01(value) {
  const numeric = Number(value);
  if (!Number.isFinite(numeric)) return 0;
  return Math.max(0, Math.min(1, numeric));
}

function passLabNumber(value, fallback = 0) {
  const numeric = Number(value);
  return Number.isFinite(numeric) ? numeric : fallback;
}

function passLabPercent(value) {
  return `${(passLabClamp01(value) * 100).toFixed(1)}%`;
}

function normalizePassLabParams(input) {
  return {
    pass_interception_model: String(input?.pass_interception_model || 'reaction'),
    pass_speed: Math.max(0.1, passLabNumber(input?.pass_speed, 3.5)),
    defender_reaction_time: Math.max(0, passLabNumber(input?.defender_reaction_time, 0.35)),
    defender_speed: Math.max(0, passLabNumber(input?.defender_speed, 1.25)),
    defender_reach_radius: Math.max(0, passLabNumber(input?.defender_reach_radius, 0.65)),
    reaction_softness: Math.max(0.05, passLabNumber(input?.reaction_softness, 0.55)),
    base_passer_risk: passLabClamp01(input?.base_passer_risk ?? 0.06),
    passer_pressure_decay: Math.max(0, passLabNumber(input?.passer_pressure_decay, 1.35)),
    base_receiver_risk: passLabClamp01(input?.base_receiver_risk ?? 0.35),
    receiver_alignment_min: passLabClamp01(input?.receiver_alignment_min ?? 0.35),
    receiver_alignment_width: Math.max(0.1, passLabNumber(input?.receiver_alignment_width, 2.0)),
    max_receiver_hazard: passLabClamp01(input?.max_receiver_hazard ?? 0.85),
    lane_weight: passLabClamp01(input?.lane_weight ?? 0.0),
    base_steal_rate: Math.max(0, passLabNumber(input?.base_steal_rate, 0.35)),
    steal_perp_decay: Math.max(0, passLabNumber(input?.steal_perp_decay, 1.5)),
    steal_distance_factor: Math.max(0, passLabNumber(input?.steal_distance_factor, 0.08)),
    steal_position_weight_min: passLabClamp01(input?.steal_position_weight_min ?? 0.3),
    pass_passer_pressure_weight: Math.max(0, passLabNumber(input?.pass_passer_pressure_weight, 0.0)),
    pass_receiver_pressure_weight: Math.max(0, passLabNumber(input?.pass_receiver_pressure_weight, 0.0)),
    pass_lob_lane_multiplier: passLabClamp01(input?.pass_lob_lane_multiplier ?? 0.35),
    pass_lob_receiver_distance: Math.max(0, passLabNumber(input?.pass_lob_receiver_distance, 1.0)),
  };
}

function copyPassLabParamsFromRuntime() {
  passLabParams.value = {
    ...normalizePassLabParams(pressureParamsInput.value || {}),
    pass_interception_model: 'reaction',
  };
}

function passLabModelKey(params = passLabParams.value || {}) {
  return String(params?.pass_interception_model || 'reaction').trim().toLowerCase();
}

function passLabUsesReactionModelValue(params = passLabParams.value || {}) {
  return ['reaction', 'speed', 'speed_based', 'speed-based'].includes(passLabModelKey(params));
}

function passLabUsesLobAwareModelValue(params = passLabParams.value || {}) {
  return ['lob_aware', 'lob-aware', 'lob'].includes(passLabModelKey(params));
}

const passLabUsesReactionModel = computed(() => passLabUsesReactionModelValue(passLabParams.value || {}));
const passLabRuntimeApplyEnabled = computed(() => {
  const model = passLabModelKey(passLabParams.value || {});
  return ['line', 'lob_aware', 'lob-aware', 'lob'].includes(model);
});

function passLabNoisyOr(values) {
  let complementProduct = 1.0;
  for (const value of values || []) {
    complementProduct *= (1.0 - passLabClamp01(value));
  }
  return passLabClamp01(1.0 - complementProduct);
}

function passLabSigmoid(value) {
  const x = passLabNumber(value, 0);
  if (x >= 40) return 1.0;
  if (x <= -40) return 0.0;
  return 1.0 / (1.0 + Math.exp(-x));
}

function passLabAxialToCartesian(q, r) {
  return {
    x: PASS_LAB_SQRT3 * Number(q || 0) + (PASS_LAB_SQRT3 / 2) * Number(r || 0),
    y: 1.5 * Number(r || 0),
  };
}

function passLabHexDistance(a, b) {
  if (!Array.isArray(a) || !Array.isArray(b)) return 0;
  const q1 = Number(a[0] || 0);
  const r1 = Number(a[1] || 0);
  const q2 = Number(b[0] || 0);
  const r2 = Number(b[1] || 0);
  return (Math.abs(q1 - q2) + Math.abs(q1 + r1 - q2 - r2) + Math.abs(r1 - r2)) / 2;
}

function passLabClonePositions(positions) {
  if (!Array.isArray(positions)) return [];
  return positions.map((pos) => Array.isArray(pos) ? [Number(pos[0] || 0), Number(pos[1] || 0)] : [0, 0]);
}

function passLabUniqueIds(values) {
  const ids = [];
  const seen = new Set();
  for (const raw of values || []) {
    const id = Number(raw);
    if (!Number.isFinite(id) || seen.has(id)) continue;
    seen.add(id);
    ids.push(id);
  }
  return ids;
}

function resetPassLabFromGameState(copyParams = true) {
  const gs = props.gameState;
  passLabPositions.value = passLabClonePositions(gs?.positions || []);
  const offenseIds = passLabUniqueIds(gs?.offense_ids || []);
  const fallbackBallHolder = offenseIds.length ? offenseIds[0] : (passLabPositions.value.length ? 0 : null);
  const stateBallHolder = Number(gs?.ball_holder);
  passLabBallHolder.value = Number.isFinite(stateBallHolder) ? stateBallHolder : fallbackBallHolder;
  if (copyParams) copyPassLabParamsFromRuntime();
  passLabInitialized.value = true;
}

const passLabStateShapeKey = computed(() => {
  const gs = props.gameState || {};
  return [
    Array.isArray(gs.positions) ? gs.positions.length : 0,
    Array.isArray(gs.offense_ids) ? gs.offense_ids.join(',') : '',
    Array.isArray(gs.defense_ids) ? gs.defense_ids.join(',') : '',
  ].join('|');
});

watch(
  passLabStateShapeKey,
  () => {
    if (!props.gameState) return;
    if (!passLabInitialized.value || passLabPositions.value.length !== (props.gameState.positions?.length || 0)) {
      resetPassLabFromGameState(true);
    }
  },
  { immediate: true }
);

const passLabPlayerOptions = computed(() => {
  const gs = props.gameState || {};
  const fromTeams = passLabUniqueIds([...(gs.offense_ids || []), ...(gs.defense_ids || [])]);
  if (fromTeams.length) return fromTeams;
  return passLabPositions.value.map((_, idx) => idx);
});

const passLabTeamIds = computed(() => {
  const gs = props.gameState || {};
  const passerId = Number(passLabBallHolder.value);
  const offenseIds = passLabUniqueIds(gs.offense_ids || []);
  const defenseIds = passLabUniqueIds(gs.defense_ids || []);
  if (offenseIds.includes(passerId)) return offenseIds;
  if (defenseIds.includes(passerId)) return defenseIds;
  return passLabPlayerOptions.value;
});

const passLabOpponentIds = computed(() => {
  const gs = props.gameState || {};
  const passerId = Number(passLabBallHolder.value);
  const offenseIds = passLabUniqueIds(gs.offense_ids || []);
  const defenseIds = passLabUniqueIds(gs.defense_ids || []);
  if (offenseIds.includes(passerId)) return defenseIds;
  if (defenseIds.includes(passerId)) return offenseIds;
  return [];
});

const passLabReceiverIds = computed(() => {
  const passerId = Number(passLabBallHolder.value);
  return passLabTeamIds.value.filter((id) => id !== passerId);
});
function passLabPlayerLabel(playerId) {
  const id = Number(playerId);
  const offenseIds = passLabUniqueIds(props.gameState?.offense_ids || []);
  const defenseIds = passLabUniqueIds(props.gameState?.defense_ids || []);
  if (offenseIds.includes(id)) return `O${offenseIds.indexOf(id)} / P${id}`;
  if (defenseIds.includes(id)) return `D${defenseIds.indexOf(id)} / P${id}`;
  return `P${id}`;
}

function calculatePassLabRisk(receiverId) {
  const positions = passLabPositions.value;
  const passerId = Number(passLabBallHolder.value);
  const recvId = Number(receiverId);
  const passerPos = positions?.[passerId];
  const recvPos = positions?.[recvId];
  if (!Array.isArray(passerPos) || !Array.isArray(recvPos)) return null;

  const params = normalizePassLabParams(passLabParams.value || {});
  const passDistance = passLabHexDistance(passerPos, recvPos);
  const dir = passLabAxialToCartesian(recvPos[0] - passerPos[0], recvPos[1] - passerPos[1]);
  const dirNorm = Math.hypot(dir.x, dir.y) || 1;
  const model = passLabModelKey(params);
  const reactionModel = passLabUsesReactionModelValue(params);
  const lobAware = passLabUsesLobAwareModelValue(params);
  const basketPos = Array.isArray(props.gameState?.basket_position) ? props.gameState.basket_position : null;
  const lobCandidate = Boolean(
    lobAware &&
    basketPos &&
    passLabHexDistance(recvPos, basketPos) <= params.pass_lob_receiver_distance
  );
  const laneMultiplier = lobCandidate ? params.pass_lob_lane_multiplier : 1.0;
  const defenderRows = [];
  const passerHazards = [];
  const receiverHazards = [];
  const laneHazards = [];
  const passTime = passDistance / Math.max(0.1, params.pass_speed);

  for (const defenderId of passLabOpponentIds.value) {
    const defenderPos = positions?.[defenderId];
    if (!Array.isArray(defenderPos)) continue;
    if (
      (defenderPos[0] === passerPos[0] && defenderPos[1] === passerPos[1]) ||
      (defenderPos[0] === recvPos[0] && defenderPos[1] === recvPos[1])
    ) {
      continue;
    }

    const rel = passLabAxialToCartesian(defenderPos[0] - passerPos[0], defenderPos[1] - passerPos[1]);
    const dot = rel.x * dir.x + rel.y * dir.y;
    const perpDistance = Math.abs(rel.x * dir.y - rel.y * dir.x) / dirNorm;
    const positionT = dot / (dirNorm * dirNorm);
    const inLaneSegment = dot >= 0.0 && 0.0 < positionT && positionT < 1.0;
    const positionWeight = params.steal_position_weight_min + (1.0 - params.steal_position_weight_min) * positionT;
    const rawLaneContrib = inLaneSegment ? (
      params.base_steal_rate *
      Math.exp(-params.steal_perp_decay * perpDistance) *
      (1.0 + params.steal_distance_factor * passDistance) *
      positionWeight *
      laneMultiplier
    ) : 0.0;
    const laneContrib = passLabClamp01(rawLaneContrib);

    if (reactionModel) {
      const passerDist = passLabHexDistance(passerPos, defenderPos);
      const passerHazard = passLabClamp01(
        params.base_passer_risk * Math.exp(-params.passer_pressure_decay * Math.max(0.0, passerDist - 1.0))
      );
      const catchDist = passLabHexDistance(defenderPos, recvPos);
      const availableTime = Math.max(0.0, passTime - params.defender_reaction_time);
      const reachable = params.defender_speed * availableTime + params.defender_reach_radius;
      const reactionProb = passLabSigmoid((reachable - catchDist) / params.reaction_softness);
      const alignment = inLaneSegment ? (1.0 - passLabClamp01(perpDistance / params.receiver_alignment_width)) : 0.0;
      const alignmentMultiplier = params.receiver_alignment_min + (1.0 - params.receiver_alignment_min) * alignment;
      const receiverHazard = Math.min(
        params.max_receiver_hazard,
        passLabClamp01(params.base_receiver_risk * reactionProb * alignmentMultiplier)
      );
      const laneHazard = passLabClamp01(params.lane_weight * laneContrib);
      const total = passLabNoisyOr([passerHazard, receiverHazard, laneHazard]);
      passerHazards.push(passerHazard);
      receiverHazards.push(receiverHazard);
      laneHazards.push(laneHazard);
      defenderRows.push({
        defenderId,
        total,
        lane: laneHazard,
        passer: passerHazard,
        receiver: receiverHazard,
        perpDistance,
        positionT,
        catchDist,
        reachable,
        reactionProb,
      });
      continue;
    }

    if (dot < 0) continue;
    let passerContrib = 0.0;
    if (lobAware && params.pass_passer_pressure_weight > 0.0) {
      const pRel = passLabAxialToCartesian(defenderPos[0] - passerPos[0], defenderPos[1] - passerPos[1]);
      const pNorm = Math.hypot(pRel.x, pRel.y);
      if (pNorm > 0.0) {
        const alignment = passLabClamp01((pRel.x * dir.x + pRel.y * dir.y) / (pNorm * dirNorm));
        const passerDist = passLabHexDistance(passerPos, defenderPos);
        passerContrib = (
          params.base_steal_rate *
          params.pass_passer_pressure_weight *
          Math.exp(-params.steal_perp_decay * Math.max(0.0, passerDist - 1.0)) *
          (1.0 + params.steal_distance_factor * passDistance) *
          alignment
        );
      }
    }

    let receiverContrib = 0.0;
    if (lobAware && params.pass_receiver_pressure_weight > 0.0) {
      const rRel = passLabAxialToCartesian(defenderPos[0] - recvPos[0], defenderPos[1] - recvPos[1]);
      const rNorm = Math.hypot(rRel.x, rRel.y);
      if (rNorm > 0.0) {
        const alignment = passLabClamp01(-((rRel.x * dir.x + rRel.y * dir.y) / (rNorm * dirNorm)));
        const receiverDist = passLabHexDistance(recvPos, defenderPos);
        receiverContrib = (
          params.base_steal_rate *
          params.pass_receiver_pressure_weight *
          Math.exp(-params.steal_perp_decay * Math.max(0.0, receiverDist - 1.0)) *
          (1.0 + params.steal_distance_factor * passDistance) *
          alignment
        );
      }
    }

    const total = passLabClamp01(laneContrib + passerContrib + receiverContrib);
    defenderRows.push({
      defenderId,
      total,
      lane: passLabClamp01(laneContrib),
      passer: passLabClamp01(passerContrib),
      receiver: passLabClamp01(receiverContrib),
      perpDistance,
      positionT,
    });
  }

  let passerRisk = 0.0;
  let receiverRisk = 0.0;
  let laneRisk = 0.0;
  let turnover = 0.0;
  if (reactionModel) {
    passerRisk = passLabNoisyOr(passerHazards);
    receiverRisk = passLabNoisyOr(receiverHazards);
    laneRisk = passLabNoisyOr(laneHazards);
    turnover = passLabNoisyOr([passerRisk, receiverRisk, laneRisk]);
  } else {
    turnover = passLabNoisyOr(defenderRows.map((row) => row.total));
    laneRisk = turnover;
  }

  const topDefenders = [...defenderRows]
    .sort((a, b) => b.total - a.total)
    .slice(0, 3)
    .filter((row) => row.total > 0.0005)
    .map((row) => `${passLabPlayerLabel(row.defenderId)} ${passLabPercent(row.total)}`)
    .join(', ');

  return {
    receiverId: recvId,
    distance: passDistance,
    passTime: reactionModel ? passTime : null,
    turnover,
    completion: 1.0 - turnover,
    model,
    lobCandidate,
    passerRisk,
    receiverRisk,
    laneRisk,
    topDefenders: topDefenders || 'None',
    defenderRows,
  };
}

const passLabRows = computed(() => {
  return passLabReceiverIds.value
    .map((receiverId) => calculatePassLabRisk(receiverId))
    .filter(Boolean)
    .sort((a, b) => a.receiverId - b.receiverId);
});

const passLabPassProbs = computed(() => {
  const out = {};
  for (const row of passLabRows.value) {
    out[row.receiverId] = row.turnover;
  }
  return out;
});

function getPassLabBoardConfig(activeOverride = null) {
  const active = activeOverride === null ? activeTab.value === 'pass_lab' : Boolean(activeOverride);
  return {
    active,
    positions: passLabClonePositions(passLabPositions.value),
    ballHolder: passLabBallHolder.value,
    passProbs: { ...(passLabPassProbs.value || {}) },
  };
}

function emitPassLabConfig(activeOverride = null) {
  emit('pass-lab-config-changed', getPassLabBoardConfig(activeOverride));
}

function handlePassLabPlacementUpdate(payload) {
  if (!payload || payload.playerId === null || payload.playerId === undefined) return;
  const playerId = Number(payload.playerId);
  if (!Number.isFinite(playerId)) return;
  const next = passLabClonePositions(passLabPositions.value);
  if (!next[playerId]) return;
  next[playerId] = [Number(payload.q || 0), Number(payload.r || 0)];
  passLabPositions.value = next;
  emitPassLabConfig();
}

async function applyPassLabParamsToRuntime() {
  if (!passLabRuntimeApplyEnabled.value) return;
  const params = normalizePassLabParams(passLabParams.value || {});
  pressureParamsInput.value = {
    ...(pressureParamsInput.value || {}),
    base_steal_rate: params.base_steal_rate,
    steal_perp_decay: params.steal_perp_decay,
    steal_distance_factor: params.steal_distance_factor,
    steal_position_weight_min: params.steal_position_weight_min,
    pass_interception_model: params.pass_interception_model,
    pass_passer_pressure_weight: params.pass_passer_pressure_weight,
    pass_receiver_pressure_weight: params.pass_receiver_pressure_weight,
    pass_lob_lane_multiplier: params.pass_lob_lane_multiplier,
    pass_lob_receiver_distance: params.pass_lob_receiver_distance,
  };
  await applyPassInterceptionOverrides();
}


const offenseSkillRows = computed(() => {
  const ids = props.gameState?.offense_ids || [];
  const lay = offenseSkillInputs.value?.layup || [];
  const three = offenseSkillInputs.value?.three_pt || [];
  const dunk = offenseSkillInputs.value?.dunk || [];
  const sampleLay = offenseSkillSampled.value?.layup || [];
  const sampleThree = offenseSkillSampled.value?.three_pt || [];
  const sampleDunk = offenseSkillSampled.value?.dunk || [];
  return ids.map((pid, idx) => ({
    playerId: pid,
    layup: Number(lay[idx] ?? 0),
    threePt: Number(three[idx] ?? 0),
    dunk: Number(dunk[idx] ?? 0),
    sampledLayup: Number(sampleLay[idx] ?? lay[idx] ?? 0),
    sampledThree: Number(sampleThree[idx] ?? three[idx] ?? 0),
    sampledDunk: Number(sampleDunk[idx] ?? dunk[idx] ?? 0),
  }));
});

const sampledShootingSkillRows = computed(() => {
  const liveSkills = props.gameState?.player_shooting_skills;
  if (!liveSkills || typeof liveSkills !== 'object') return [];
  const stableUserIds = Array.isArray(props.gameState?.user_player_ids)
    ? props.gameState.user_player_ids.map(Number)
    : [];
  const stableAiIds = Array.isArray(props.gameState?.ai_player_ids)
    ? props.gameState.ai_player_ids.map(Number)
    : [];
  const userSet = new Set(stableUserIds);
  const aiSet = new Set(stableAiIds);
  const orderedIds = stableUserIds.length || stableAiIds.length
    ? [...stableUserIds, ...stableAiIds]
    : [...allPlayerIds.value].map(Number).sort((a, b) => a - b);

  return orderedIds.flatMap((playerId) => {
    const raw = liveSkills?.[String(playerId)] ?? liveSkills?.[playerId];
    if (!raw || typeof raw !== 'object') return [];
    const layup = Number(raw.layup);
    const threePt = Number(raw.three_pt);
    const dunk = Number(raw.dunk);
    if (![layup, threePt, dunk].some(Number.isFinite)) return [];
    return [{
      playerId,
      team: userSet.has(playerId) ? teamNames.value.player : (aiSet.has(playerId) ? teamNames.value.ai : 'Unknown'),
      teamClass: userSet.has(playerId) ? 'player' : (aiSet.has(playerId) ? 'ai' : 'unknown'),
      layup: Number.isFinite(layup) ? layup : null,
      threePt: Number.isFinite(threePt) ? threePt : null,
      dunk: Number.isFinite(dunk) ? dunk : null,
    }];
  });
});

function formatSampledShootingSkill(value) {
  const numeric = Number(value);
  return Number.isFinite(numeric) ? `${(numeric * 100).toFixed(1)}%` : 'N/A';
}

const sampledReboundSkillRows = computed(() => {
  if (!props.gameState?.player_rebound_skills) return [];
  const liveSkills = props.gameState.player_rebound_skills || {};
  const liveSpecialists = props.gameState.player_rebound_skill_specialists || {};
  const offense = new Set((props.gameState.offense_ids || []).map(Number));
  return allPlayerIds.value.map((pid, idx) => {
    const fallback = liveSkills?.[String(pid)] ?? liveSkills?.[pid] ?? 0;
    const raw = reboundSkillInputs.value?.[idx] ?? fallback;
    const numeric = Number(raw);
    const specialist = Boolean(liveSpecialists?.[String(pid)] ?? liveSpecialists?.[pid] ?? false);
    return {
      playerId: pid,
      team: offense.has(Number(pid)) ? 'Offense' : 'Defense',
      skill: Number.isFinite(numeric) ? numeric : 0,
      specialist,
    };
  });
});

const trainedShotDefenseRows = computed(() => {
  const values = props.gameState?.shot_defense_parameters;
  if (!values) return [];
  const labels = {
    rim_protection_enabled: 'Rim protection enabled',
    rim_protection_beta_alpha: 'Rim sampling Beta alpha',
    rim_protection_beta_beta: 'Rim sampling Beta beta',
    rim_protection_block_distribution_max: 'Sampled block upper bound (sampling only)',
    rim_protection_skill_block_reference: 'Rim skill centering reference',
    rim_protection_block_base: 'Neutral block probability',
    rim_protection_block_effect_weight: 'Block skill effect weight',
    rim_protection_contest_base: 'Neutral rim suppression',
    rim_protection_contest_effect_weight: 'Rim contest effect weight',
    contested_shooting_enabled: 'Contested shooting enabled',
    contested_shooting_skill_mean: 'Contested shooting sampling mean',
    contested_shooting_skill_std: 'Contested shooting sampling standard deviation',
    contested_shooting_effect_weight: 'Contested shooting effect weight',
  };
  return Object.entries(labels).map(([key, label]) => ({
    key, label, value: typeof values[key] === 'boolean' ? (values[key] ? 'Yes' : 'No') : (values[key] ?? 'Unavailable'),
  }));
});

const sampledEpisodeSkillRows = computed(() => {
  const liveSkills = props.gameState?.player_episode_skills;
  if (!liveSkills || typeof liveSkills !== 'object') return [];
  const stableUserIds = Array.isArray(props.gameState?.user_player_ids)
    ? props.gameState.user_player_ids.map(Number)
    : [];
  const stableAiIds = Array.isArray(props.gameState?.ai_player_ids)
    ? props.gameState.ai_player_ids.map(Number)
    : [];
  const userSet = new Set(stableUserIds);
  const aiSet = new Set(stableAiIds);
  const orderedIds = stableUserIds.length || stableAiIds.length
    ? [...stableUserIds, ...stableAiIds]
    : [...allPlayerIds.value].map(Number).sort((a, b) => a - b);
  return orderedIds.flatMap((playerId) => {
    const raw = liveSkills?.[String(playerId)] ?? liveSkills?.[playerId];
    if (!raw || typeof raw !== 'object') return [];
    return [{
      playerId,
      team: userSet.has(playerId) ? teamNames.value.player : (aiSet.has(playerId) ? teamNames.value.ai : 'Unknown'),
      teamClass: userSet.has(playerId) ? 'player' : (aiSet.has(playerId) ? 'ai' : 'unknown'),
      pressure: Number(raw.pressure),
      shotContest: Number(raw.shot_contest),
      steal: Number(raw.steal),
      ballHandling: Number(raw.ball_handling),
      passing: Number(raw.passing),
      rimProtection: Number(raw.rim_protection),
      contestedShooting: Number(raw.contested_shooting),
    }];
  });
});

function formatEpisodeSkill(value) {
  const numeric = Number(value);
  return Number.isFinite(numeric) ? numeric.toFixed(2) : 'N/A';
}

function percentToProb(percent) {
  const num = Number(percent ?? 0);
  if (Number.isNaN(num)) return 0.01;
  const clamped = Math.max(1, Math.min(99, num));
  return clamped / 100;
}

const reboundSkillSampler = ref({
  std: 1.0,
  targetEdge: 0.0,
  tolerance: 0.25,
  maxAttempts: 5000,
});
const reboundSkillSamplerStatus = ref('');
const reboundSkillSamplerError = ref('');
const evalRosterSampling = ref(false);
const evalRosterStatus = ref('');
const evalRosterError = ref('');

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
});
const defaultTemplateConfig = () => ({
  positions: [],
  ballHolder: null,
  templateId: 'new_template',
  weight: 1.0,
  mirrorable: true,
  shotClock: 24,
  jitterByPlayer: {},
  roleByPlayer: {},
});
const playersPerSideForTemplates = computed(() => {
  const raw = Number(props.gameState?.players_per_side ?? props.gameState?.players ?? 3);
  return Number.isFinite(raw) && raw > 0 ? Math.round(raw) : 3;
});

function buildDefaultTemplateLibrary() {
  return {
    version: 1,
    players_per_side: playersPerSideForTemplates.value,
    templates: [],
  };
}

function normalizeTemplateLibraryDraft(library) {
  const source = library && typeof library === 'object' ? library : {};
  const rawTemplates = Array.isArray(source.templates) ? source.templates : [];
  return {
    version: 1,
    players_per_side: playersPerSideForTemplates.value,
    templates: rawTemplates.map((template) => deepCloneJson(template, {})).filter(Boolean),
  };
}

function buildTemplateLibrarySignature(library, source = '', path = '') {
  return JSON.stringify({
    library: normalizeTemplateLibraryDraft(library),
    source: String(source || ''),
    path: String(path || ''),
  });
}

const templateLibraryDraft = ref(buildDefaultTemplateLibrary());
const templateLibraryPathInput = ref('');
const templateLibraryFileInput = ref(null);
const templateLibraryImportedFilename = ref('');
const templateLibraryStatus = ref('');
const templateLibraryError = ref('');
const templateLibraryDirty = ref(false);
const templateLibraryRequestPending = ref(false);
const selectedEditableTemplateId = ref('');
let lastLoadedTemplateLibrarySignature = '';
const templateLibrarySource = computed(() => String(props.gameState?.start_template_library_source || '').trim());
const templateLibrarySessionPath = computed(() => String(props.gameState?.start_template_library_path || '').trim());
const templateLibrarySessionSignature = computed(() =>
  buildTemplateLibrarySignature(
    props.gameState?.start_template_library || null,
    templateLibrarySource.value,
    templateLibrarySessionPath.value,
  )
);

function clearTemplateLibraryFeedback() {
  templateLibraryStatus.value = '';
  templateLibraryError.value = '';
}

function uniqueTemplateId(baseId, excludeId = null) {
  const seed = sanitizeTemplateId(baseId || 'new_template');
  const existing = new Set(
    (templateLibraryDraft.value?.templates || [])
      .map((template) => String(template?.id || '').trim())
      .filter((id) => id && id !== String(excludeId || '').trim())
  );
  if (!existing.has(seed)) return seed;
  let idx = 2;
  while (existing.has(`${seed}_${idx}`)) {
    idx += 1;
  }
  return `${seed}_${idx}`;
}

const editableTemplateOptions = computed(() => {
  const templates = Array.isArray(templateLibraryDraft.value?.templates)
    ? templateLibraryDraft.value.templates
    : [];
  return templates
    .map((template) => {
      const id = String(template?.id || '').trim();
      return id ? { value: id, label: id } : null;
    })
    .filter(Boolean);
});

const selectedEditableTemplateIndex = computed(() => {
  const templates = Array.isArray(templateLibraryDraft.value?.templates)
    ? templateLibraryDraft.value.templates
    : [];
  const wantedId = String(selectedEditableTemplateId.value || '').trim();
  return templates.findIndex((template) => String(template?.id || '').trim() === wantedId);
});

const selectedEditableTemplate = computed(() => {
  const idx = selectedEditableTemplateIndex.value;
  const templates = Array.isArray(templateLibraryDraft.value?.templates)
    ? templateLibraryDraft.value.templates
    : [];
  return idx >= 0 ? templates[idx] || null : null;
});
const editableTemplateThumbnailModels = computed(() => {
  const templates = Array.isArray(templateLibraryDraft.value?.templates)
    ? templateLibraryDraft.value.templates
    : [];
  return templates
    .map((template) => {
      const id = String(template?.id || '').trim();
      if (!id) return null;
      const model = buildStartTemplatePreviewModel(
        template,
        false,
      );
      return model ? { id, label: id, model } : null;
    })
    .filter(Boolean);
});

const hasEditableTemplateLibrary = computed(() => editableTemplateOptions.value.length > 0);
const templateLibraryJsonExport = computed(() => JSON.stringify(templateLibraryDraft.value, null, 2));
const templateLibrarySourceLabel = computed(() => {
  if (templateLibrarySource.value === 'local_file') return 'Local file';
  if (templateLibrarySource.value === 'file_upload') return 'Imported file';
  if (templateLibrarySource.value === 'mlflow_artifact') return 'Run artifact';
  if (templateLibrarySource.value === 'session_editor') return 'Session draft';
  return 'Unsaved draft';
});

const suppressTemplateConfigBackfill = ref(false);

function syncTemplateLibraryDraftFromState() {
  const incomingLibrary = props.gameState?.start_template_library;
  const normalized = normalizeTemplateLibraryDraft(
    incomingLibrary && typeof incomingLibrary === 'object'
      ? incomingLibrary
      : buildDefaultTemplateLibrary()
  );
  templateLibraryDraft.value = normalized;
  if (templateLibrarySource.value === 'file_upload') {
    templateLibraryImportedFilename.value = templateLibrarySessionPath.value || '';
  } else {
    templateLibraryImportedFilename.value = '';
  }
  if (templateLibrarySessionPath.value && templateLibrarySource.value !== 'file_upload') {
    templateLibraryPathInput.value = templateLibrarySessionPath.value;
  } else if (!templateLibraryPathInput.value) {
    templateLibraryPathInput.value = 'configs/start_templates_v1.json';
  }
  const validIds = new Set(
    (normalized.templates || [])
      .map((template) => String(template?.id || '').trim())
      .filter(Boolean)
  );
  if (!validIds.has(selectedEditableTemplateId.value)) {
    selectedEditableTemplateId.value = normalized.templates?.[0]?.id || '';
  }
  templateLibraryDirty.value = false;
  clearTemplateLibraryFeedback();
  lastLoadedTemplateLibrarySignature = templateLibrarySessionSignature.value;
}

watch(
  templateLibrarySessionSignature,
  (nextSignature) => {
    if (!nextSignature || nextSignature === lastLoadedTemplateLibrarySignature) return;
    syncTemplateLibraryDraftFromState();
  },
  { immediate: true }
);

const startTemplateOptions = computed(() => {
  const templates = startTemplateDefinitions.value;
  return templates
    .map((template) => {
      const id = String(template?.id || '').trim();
      return id ? { value: id, label: id } : null;
    })
    .filter(Boolean);
});
const startTemplatesDisabled = computed(() => Boolean(props.gameState?.start_templates_disabled));
const hasLoadedStartTemplates = computed(() => (
  startTemplateOptions.value.length > 0 && !startTemplatesDisabled.value
));
const startTemplateDefinitions = computed(() => (
  Array.isArray(props.gameState?.start_template_library?.templates)
    ? props.gameState.start_template_library.templates
    : []
));
const START_TEMPLATE_SELECTION_STORAGE_KEY = 'basketworld.start_template.selection';
const RANDOM_START_TEMPLATE_TOGGLE_STORAGE_KEY = 'basketworld.start_template.random_on_live_start';
function loadStoredStartTemplateSelection() {
  if (typeof window === 'undefined') {
    return { id: '', mirrored: false };
  }
  try {
    const raw = window.sessionStorage.getItem(START_TEMPLATE_SELECTION_STORAGE_KEY);
    const parsed = raw ? JSON.parse(raw) : {};
    return {
      id: String(parsed?.id || '').trim(),
      mirrored: Boolean(parsed?.mirrored),
    };
  } catch (err) {
    console.warn('[PlayerControls] Failed to load start-template selection', err);
    return { id: '', mirrored: false };
  }
}
function persistStartTemplateSelection() {
  if (typeof window === 'undefined') return;
  try {
    window.sessionStorage.setItem(
      START_TEMPLATE_SELECTION_STORAGE_KEY,
      JSON.stringify({
        id: String(selectedStartTemplateId.value || '').trim(),
        mirrored: Boolean(selectedStartTemplateMirrored.value),
      }),
    );
  } catch (err) {
    console.warn('[PlayerControls] Failed to persist start-template selection', err);
  }
}
function loadStoredRandomStartTemplateToggle() {
  if (typeof window === 'undefined') return false;
  try {
    return window.localStorage.getItem(RANDOM_START_TEMPLATE_TOGGLE_STORAGE_KEY) === 'true';
  } catch (err) {
    console.warn('[PlayerControls] Failed to load random start-template toggle', err);
    return false;
  }
}
function persistRandomStartTemplateToggle() {
  if (typeof window === 'undefined') return;
  try {
    window.localStorage.setItem(
      RANDOM_START_TEMPLATE_TOGGLE_STORAGE_KEY,
      randomStartTemplateForSelfPlay.value ? 'true' : 'false',
    );
  } catch (err) {
    console.warn('[PlayerControls] Failed to persist random start-template toggle', err);
  }
}
const storedStartTemplateSelection = loadStoredStartTemplateSelection();
const selectedStartTemplateDefinition = computed(() => {
  const templates = startTemplateDefinitions.value;
  const wantedId = String(selectedStartTemplateId.value || '').trim();
  return templates.find((template) => String(template?.id || '').trim() === wantedId) || null;
});
const selectedStartTemplateId = ref(storedStartTemplateSelection.id);
const selectedStartTemplateMirrored = ref(storedStartTemplateSelection.mirrored);
const startTemplateActionStatus = ref('');
const startTemplateActionError = ref('');
const randomStartTemplateForSelfPlay = ref(loadStoredRandomStartTemplateToggle());

watch(
  startTemplateOptions,
  (options) => {
    if (!options.length) return;
    const values = new Set(options.map((opt) => opt.value));
    if (!values.has(selectedStartTemplateId.value)) {
      selectedStartTemplateId.value = options[0]?.value || '';
    }
  },
  { immediate: true }
);
watch(
  [selectedStartTemplateId, selectedStartTemplateMirrored],
  persistStartTemplateSelection,
  { immediate: true }
);
watch(
  randomStartTemplateForSelfPlay,
  persistRandomStartTemplateToggle,
  { immediate: true }
);

function clearStartTemplateFeedback() {
  startTemplateActionStatus.value = '';
  startTemplateActionError.value = '';
}

function stableStartTemplateSeed(templateId) {
  const text = String(templateId || '');
  let hash = 2166136261;
  for (let i = 0; i < text.length; i += 1) {
    hash ^= text.charCodeAt(i);
    hash = Math.imul(hash, 16777619);
  }
  return Math.abs(hash >>> 0);
}

function randomStartTemplateSeed() {
  return Math.floor(Math.random() * 2147483647);
}

function previewOffsetToAxial(col, row) {
  const safeCol = Number(col) || 0;
  const safeRow = Number(row) || 0;
  return {
    q: safeCol - ((safeRow - (safeRow & 1)) >> 1),
    r: safeRow,
  };
}

function previewAxialToOffset(q, r) {
  const safeQ = Number(q) || 0;
  const safeR = Number(r) || 0;
  return {
    col: safeQ + ((safeR - (safeR & 1)) >> 1),
    row: safeR,
  };
}

function previewMirrorAnchor(anchor, courtHeight) {
  const [q, r] = Array.isArray(anchor) ? anchor : [0, 0];
  const { col, row } = previewAxialToOffset(q, r);
  const mirroredRow = Math.max(0, Number(courtHeight || 0) - 1 - row);
  const mirrored = previewOffsetToAxial(col, mirroredRow);
  return [mirrored.q, mirrored.r];
}

function clampTemplateAnchorToCourt(anchor, courtWidth, courtHeight) {
  const [q, r] = Array.isArray(anchor) ? anchor : [0, 0];
  const width = Math.max(1, Math.round(Number(courtWidth) || 0));
  const height = Math.max(1, Math.round(Number(courtHeight) || 0));
  const { col, row } = previewAxialToOffset(q, r);
  const clampedCol = Math.max(0, Math.min(width - 1, Math.round(Number(col) || 0)));
  const clampedRow = Math.max(0, Math.min(height - 1, Math.round(Number(row) || 0)));
  const clamped = previewOffsetToAxial(clampedCol, clampedRow);
  return [clamped.q, clamped.r];
}

function previewAxialToCartesian(anchor) {
  const [q, r] = Array.isArray(anchor) ? anchor : [0, 0];
  return {
    x: Math.sqrt(3) * (Number(q) + Number(r) / 2),
    y: 1.5 * Number(r),
  };
}

function buildStartTemplatePreviewModel(template, mirroredInput = false) {
  const courtWidth = Number(props.gameState?.court_width || 0);
  const courtHeight = Number(props.gameState?.court_height || 0);
  if (!template || courtWidth <= 0 || courtHeight <= 0) return null;

  const boardPoints = [];
  for (let row = 0; row < courtHeight; row += 1) {
    for (let col = 0; col < courtWidth; col += 1) {
      const axial = previewOffsetToAxial(col, row);
      boardPoints.push(previewAxialToCartesian([axial.q, axial.r]));
    }
  }
  if (!boardPoints.length) return null;

  const xs = boardPoints.map((point) => point.x);
  const ys = boardPoints.map((point) => point.y);
  const minX = Math.min(...xs);
  const maxX = Math.max(...xs);
  const minY = Math.min(...ys);
  const maxY = Math.max(...ys);

  const viewBox = { width: 360, height: 240 };
  const frame = { x: 18, y: 14, width: 324, height: 212 };
  const rangeX = Math.max(1e-6, maxX - minX);
  const rangeY = Math.max(1e-6, maxY - minY);
  const scale = Math.min(frame.width / rangeX, frame.height / rangeY);
  const usedWidth = rangeX * scale;
  const usedHeight = rangeY * scale;
  const originX = frame.x + (frame.width - usedWidth) / 2 - minX * scale;
  const originY = frame.y + (frame.height - usedHeight) / 2 - minY * scale;

  const mirrored = Boolean(mirroredInput && template?.mirrorable);
  const entries = [];
  for (const teamName of ['offense', 'defense']) {
    const teamEntries = Array.isArray(template?.[teamName]) ? template[teamName] : [];
    teamEntries.forEach((entry, idx) => {
      const anchor = clampTemplateAnchorToCourt(
        Array.isArray(entry?.anchor) ? [...entry.anchor] : [0, 0],
        courtWidth,
        courtHeight,
      );
      const effectiveAnchor = mirrored
        ? previewMirrorAnchor(anchor, courtHeight)
        : anchor;
      const cart = previewAxialToCartesian(effectiveAnchor);
      entries.push({
        team: teamName,
        marker: teamName === 'offense'
          ? (entry?.has_ball ? 'O.' : 'O')
          : 'X',
        x: originX + cart.x * scale,
        y: originY + cart.y * scale,
        role: String(entry?.role || ''),
        key: `${teamName}-${idx}`,
      });
    });
  }

  const court = {
    ...frame,
    backboardX: frame.x + 16,
    hoopX: frame.x + 24,
    hoopY: frame.y + frame.height / 2,
    hoopRadius: 4,
    laneX: frame.x,
    laneY: frame.y + frame.height * 0.28,
    laneWidth: frame.width * 0.21,
    laneHeight: frame.height * 0.44,
    arcLineX: frame.x + frame.width * 0.29,
    arcTopY: frame.y + frame.height * 0.16,
    arcBottomY: frame.y + frame.height * 0.84,
    arcRadius: frame.height * 0.39,
  };

  return {
    templateId: String(template?.id || ''),
    mirrored,
    viewBox,
    court,
    entries,
  };
}

const startTemplatePreviewModel = computed(() => (
  buildStartTemplatePreviewModel(
    selectedStartTemplateDefinition.value,
    selectedStartTemplateMirrored.value,
  )
));

const startTemplateThumbnailModels = computed(() => (
  startTemplateDefinitions.value
    .map((template) => {
      const id = String(template?.id || '').trim();
      if (!id) return null;
      const model = buildStartTemplatePreviewModel(
        template,
        selectedStartTemplateMirrored.value,
      );
      return model ? { id, label: id, model } : null;
    })
    .filter(Boolean)
));

function selectStartTemplate(id) {
  selectedStartTemplateId.value = String(id || '').trim();
  clearStartTemplateFeedback();
}

async function handleApplyStartTemplateToBoard() {
  clearStartTemplateFeedback();
  if (startTemplatesDisabled.value) {
    startTemplateActionError.value = 'Start templates are disabled for multi-possession games.';
    return;
  }
  if (!selectedStartTemplateId.value) return;
  try {
    const res = await applyStartTemplate(
      selectedStartTemplateId.value,
      selectedStartTemplateMirrored.value,
      true,
      stableStartTemplateSeed(selectedStartTemplateId.value),
    );
    if (res?.state) {
      emit('state-updated', res.state);
    }
    startTemplateActionStatus.value = `Loaded ${selectedStartTemplateId.value} onto the current board.`;
  } catch (err) {
    console.error('[PlayerControls] Failed to apply start template to board', err);
    startTemplateActionError.value = err?.message || 'Failed to load template onto board.';
  }
}

function handleStartSelfPlayFromTemplate() {
  clearStartTemplateFeedback();
  if (startTemplatesDisabled.value) {
    startTemplateActionError.value = 'Start templates are disabled for multi-possession games.';
    return;
  }
  if (!selectedStartTemplateId.value) return;
  emit('template-self-play', {
    templateId: selectedStartTemplateId.value,
    mirrored: selectedStartTemplateMirrored.value,
    seed: stableStartTemplateSeed(selectedStartTemplateId.value),
  });
}

function getRandomStartTemplateOptions() {
  if (startTemplatesDisabled.value || !randomStartTemplateForSelfPlay.value) return null;
  const options = startTemplateOptions.value;
  if (!Array.isArray(options) || options.length === 0) return null;
  const selected = options[Math.floor(Math.random() * options.length)];
  const templateId = selected?.value ? String(selected.value) : '';
  if (!templateId) return null;
  return {
    templateId,
    mirrored: null,
    seed: randomStartTemplateSeed(),
  };
}

function getRandomSelfPlayStartTemplateOptions() {
  return getRandomStartTemplateOptions();
}

const evalConfigSafe = computed(() => {
  const base = defaultEvalConfig();
  const incoming = props.evalConfig || {};
  return {
    ...base,
    ...incoming,
    skills: { ...base.skills, ...(incoming.skills || {}) },
    playerSkills: { ...base.playerSkills, ...(incoming.playerSkills || {}) },
    reboundSkillSampling: { ...base.reboundSkillSampling, ...(incoming.reboundSkillSampling || {}) },
    reboundSkills: Array.isArray(incoming.reboundSkills) ? incoming.reboundSkills : base.reboundSkills,
    reboundSkillsPinned: Boolean(incoming.reboundSkillsPinned ?? base.reboundSkillsPinned),
    showReboundSkillsOnBoard: Boolean(incoming.showReboundSkillsOnBoard ?? base.showReboundSkillsOnBoard),
  };
});

watch(
  () => evalConfigSafe.value.reboundSkillSampling,
  (sampling) => {
    const current = reboundSkillSampler.value || {};
    reboundSkillSampler.value = {
      mode: String(sampling?.mode ?? current.mode ?? 'model'),
      std: Number(sampling?.std ?? current.std ?? 1.0),
      targetEdge: Number(sampling?.targetEdge ?? current.targetEdge ?? 0.0),
      tolerance: Number(sampling?.tolerance ?? current.tolerance ?? 0.25),
      maxAttempts: Math.max(1, Math.floor(Number(sampling?.maxAttempts ?? current.maxAttempts ?? 5000))),
    };
  },
  { immediate: true, deep: true },
);

const envOptionalParamsForUi = computed(() =>
  normalizeTrainingParamsForUi({
    ...(props.gameState?.mlflow_env_defaults || {}),
    ...(props.gameState?.env_optional_params || {}),
  })
);
function firstDefinedValue(...values) {
  for (const value of values) {
    if (value !== null && value !== undefined && value !== '') return value;
  }
  return undefined;
}
function formatEvalTemplateNumber(value, digits = 2) {
  const numeric = Number(value);
  return Number.isFinite(numeric) ? numeric.toFixed(digits) : 'N/A';
}
function formatTemplateSourceValue(value) {
  if (value === null || value === undefined || value === '') return undefined;
  if (typeof value === 'string') {
    const trimmed = value.trim();
    return trimmed || undefined;
  }
  if (typeof value === 'object') {
    const templates = Array.isArray(value.templates) ? value.templates : [];
    const templateCount = templates.length;
    const playersPerSide = Number(value.players_per_side);
    const playerLabel = Number.isFinite(playersPerSide) && playersPerSide > 0
      ? ', ' + Math.round(playersPerSide) + '-on-' + Math.round(playersPerSide)
      : '';
    if (templateCount > 0) {
      return 'inline template library (' + templateCount + ' templates' + playerLabel + ')';
    }
    return 'inline template library';
  }
  return String(value);
}
const evalCheckpointTemplateSettings = computed(() => {
  const params = {
    ...(trainingParamsForUi.value || {}),
    ...(envOptionalParamsForUi.value || {}),
  };
  const enabledRaw = firstDefinedValue(
    params.start_template_enabled,
    params['jax/start_template_enabled'],
    params['jax/env/start_template_enabled'],
  );
  const enabled = coerceTrainingBool(enabledRaw, false);
  const prob = firstDefinedValue(params.start_template_prob, enabled ? 1.0 : 0.0);
  const jitter = firstDefinedValue(params.start_template_jitter_scale, enabled ? 1.0 : 0.0);
  const mirror = firstDefinedValue(params.start_template_mirror_prob, 0.0);
  const source = firstDefinedValue(
    params.start_template_library_artifact_path,
    params.start_template_library_path,
    props.gameState?.start_template_library_path,
    formatTemplateSourceValue(params.start_template_library),
    formatTemplateSourceValue(props.gameState?.start_template_library),
    props.gameState?.start_template_library_source,
    hasLoadedStartTemplates.value ? templateLibrarySourceLabel.value : undefined,
  );
  return {
    enabled,
    prob,
    jitter,
    mirror,
    source: source === undefined ? 'N/A' : String(source),
  };
});
const templateConfigSafe = computed(() => {
  const base = defaultTemplateConfig();
  const incoming = props.templateConfig || {};
  return {
    ...base,
    ...incoming,
    jitterByPlayer: { ...base.jitterByPlayer, ...(incoming.jitterByPlayer || {}) },
    roleByPlayer: { ...base.roleByPlayer, ...(incoming.roleByPlayer || {}) },
  };
});

const evalPlacementEditing = computed(() => evalConfigSafe.value.placementEditing && evalConfigSafe.value.mode === 'custom');
const evalModeIsCustom = computed(() => evalConfigSafe.value.mode === 'custom');
const evalOffenseIds = computed(() => props.gameState?.offense_ids || []);
const evalRosterPlayerIds = computed(() => {
  const userIds = Array.isArray(props.gameState?.user_player_ids)
    ? props.gameState.user_player_ids.map(Number)
    : [];
  const aiIds = Array.isArray(props.gameState?.ai_player_ids)
    ? props.gameState.ai_player_ids.map(Number)
    : [];
  if (userIds.length || aiIds.length) return [...userIds, ...aiIds];
  return [...new Set(allPlayerIds.value.map(Number))].sort((a, b) => a - b);
});
const templateOffenseIds = computed(() => props.gameState?.offense_ids || []);
const templateDefenseIds = computed(() => props.gameState?.defense_ids || []);
const ballStartOptions = computed(() => {
  const ids = evalOffenseIds.value || [];
  return Array.isArray(ids) ? [...ids] : [];
});
const templateBallStartOptions = computed(() => {
  const ids = templateOffenseIds.value || [];
  return Array.isArray(ids) ? [...ids] : [];
});
const templateCopyStatus = ref('');

function sanitizeTemplateId(raw) {
  const text = String(raw ?? '').trim().toLowerCase();
  if (!text) return 'new_template';
  const cleaned = text.replace(/[^a-z0-9_ -]/g, '').replace(/\s+/g, '_').replace(/-+/g, '_');
  return cleaned || 'new_template';
}

function emitTemplateConfigUpdate(patch = {}) {
  const base = templateConfigSafe.value;
  const next = {
    ...base,
    ...(patch || {}),
    jitterByPlayer: {
      ...base.jitterByPlayer,
      ...(patch.jitterByPlayer || {}),
    },
    roleByPlayer: {
      ...base.roleByPlayer,
      ...(patch.roleByPlayer || {}),
    },
  };
  emit('template-config-changed', next);
}

function seedTemplateConfigFromGameState() {
  if (!props.gameState) return;
  const positions = (props.gameState.positions || []).map((pos) => [pos[0], pos[1]]);
  const jitterByPlayer = {};
  const roleByPlayer = {};
  const offenseIds = Array.isArray(props.gameState.offense_ids) ? props.gameState.offense_ids : [];
  const defenseIds = Array.isArray(props.gameState.defense_ids) ? props.gameState.defense_ids : [];
  const ballHolder = props.gameState.ball_holder ?? templateConfigSafe.value.ballHolder ?? null;

  offenseIds.forEach((pid) => {
    jitterByPlayer[pid] = Number(
      templateConfigSafe.value.jitterByPlayer?.[pid]
      ?? templateConfigSafe.value.jitterByPlayer?.[String(pid)]
      ?? (Number(pid) === Number(ballHolder) ? 0 : 1)
    );
    roleByPlayer[pid] = String(
      templateConfigSafe.value.roleByPlayer?.[pid]
      ?? templateConfigSafe.value.roleByPlayer?.[String(pid)]
      ?? (Number(pid) === Number(ballHolder) ? 'ball_handler' : '')
    );
  });
  defenseIds.forEach((pid) => {
    jitterByPlayer[pid] = Number(
      templateConfigSafe.value.jitterByPlayer?.[pid]
      ?? templateConfigSafe.value.jitterByPlayer?.[String(pid)]
      ?? 1
    );
    roleByPlayer[pid] = String(
      templateConfigSafe.value.roleByPlayer?.[pid]
      ?? templateConfigSafe.value.roleByPlayer?.[String(pid)]
      ?? ''
    );
  });

  emitTemplateConfigUpdate({
    positions,
    ballHolder,
    shotClock: Number(props.gameState.shot_clock ?? templateConfigSafe.value.shotClock ?? 24),
    jitterByPlayer,
    roleByPlayer,
  });
}

function setTemplateBallHolder(val) {
  const num = val === null || val === '' ? null : Number(val);
  if (num !== null && !templateBallStartOptions.value.includes(num)) return;
  const nextRoles = {};
  for (const pid of templateBallStartOptions.value) {
    const currentRole = String(
      templateConfigSafe.value.roleByPlayer?.[pid]
      ?? templateConfigSafe.value.roleByPlayer?.[String(pid)]
      ?? ''
    );
    nextRoles[pid] = Number(pid) === Number(num)
      ? 'ball_handler'
      : (currentRole === 'ball_handler' ? '' : currentRole);
  }
  emitTemplateConfigUpdate({
    ballHolder: num,
    roleByPlayer: nextRoles,
  });
}

function updateTemplatePlayerJitter(playerId, value) {
  const num = Math.max(0, Number(value) || 0);
  emitTemplateConfigUpdate({
    jitterByPlayer: {
      [playerId]: num,
    },
  });
}

function updateTemplatePlayerRole(playerId, value) {
  emitTemplateConfigUpdate({
    roleByPlayer: {
      [playerId]: String(value ?? ''),
    },
  });
}

function updateTemplatePlayerAnchor(playerId, axisIndex, value) {
  const positions = Array.isArray(templateConfigSafe.value.positions)
    ? [...templateConfigSafe.value.positions]
    : [];
  const current = Array.isArray(positions[playerId]) ? [...positions[playerId]] : [0, 0];
  current[axisIndex] = Math.round(Number(value) || 0);
  positions[playerId] = clampTemplateAnchorToCourt(
    current,
    props.gameState?.court_width,
    props.gameState?.court_height,
  );
  emitTemplateConfigUpdate({ positions });
}

function setTemplateId(value) {
  emitTemplateConfigUpdate({ templateId: sanitizeTemplateId(value) });
}

const templatePlayerRows = computed(() => {
  const positions = Array.isArray(templateConfigSafe.value.positions) ? templateConfigSafe.value.positions : [];
  const rows = [];
  const buildRows = (ids, teamLabel) => {
    (ids || []).forEach((pid, entryIndex) => {
      const pos = Array.isArray(positions[pid]) ? positions[pid] : [null, null];
      rows.push({
        playerId: pid,
        teamLabel,
        entryIndex,
        q: pos[0],
        r: pos[1],
        jitter: Number(
          templateConfigSafe.value.jitterByPlayer?.[pid]
          ?? templateConfigSafe.value.jitterByPlayer?.[String(pid)]
          ?? (teamLabel === 'Offense' && Number(pid) === Number(templateConfigSafe.value.ballHolder) ? 0 : 1)
        ),
        role: String(
          templateConfigSafe.value.roleByPlayer?.[pid]
          ?? templateConfigSafe.value.roleByPlayer?.[String(pid)]
          ?? ''
        ),
      });
    });
  };
  buildRows(templateOffenseIds.value, 'Offense');
  buildRows(templateDefenseIds.value, 'Defense');
  return rows;
});

function buildTemplateExportEntries(playerIds) {
  const positions = Array.isArray(templateConfigSafe.value.positions) ? templateConfigSafe.value.positions : [];
  return (playerIds || []).map((pid) => {
    const pos = clampTemplateAnchorToCourt(
      Array.isArray(positions[pid]) ? positions[pid] : [0, 0],
      props.gameState?.court_width,
      props.gameState?.court_height,
    );
    const entry = {
      anchor: [Number(pos[0]) || 0, Number(pos[1]) || 0],
      jitter_radius: Math.max(
        0,
        Number(
          templateConfigSafe.value.jitterByPlayer?.[pid]
          ?? templateConfigSafe.value.jitterByPlayer?.[String(pid)]
          ?? (Number(pid) === Number(templateConfigSafe.value.ballHolder) ? 0 : 1)
        ) || 0
      ),
    };
    const role = String(
      templateConfigSafe.value.roleByPlayer?.[pid]
      ?? templateConfigSafe.value.roleByPlayer?.[String(pid)]
      ?? ''
    ).trim();
    if (role) entry.role = role;
    if (Number(pid) === Number(templateConfigSafe.value.ballHolder)) {
      entry.has_ball = true;
    }
    return entry;
  });
}

const templateExportObject = computed(() => {
  const offenseIds = templateOffenseIds.value || [];
  const defenseIds = templateDefenseIds.value || [];
  const obj = {
    id: sanitizeTemplateId(templateConfigSafe.value.templateId),
    weight: Number(templateConfigSafe.value.weight ?? 1.0) || 1.0,
    mirrorable: Boolean(templateConfigSafe.value.mirrorable),
    shot_clock: Math.max(1, Number(templateConfigSafe.value.shotClock ?? 24) || 24),
    offense: buildTemplateExportEntries(offenseIds),
    defense: buildTemplateExportEntries(defenseIds),
  };
  return obj;
});

function loadTemplateIntoAuthoringConfig(template) {
  if (!template) return;
  const positions = deepCloneJson(props.gameState?.positions, []);
  const offenseIds = templateOffenseIds.value || [];
  const defenseIds = templateDefenseIds.value || [];
  const jitterByPlayer = {};
  const roleByPlayer = {};
  let ballHolder = null;

  template.offense?.forEach((entry, idx) => {
    const pid = offenseIds[idx];
    if (pid === undefined) return;
    positions[pid] = clampTemplateAnchorToCourt(
      [Number(entry?.anchor?.[0]) || 0, Number(entry?.anchor?.[1]) || 0],
      props.gameState?.court_width,
      props.gameState?.court_height,
    );
    jitterByPlayer[pid] = Math.max(0, Number(entry?.jitter_radius ?? 0) || 0);
    roleByPlayer[pid] = String(entry?.role || '');
    if (entry?.has_ball) {
      ballHolder = Number(pid);
    }
  });
  template.defense?.forEach((entry, idx) => {
    const pid = defenseIds[idx];
    if (pid === undefined) return;
    positions[pid] = clampTemplateAnchorToCourt(
      [Number(entry?.anchor?.[0]) || 0, Number(entry?.anchor?.[1]) || 0],
      props.gameState?.court_width,
      props.gameState?.court_height,
    );
    jitterByPlayer[pid] = Math.max(0, Number(entry?.jitter_radius ?? 0) || 0);
    roleByPlayer[pid] = String(entry?.role || '');
  });

  suppressTemplateConfigBackfill.value = true;
  emitTemplateConfigUpdate({
    positions,
    ballHolder,
    templateId: String(template?.id || 'new_template'),
    weight: Number(template?.weight ?? 1.0) || 1.0,
    mirrorable: Boolean(template?.mirrorable),
    shotClock: Math.max(1, Number(template?.shot_clock ?? 24) || 24),
    jitterByPlayer,
    roleByPlayer,
  });
  nextTick(() => {
    suppressTemplateConfigBackfill.value = false;
  });
}

function replaceSelectedDraftTemplate(nextTemplate, { markDirty = true } = {}) {
  if (!nextTemplate || selectedEditableTemplateIndex.value < 0) return;
  const normalized = deepCloneJson(nextTemplate, {});
  if (!normalized || typeof normalized !== 'object') return;
  const nextTemplates = Array.isArray(templateLibraryDraft.value?.templates)
    ? [...templateLibraryDraft.value.templates]
    : [];
  nextTemplates.splice(selectedEditableTemplateIndex.value, 1, normalized);
  templateLibraryDraft.value = {
    ...normalizeTemplateLibraryDraft(templateLibraryDraft.value),
    templates: nextTemplates,
  };
  const nextId = String(normalized.id || '').trim();
  if (nextId) {
    selectedEditableTemplateId.value = nextId;
  }
  if (markDirty) {
    templateLibraryDirty.value = true;
  }
}

watch(
  selectedEditableTemplateId,
  () => {
    if (!selectedEditableTemplate.value) return;
    loadTemplateIntoAuthoringConfig(selectedEditableTemplate.value);
  }
);

watch(
  templateExportObject,
  (nextTemplate) => {
    if (suppressTemplateConfigBackfill.value) return;
    if (selectedEditableTemplateIndex.value < 0) return;
    const selectedId = String(selectedEditableTemplateId.value || '').trim();
    const authoringId = String(sanitizeTemplateId(templateConfigSafe.value.templateId) || '').trim();
    if (selectedId && authoringId && selectedId !== authoringId) return;
    replaceSelectedDraftTemplate(nextTemplate, { markDirty: true });
  },
  { deep: true }
);

function yamlScalar(value) {
  if (typeof value === 'number') return String(value);
  if (typeof value === 'boolean') return value ? 'true' : 'false';
  return JSON.stringify(String(value ?? ''));
}

function formatTemplateYaml(obj) {
  const lines = [];
  lines.push(`id: ${yamlScalar(obj.id)}`);
  lines.push(`weight: ${obj.weight}`);
  lines.push(`mirrorable: ${obj.mirrorable ? 'true' : 'false'}`);
  lines.push(`shot_clock: ${obj.shot_clock}`);
  for (const teamName of ['offense', 'defense']) {
    lines.push(`${teamName}:`);
    for (const entry of obj[teamName]) {
      lines.push('  -');
      lines.push(`    anchor: [${entry.anchor[0]}, ${entry.anchor[1]}]`);
      lines.push(`    jitter_radius: ${entry.jitter_radius}`);
      if (entry.role) {
        lines.push(`    role: ${yamlScalar(entry.role)}`);
      }
      if (entry.has_ball) {
        lines.push('    has_ball: true');
      }
    }
  }
  return lines.join('\n');
}

function formatTemplateLibraryYaml(library) {
  const normalized = normalizeTemplateLibraryDraft(library);
  const lines = [];
  lines.push(`version: ${Number(normalized.version || 1)}`);
  lines.push(`players_per_side: ${Number(normalized.players_per_side || playersPerSideForTemplates.value)}`);
  lines.push('templates:');
  for (const template of normalized.templates || []) {
    const block = formatTemplateYaml(template).split('\n');
    lines.push('  -');
    block.forEach((line, idx) => {
      if (idx === 0) {
        lines.push(`    ${line}`);
      } else {
        lines.push(`    ${line}`);
      }
    });
  }
  return lines.join('\n');
}

function getTemplateLibrarySerializedPayload(filenameHint = '') {
  const filename = String(filenameHint || '').trim().toLowerCase();
  const library = normalizeTemplateLibraryDraft(templateLibraryDraft.value);
  const useYaml = filename.endsWith('.yaml') || filename.endsWith('.yml');
  return {
    contents: useYaml
      ? formatTemplateLibraryYaml(library)
      : JSON.stringify(library, null, 2),
    mimeType: useYaml ? 'text/yaml;charset=utf-8' : 'application/json;charset=utf-8',
    extension: useYaml ? (filename.endsWith('.yml') ? '.yml' : '.yaml') : '.json',
  };
}

const templateJsonExport = computed(() => JSON.stringify(templateExportObject.value, null, 2));
const templateYamlExport = computed(() => formatTemplateYaml(templateExportObject.value));

async function copyTemplateExport(format) {
  const text = format === 'json' ? templateJsonExport.value : templateYamlExport.value;
  try {
    if (navigator?.clipboard?.writeText) {
      await navigator.clipboard.writeText(text);
    } else {
      throw new Error('Clipboard API unavailable');
    }
    templateCopyStatus.value = `${String(format).toUpperCase()} copied`;
  } catch (err) {
    console.error('[PlayerControls] Failed to copy template export', err);
    templateCopyStatus.value = 'Copy failed';
  }
  window.setTimeout(() => {
    if (templateCopyStatus.value === `${String(format).toUpperCase()} copied` || templateCopyStatus.value === 'Copy failed') {
      templateCopyStatus.value = '';
    }
  }, 2000);
}

async function copyTemplateLibraryJson() {
  try {
    if (navigator?.clipboard?.writeText) {
      await navigator.clipboard.writeText(templateLibraryJsonExport.value);
    } else {
      throw new Error('Clipboard API unavailable');
    }
    templateCopyStatus.value = 'LIB copied';
  } catch (err) {
    console.error('[PlayerControls] Failed to copy template library export', err);
    templateCopyStatus.value = 'Copy failed';
  }
  window.setTimeout(() => {
    if (templateCopyStatus.value === 'LIB copied' || templateCopyStatus.value === 'Copy failed') {
      templateCopyStatus.value = '';
    }
  }, 2000);
}

function addTemplateFromCurrentBoard() {
  const nextTemplate = deepCloneJson(templateExportObject.value, {});
  nextTemplate.id = uniqueTemplateId(nextTemplate.id || 'new_template');
  const nextTemplates = Array.isArray(templateLibraryDraft.value?.templates)
    ? [...templateLibraryDraft.value.templates, nextTemplate]
    : [nextTemplate];
  templateLibraryDraft.value = {
    ...normalizeTemplateLibraryDraft(templateLibraryDraft.value),
    templates: nextTemplates,
  };
  selectedEditableTemplateId.value = nextTemplate.id;
  templateLibraryDirty.value = true;
  clearTemplateLibraryFeedback();
  templateLibraryStatus.value = `Added ${nextTemplate.id} from current board.`;
}

function duplicateSelectedTemplate() {
  const current = selectedEditableTemplate.value;
  if (!current) return;
  const copyTemplate = deepCloneJson(current, {});
  copyTemplate.id = uniqueTemplateId(`${current.id}_copy`);
  const nextTemplates = Array.isArray(templateLibraryDraft.value?.templates)
    ? [...templateLibraryDraft.value.templates, copyTemplate]
    : [copyTemplate];
  templateLibraryDraft.value = {
    ...normalizeTemplateLibraryDraft(templateLibraryDraft.value),
    templates: nextTemplates,
  };
  selectedEditableTemplateId.value = copyTemplate.id;
  templateLibraryDirty.value = true;
  clearTemplateLibraryFeedback();
  templateLibraryStatus.value = `Duplicated ${current.id} to ${copyTemplate.id}.`;
}

function deleteSelectedTemplate() {
  const current = selectedEditableTemplate.value;
  if (!current) return;
  const nextTemplates = (templateLibraryDraft.value?.templates || []).filter(
    (template) => String(template?.id || '').trim() !== String(current.id || '').trim()
  );
  templateLibraryDraft.value = {
    ...normalizeTemplateLibraryDraft(templateLibraryDraft.value),
    templates: nextTemplates,
  };
  selectedEditableTemplateId.value = nextTemplates[0]?.id || '';
  templateLibraryDirty.value = true;
  clearTemplateLibraryFeedback();
  templateLibraryStatus.value = `Deleted ${current.id}.`;
  if (selectedEditableTemplateId.value) {
    nextTick(() => {
      if (selectedEditableTemplate.value) {
        loadTemplateIntoAuthoringConfig(selectedEditableTemplate.value);
      }
    });
  }
}

async function handleLoadTemplateLibraryFile() {
  clearTemplateLibraryFeedback();
  const path = String(templateLibraryPathInput.value || '').trim();
  if (!path) {
    templateLibraryError.value = 'Provide a YAML or JSON template library path.';
    return;
  }
  templateLibraryRequestPending.value = true;
  try {
    const res = await loadStartTemplateLibrary(path);
    if (res?.state) {
      emit('state-updated', res.state);
    }
    templateLibraryDraft.value = normalizeTemplateLibraryDraft(res?.library || buildDefaultTemplateLibrary());
    templateLibraryPathInput.value = String(res?.path || path);
    selectedEditableTemplateId.value = templateLibraryDraft.value.templates?.[0]?.id || '';
    templateLibraryDirty.value = false;
    lastLoadedTemplateLibrarySignature = buildTemplateLibrarySignature(
      templateLibraryDraft.value,
      'local_file',
      templateLibraryPathInput.value,
    );
    templateLibraryStatus.value = `Loaded ${templateLibraryDraft.value.templates.length} templates from ${templateLibraryPathInput.value}.`;
    if (selectedEditableTemplate.value) {
      loadTemplateIntoAuthoringConfig(selectedEditableTemplate.value);
    }
  } catch (err) {
    console.error('[PlayerControls] Failed to load template library', err);
    templateLibraryError.value = err?.message || 'Failed to load template library.';
  } finally {
    templateLibraryRequestPending.value = false;
  }
}

function triggerTemplateLibraryChooser() {
  clearTemplateLibraryFeedback();
  templateLibraryFileInput.value?.click?.();
}

async function handleTemplateLibraryFileChosen(event) {
  clearTemplateLibraryFeedback();
  const file = event?.target?.files?.[0] || null;
  if (!file) return;
  templateLibraryRequestPending.value = true;
  try {
    const contents = await file.text();
    const res = await importStartTemplateLibrary(file.name, contents);
    if (res?.state) {
      emit('state-updated', res.state);
    }
    templateLibraryDraft.value = normalizeTemplateLibraryDraft(res?.library || buildDefaultTemplateLibrary());
    templateLibraryImportedFilename.value = String(res?.path || file.name || '');
    selectedEditableTemplateId.value = templateLibraryDraft.value.templates?.[0]?.id || '';
    templateLibraryDirty.value = false;
    lastLoadedTemplateLibrarySignature = buildTemplateLibrarySignature(
      templateLibraryDraft.value,
      res?.source || 'file_upload',
      templateLibraryImportedFilename.value,
    );
    templateLibraryStatus.value = `Imported ${templateLibraryDraft.value.templates.length} templates from ${file.name}.`;
    if (selectedEditableTemplate.value) {
      loadTemplateIntoAuthoringConfig(selectedEditableTemplate.value);
    }
  } catch (err) {
    console.error('[PlayerControls] Failed to import template library file', err);
    templateLibraryError.value = err?.message || 'Failed to import template library.';
  } finally {
    if (event?.target) {
      event.target.value = '';
    }
    templateLibraryRequestPending.value = false;
  }
}

async function handlePushTemplateLibraryDraft() {
  clearTemplateLibraryFeedback();
  templateLibraryRequestPending.value = true;
  try {
    const res = await setStartTemplateLibrary(
      templateLibraryDraft.value,
      'session_editor',
      templateLibraryPathInput.value || null,
    );
    if (res?.state) {
      emit('state-updated', res.state);
    }
    templateLibraryDraft.value = normalizeTemplateLibraryDraft(res?.library || templateLibraryDraft.value);
    templateLibraryDirty.value = false;
    lastLoadedTemplateLibrarySignature = buildTemplateLibrarySignature(
      templateLibraryDraft.value,
      res?.source || 'session_editor',
      res?.path || templateLibraryPathInput.value,
    );
    templateLibraryStatus.value = 'Draft pushed into the active session library.';
  } catch (err) {
    console.error('[PlayerControls] Failed to push template library draft', err);
    templateLibraryError.value = err?.message || 'Failed to update session template library.';
  } finally {
    templateLibraryRequestPending.value = false;
  }
}

async function handleSaveTemplateLibraryFile() {
  clearTemplateLibraryFeedback();
  const path = String(templateLibraryPathInput.value || '').trim();
  if (!path) {
    templateLibraryError.value = 'Provide a file path before saving.';
    return;
  }
  templateLibraryRequestPending.value = true;
  try {
    const res = await saveStartTemplateLibrary(path, templateLibraryDraft.value);
    if (res?.state) {
      emit('state-updated', res.state);
    }
    templateLibraryDraft.value = normalizeTemplateLibraryDraft(res?.library || templateLibraryDraft.value);
    templateLibraryPathInput.value = String(res?.path || path);
    templateLibraryDirty.value = false;
    lastLoadedTemplateLibrarySignature = buildTemplateLibrarySignature(
      templateLibraryDraft.value,
      res?.source || 'local_file',
      templateLibraryPathInput.value,
    );
    templateLibraryStatus.value = `Saved template library to ${templateLibraryPathInput.value}.`;
  } catch (err) {
    console.error('[PlayerControls] Failed to save template library', err);
    templateLibraryError.value = err?.message || 'Failed to save template library.';
  } finally {
    templateLibraryRequestPending.value = false;
  }
}

function handleReloadTemplateLibraryDraft() {
  syncTemplateLibraryDraftFromState();
  templateLibraryStatus.value = 'Reloaded the current session template library.';
}

function downloadTemplateLibraryFile(downloadName = '') {
  clearTemplateLibraryFeedback();
  try {
    const filename = String(
      downloadName
      || templateLibraryPathInput.value
      || templateLibraryImportedFilename.value
      || ''
    ).trim() || 'start_templates_library.json';
    const suggestedName = /\.(ya?ml|json)$/i.test(filename)
      ? filename.split('/').pop()
      : `${filename}.json`;
    const payload = getTemplateLibrarySerializedPayload(suggestedName);
    const blob = new Blob([payload.contents], { type: payload.mimeType });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = suggestedName;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    URL.revokeObjectURL(url);
    templateLibraryStatus.value = `Downloaded ${suggestedName}.`;
  } catch (err) {
    console.error('[PlayerControls] Failed to download template library', err);
    templateLibraryError.value = 'Failed to download template library.';
  }
}

async function handleSaveTemplateLibraryChooser() {
  clearTemplateLibraryFeedback();
  try {
    const validated = await setStartTemplateLibrary(
      templateLibraryDraft.value,
      'session_editor',
      templateLibraryPathInput.value || null,
    );
    if (validated?.state) {
      emit('state-updated', validated.state);
    }
    templateLibraryDraft.value = normalizeTemplateLibraryDraft(validated?.library || templateLibraryDraft.value);
    templateLibraryDirty.value = false;

    const preferredName = String(
      templateLibraryImportedFilename.value
      || templateLibraryPathInput.value
      || 'start_templates_library.json'
    ).trim().split('/').pop() || 'start_templates_library.json';

    if (typeof window !== 'undefined' && typeof window.showSaveFilePicker === 'function') {
      const picker = await window.showSaveFilePicker({
        suggestedName: preferredName,
        types: [
          {
            description: 'Template libraries',
            accept: {
              'application/json': ['.json'],
              'text/yaml': ['.yaml', '.yml'],
            },
          },
        ],
      });
      const payload = getTemplateLibrarySerializedPayload(picker?.name || preferredName);
      const writable = await picker.createWritable();
      await writable.write(payload.contents);
      await writable.close();
      templateLibraryStatus.value = `Saved template library to ${picker?.name || preferredName}.`;
      return;
    }

    downloadTemplateLibraryFile(preferredName);
    templateLibraryStatus.value = `Browser save dialog unavailable; downloaded ${preferredName} instead.`;
  } catch (err) {
    if (err?.name === 'AbortError') {
      templateLibraryStatus.value = 'Save cancelled.';
      return;
    }
    console.error('[PlayerControls] Failed to save template library with chooser', err);
    templateLibraryError.value = err?.message || 'Failed to save template library.';
  }
}

const evalEpisodesInput = ref(props.evalNumEpisodes || 100);
watch(() => props.evalNumEpisodes, (val) => {
  const safe = Number.isFinite(val) ? Number(val) : 100;
  evalEpisodesInput.value = safe;
});

const evalProgressSafe = computed(() => {
  const incoming = props.evalProgress && typeof props.evalProgress === 'object'
    ? props.evalProgress
    : {};
  const total = Math.max(0, Number(incoming.total || evalEpisodesInput.value || 0));
  const rawCompleted = Math.max(0, Number(incoming.completed || 0));
  const completed = total > 0 ? Math.min(total, rawCompleted) : rawCompleted;
  const fraction = total > 0
    ? Math.max(0, Math.min(1, Number.isFinite(Number(incoming.fraction)) ? Number(incoming.fraction) : (completed / total)))
    : 0;
  return {
    running: Boolean(incoming.running),
    completed,
    total,
    fraction,
    status: String(incoming.status || 'idle'),
    error: incoming.error || null,
  };
});

const evalProgressPercent = computed(() => `${(evalProgressSafe.value.fraction * 100).toFixed(1)}%`);

const playbookProgressSafe = computed(() => {
  const incoming = playbookProgress.value && typeof playbookProgress.value === 'object'
    ? playbookProgress.value
    : {};
  const total = Math.max(0, Number(incoming.total || 0));
  const rawCompleted = Math.max(0, Number(incoming.completed || 0));
  const completed = total > 0 ? Math.min(total, rawCompleted) : rawCompleted;
  const fraction = total > 0
    ? Math.max(0, Math.min(1, Number.isFinite(Number(incoming.fraction)) ? Number(incoming.fraction) : (completed / total)))
    : 0;
  return {
    running: Boolean(incoming.running),
    completed,
    total,
    fraction,
    status: String(incoming.status || 'idle'),
    error: incoming.error || null,
  };
});

const playbookProgressPercent = computed(() => `${(playbookProgressSafe.value.fraction * 100).toFixed(1)}%`);

function updateEvalEpisodes(val) {
  const safe = Math.max(1, Number(val) || 1);
  evalEpisodesInput.value = safe;
}

function normalizeEvalRosterProfiles(rawProfiles, { probabilities = true } = {}) {
  const profiles = rawProfiles && typeof rawProfiles === 'object' ? rawProfiles : {};
  const normalized = {};
  for (const playerId of evalRosterPlayerIds.value) {
    const raw = profiles[String(playerId)] ?? profiles[playerId];
    if (!raw || typeof raw !== 'object') {
      throw new Error(`Roster skills are missing Player ${playerId}.`);
    }
    const shootingValue = (key) => {
      const numeric = Number(raw[key]);
      if (!Number.isFinite(numeric)) throw new Error(`Player ${playerId} has no ${key} skill.`);
      return probabilities ? percentFromProb(numeric) : numeric;
    };
    const rawValue = (key) => {
      const numeric = Number(raw[key]);
      if (!Number.isFinite(numeric)) throw new Error(`Player ${playerId} has no ${key} skill.`);
      return numeric;
    };
    normalized[String(playerId)] = {
      layup: shootingValue('layup'),
      three_pt: shootingValue('three_pt'),
      dunk: shootingValue('dunk'),
      rebound: rawValue('rebound'),
      pressure: rawValue('pressure'),
      shot_contest: rawValue('shot_contest'),
      steal: rawValue('steal'),
      ball_handling: rawValue('ball_handling'),
      passing: rawValue('passing'),
      ...(raw.rim_protection !== undefined ? { rim_protection: rawValue('rim_protection') } : {}),
      ...(raw.contested_shooting !== undefined ? { contested_shooting: rawValue('contested_shooting') } : {}),
    };
  }
  return normalized;
}

function currentEvalRosterProfiles() {
  const shooting = props.gameState?.player_shooting_skills || {};
  const rebounds = props.gameState?.player_rebound_skills || {};
  const episodeSkills = props.gameState?.player_episode_skills || {};
  const combined = {};
  for (const playerId of evalRosterPlayerIds.value) {
    const shot = shooting[String(playerId)] ?? shooting[playerId];
    const episode = episodeSkills[String(playerId)] ?? episodeSkills[playerId];
    const rebound = rebounds[String(playerId)] ?? rebounds[playerId];
    combined[String(playerId)] = {
      ...(shot || {}),
      ...(episode || {}),
      rebound,
    };
  }
  return normalizeEvalRosterProfiles(combined, { probabilities: true });
}

function copyCurrentEvalRoster() {
  evalRosterError.value = '';
  try {
    const playerSkills = currentEvalRosterProfiles();
    emitEvalConfigUpdate({
      mode: 'custom',
      playerSkillsPinned: true,
      playerSkills,
      playerSkillsSource: 'current',
      randomizeOffensePermutation: false,
    });
    evalRosterStatus.value = `Current ${evalRosterPlayerIds.value.length}-player roster captured and frozen.`;
  } catch (err) {
    evalRosterError.value = err?.message || 'Current player skills are unavailable.';
  }
}

async function generateEvalRoster() {
  evalRosterSampling.value = true;
  evalRosterError.value = '';
  evalRosterStatus.value = '';
  try {
    const response = await sampleEvalPlayerSkills();
    const playerSkills = normalizeEvalRosterProfiles(response?.player_skills || {}, {
      probabilities: true,
    });
    emitEvalConfigUpdate({
      mode: 'custom',
      playerSkillsPinned: true,
      playerSkills,
      playerSkillsSource: 'random',
      randomizeOffensePermutation: false,
    });
    evalRosterStatus.value = `New ${evalRosterPlayerIds.value.length}-player roster sampled and frozen.`;
  } catch (err) {
    evalRosterError.value = err?.message || 'Failed to sample a new roster.';
  } finally {
    evalRosterSampling.value = false;
  }
}

function setEvalPlayerSkillsPinned(value) {
  const pinned = Boolean(value);
  if (pinned && Object.keys(evalConfigSafe.value.playerSkills || {}).length === 0) {
    copyCurrentEvalRoster();
    return;
  }
  emitEvalConfigUpdate({
    mode: 'custom',
    playerSkillsPinned: pinned,
  });
  evalRosterStatus.value = pinned
    ? 'Pinned roster enabled.'
    : 'Roster skills will be resampled on episode reset.';
}

function updateEvalPlayerSkill(playerId, skillName, value) {
  const numeric = Number(value);
  if (!Number.isFinite(numeric)) return;
  const profiles = deepCloneJson(evalConfigSafe.value.playerSkills || {}, {}) || {};
  const key = String(playerId);
  profiles[key] = {
    ...(profiles[key] || profiles[playerId] || {}),
    [skillName]: numeric,
  };
  emitEvalConfigUpdate({
    mode: 'custom',
    playerSkillsPinned: true,
    playerSkills: profiles,
    playerSkillsSource: 'manual',
  });
  evalRosterStatus.value = 'Pinned roster edited manually.';
}

function emitEvalConfigUpdate(patch = {}) {
  const base = evalConfigSafe.value;
  const next = {
    ...base,
    ...(patch || {}),
    skills: {
      ...base.skills,
      ...(patch.skills || {}),
    },
    playerSkills: {
      ...base.playerSkills,
      ...(patch.playerSkills || {}),
    },
  };
  if (next.mode !== 'custom') {
    next.placementEditing = false;
  }
  emit('eval-config-changed', next);
}

function seedEvalConfigFromGameState(copySkills = true) {
  if (!props.gameState) return;
  const positions = (props.gameState.positions || []).map((pos) => [pos[0], pos[1]]);
  const offenseCount = props.gameState.offense_ids?.length || 0;
  const bhDefault = evalOffenseIds.value.length ? evalOffenseIds.value[0] : null;
  const sourceSkills =
    props.gameState.offense_shooting_pct_sampled ||
    props.gameState.offense_shooting_pct_by_player ||
    null;
  const skills = copySkills ? { layup: [], three_pt: [], dunk: [] } : (evalConfigSafe.value.skills || {});
  const liveReboundSkills = props.gameState.player_rebound_skills || {};
  const totalPlayers = allPlayerIds.value.length;
  const reboundSkills = Array.from({ length: totalPlayers }, (_, idx) => {
    const pid = allPlayerIds.value[idx];
    const value = liveReboundSkills?.[String(pid)] ?? liveReboundSkills?.[pid] ?? 0;
    const numeric = Number(value);
    return Number.isFinite(numeric) ? numeric : 0;
  });
  const existingReboundSkills = Array.isArray(evalConfigSafe.value.reboundSkills)
    ? evalConfigSafe.value.reboundSkills
    : [];
  const preservePinnedReboundSkills = Boolean(evalConfigSafe.value.reboundSkillsPinned);
  if (copySkills && sourceSkills) {
    skills.layup = Array.from({ length: offenseCount }, (_, idx) => percentFromProb(sourceSkills?.layup?.[idx]));
    skills.three_pt = Array.from({ length: offenseCount }, (_, idx) => percentFromProb(sourceSkills?.three_pt?.[idx]));
    skills.dunk = Array.from({ length: offenseCount }, (_, idx) => percentFromProb(sourceSkills?.dunk?.[idx]));
  }
  const nextBallHolder = (bhDefault !== null && evalOffenseIds.value.includes(props.gameState.ball_holder))
    ? props.gameState.ball_holder
    : bhDefault;

  const patch = {
    positions,
    ballHolder: nextBallHolder,
    mode: evalConfigSafe.value.mode,
    skills: copySkills ? skills : (evalConfigSafe.value.skills || skills),
    reboundSkills: preservePinnedReboundSkills && existingReboundSkills.length
      ? existingReboundSkills
      : reboundSkills,
    reboundSkillsPinned: preservePinnedReboundSkills,
  };
  emitEvalConfigUpdate(patch);
}

function toggleEvalPlacement(val) {
  if (val && (!evalConfigSafe.value.positions || evalConfigSafe.value.positions.length === 0)) {
    seedEvalConfigFromGameState(false);
  }
  emitEvalConfigUpdate({ placementEditing: val, mode: 'custom' });
  emit('active-tab-changed', 'eval');
}

function setEvalBallHolder(val) {
  const num = val === null || val === '' ? null : Number(val);
  if (num !== null && !evalOffenseIds.value.includes(num)) return;
  emitEvalConfigUpdate({ ballHolder: num });
}

function setEvalShootingMode(mode) {
  if (mode === 'fixed') {
    // If no skills are populated yet, seed from game state for convenience
    const skills = evalConfigSafe.value.skills || {};
    const hasSkills =
      (skills.layup && skills.layup.length > 0) ||
      (skills.three_pt && skills.three_pt.length > 0) ||
      (skills.dunk && skills.dunk.length > 0);
    if (!hasSkills) {
      seedEvalConfigFromGameState(true);
    }
  }
  emitEvalConfigUpdate({ shootingMode: mode, mode: 'custom' });
}

function setEvalRandomizePermutation(val) {
  emitEvalConfigUpdate({ randomizeOffensePermutation: !!val });
}

function setEvalIntentSelectionMode(mode) {
  const normalized = ['learned_sample', 'best_intent', 'uniform_random'].includes(String(mode))
    ? String(mode)
    : 'learned_sample';
  emitEvalConfigUpdate({ intentSelectionMode: normalized });
}

function setEvalStartTemplateMode(mode) {
  const normalized = ['checkpoint', 'enabled', 'disabled'].includes(String(mode))
    ? String(mode)
    : 'checkpoint';
  emitEvalConfigUpdate({ startTemplateMode: normalized });
}

function setEvalStartTemplateNumber(key, value, { min = 0, max = 1 } = {}) {
  const numeric = Number(value);
  const safe = Number.isFinite(numeric) ? Math.max(min, Math.min(max, numeric)) : min;
  emitEvalConfigUpdate({ [key]: safe });
}

function updateEvalSkill(idx, key, value) {
  const offenseCount = props.gameState?.offense_ids?.length || 0;
  const base = evalConfigSafe.value.skills || {};
  const nextSkills = {
    ...base,
    [key]: Array.from({ length: offenseCount }, (_, i) => {
      if (i === idx) {
        return Number(value) || 0;
      }
      return base[key]?.[i] ?? 0;
    }),
  };
  emitEvalConfigUpdate({ skills: nextSkills });
}

function updateEvalReboundSkill(idx, value) {
  const totalPlayers = allPlayerIds.value.length;
  const base = Array.isArray(evalConfigSafe.value.reboundSkills) ? evalConfigSafe.value.reboundSkills : [];
  const nextSkills = Array.from({ length: totalPlayers }, (_, i) => {
    if (i === idx) {
      const numeric = Number(value);
      return Number.isFinite(numeric) ? numeric : 0;
    }
    const numeric = Number(base[i] ?? 0);
    return Number.isFinite(numeric) ? numeric : 0;
  });
  emitEvalConfigUpdate({ reboundSkills: nextSkills, reboundSkillsPinned: true });
}

function copySampledReboundSkillsFromGameState() {
  const liveReboundSkills = props.gameState?.player_rebound_skills || {};
  const nextSkills = allPlayerIds.value.map((pid) => {
    const value = liveReboundSkills?.[String(pid)] ?? liveReboundSkills?.[pid] ?? 0;
    const numeric = Number(value);
    return Number.isFinite(numeric) ? numeric : 0;
  });
  emitEvalConfigUpdate({ reboundSkills: nextSkills, reboundSkillsPinned: true, mode: 'custom' });
}

function normalizedReboundSkillSamplingPatch(patch = {}) {
  const base = evalConfigSafe.value?.reboundSkillSampling || {};
  const current = reboundSkillSampler.value || {};
  return {
    mode: String(patch.mode ?? base.mode ?? current.mode ?? 'model'),
    std: Number(patch.std ?? current.std ?? base.std ?? 1.0),
    targetEdge: Number(patch.targetEdge ?? current.targetEdge ?? base.targetEdge ?? 0.0),
    tolerance: Number(patch.tolerance ?? current.tolerance ?? base.tolerance ?? 0.25),
    maxAttempts: Math.max(1, Math.floor(Number(patch.maxAttempts ?? current.maxAttempts ?? base.maxAttempts ?? 5000))),
  };
}

function updateReboundSkillSampler(key, value) {
  const numeric = Number(value);
  const current = reboundSkillSampler.value || {};
  let safe = Number.isFinite(numeric) ? numeric : Number(current[key] ?? 0);
  if (key === 'std') safe = Math.max(0, safe);
  if (key === 'tolerance') safe = Math.max(0, safe);
  if (key === 'maxAttempts') safe = Math.max(1, Math.floor(safe));
  const next = normalizedReboundSkillSamplingPatch({ [key]: safe });
  reboundSkillSampler.value = next;
  emitEvalConfigUpdate({ reboundSkillSampling: next });
}

function setEvalReboundSkillSamplingMode(mode) {
  const normalized = mode === 'constrained_gaussian' ? 'constrained_gaussian' : 'model';
  const next = normalizedReboundSkillSamplingPatch({ mode: normalized });
  reboundSkillSampler.value = next;
  emitEvalConfigUpdate({ reboundSkillSampling: next });
}

function gaussianRandom() {
  let u = 0;
  let v = 0;
  while (u === 0) u = Math.random();
  while (v === 0) v = Math.random();
  return Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
}

function reboundTeamSkillEdge(skills) {
  const offense = new Set((props.gameState?.offense_ids || []).map(Number));
  const defense = new Set((props.gameState?.defense_ids || []).map(Number));
  let offenseSum = 0;
  let defenseSum = 0;
  for (let idx = 0; idx < allPlayerIds.value.length; idx += 1) {
    const pid = Number(allPlayerIds.value[idx]);
    const value = Number(skills[idx] ?? 0);
    const safe = Number.isFinite(value) ? value : 0;
    if (offense.has(pid)) offenseSum += safe;
    else if (defense.has(pid)) defenseSum += safe;
  }
  return { offenseSum, defenseSum, edge: offenseSum - defenseSum };
}

function sampleReboundSkillsForTeamEdge() {
  const totalPlayers = allPlayerIds.value.length;
  if (!totalPlayers) {
    return { ok: false, error: 'No players available.', status: '' };
  }

  const cfg = reboundSkillSampler.value || {};
  const std = Number(cfg.std);
  const targetEdge = Number(cfg.targetEdge);
  const tolerance = Number(cfg.tolerance);
  const maxAttempts = Math.max(1, Math.floor(Number(cfg.maxAttempts) || 1));
  if (!Number.isFinite(std) || std <= 0) {
    return { ok: false, error: 'Sample std must be > 0.', status: '' };
  }
  if (!Number.isFinite(targetEdge) || !Number.isFinite(tolerance) || tolerance < 0) {
    return { ok: false, error: 'Target edge and tolerance must be finite numbers.', status: '' };
  }

  let best = null;
  for (let attempt = 1; attempt <= maxAttempts; attempt += 1) {
    const skills = Array.from({ length: totalPlayers }, () => gaussianRandom() * std);
    const sums = reboundTeamSkillEdge(skills);
    const error = Math.abs(sums.edge - targetEdge);
    if (!best || error < best.error) {
      best = { skills, sums, attempt, error };
    }
    if (error <= tolerance) {
      return {
        ok: true,
        skills: skills.map((value) => Number(value.toFixed(3))),
        status: `Accepted attempt ${attempt}: edge=${sums.edge.toFixed(3)} (O ${sums.offenseSum.toFixed(3)} / D ${sums.defenseSum.toFixed(3)})`,
        error: '',
      };
    }
  }

  return {
    ok: false,
    error: `No draw landed within tolerance after ${maxAttempts} attempts; current skills were not changed.`,
    status: best
      ? `Closest edge=${best.sums.edge.toFixed(3)} (target ${targetEdge.toFixed(3)}, error ${best.error.toFixed(3)})`
      : '',
  };
}

function sampleEvalReboundSkillsByTeamEdge() {
  const result = sampleReboundSkillsForTeamEdge();
  reboundSkillSamplerError.value = result.error || '';
  reboundSkillSamplerStatus.value = result.status || '';
  if (!result.ok) return;
  emitEvalConfigUpdate({ reboundSkills: result.skills, reboundSkillsPinned: true, mode: 'custom' });
}

function sampleCurrentReboundSkillInputsByTeamEdge() {
  const result = sampleReboundSkillsForTeamEdge();
  reboundSkillSamplerError.value = result.error || '';
  reboundSkillSamplerStatus.value = result.status || '';
  if (!result.ok) return;
  reboundSkillInputs.value = result.skills;
  reboundSkillError.value = null;
}

function setEvalShowReboundSkillsOnBoard(value) {
  emitEvalConfigUpdate({ showReboundSkillsOnBoard: Boolean(value) });
}

function handleEvalRunClick() {
  const reboundSkillSampling = normalizedReboundSkillSamplingPatch();
  emit('eval-run', {
    numEpisodes: evalEpisodesInput.value,
    config: {
      ...evalConfigSafe.value,
      reboundSkillSampling,
      envOverrides: _buildPressureSubsetPayload(REBOUND_PARAM_KEYS),
    },
  });
}

function handleEvalModeChange(mode) {
  if (mode === 'custom') {
    if (!evalPlacementEditing.value) {
      toggleEvalPlacement(true);
    }
    if (!evalConfigSafe.value.positions || evalConfigSafe.value.positions.length === 0) {
      seedEvalConfigFromGameState(true);
    }
    const hasPinnedRoster = Object.keys(evalConfigSafe.value.playerSkills || {}).length > 0;
    if (hasPinnedRoster) {
      emitEvalConfigUpdate({ mode: 'custom', playerSkillsPinned: true });
    } else {
      copyCurrentEvalRoster();
      if (evalRosterError.value) emitEvalConfigUpdate({ mode: 'custom' });
    }
    activeTab.value = 'eval';
  } else {
    emitEvalConfigUpdate({ mode: 'default', placementEditing: false });
    if (activeTab.value === 'eval') {
      activeTab.value = 'rewards';
    }
  }
  emit('active-tab-changed', activeTab.value);
}

const evalOffenseSkillRows = computed(() => {
  const ids = props.gameState?.offense_ids || [];
  const skills = evalConfigSafe.value.skills || {};
  const lay = skills.layup || [];
  const three = skills.three_pt || [];
  const dunk = skills.dunk || [];
  return ids.map((pid, idx) => ({
    playerId: pid,
    layup: Number(lay[idx] ?? 0),
    threePt: Number(three[idx] ?? 0),
    dunk: Number(dunk[idx] ?? 0),
}));
});

const evalPlayerSkillRows = computed(() => {
  const profiles = evalConfigSafe.value.playerSkills || {};
  const userIds = new Set(
    (Array.isArray(props.gameState?.user_player_ids) ? props.gameState.user_player_ids : [])
      .map(Number),
  );
  const aiIds = new Set(
    (Array.isArray(props.gameState?.ai_player_ids) ? props.gameState.ai_player_ids : [])
      .map(Number),
  );
  return evalRosterPlayerIds.value.map((playerId) => {
    const raw = profiles[String(playerId)] ?? profiles[playerId] ?? {};
    const numberOrZero = (key) => {
      const numeric = Number(raw[key]);
      return Number.isFinite(numeric) ? numeric : 0;
    };
    return {
      playerId,
      team: userIds.has(Number(playerId)) ? teamNames.value.player : (aiIds.has(Number(playerId)) ? teamNames.value.ai : 'Unknown'),
      teamClass: userIds.has(Number(playerId)) ? 'player' : (aiIds.has(Number(playerId)) ? 'ai' : 'unknown'),
      layup: numberOrZero('layup'),
      threePt: numberOrZero('three_pt'),
      dunk: numberOrZero('dunk'),
      rebound: numberOrZero('rebound'),
      pressure: numberOrZero('pressure'),
      shotContest: numberOrZero('shot_contest'),
      steal: numberOrZero('steal'),
      ballHandling: numberOrZero('ball_handling'),
      passing: numberOrZero('passing'),
      rimProtection: Number(raw.rim_protection),
      contestedShooting: Number(raw.contested_shooting),
    };
  });
});

const evalReboundSkillRows = computed(() => {
  const reboundSkills = Array.isArray(evalConfigSafe.value.reboundSkills) ? evalConfigSafe.value.reboundSkills : [];
  const offense = new Set((props.gameState?.offense_ids || []).map(Number));
  return allPlayerIds.value.map((pid, idx) => {
    const numeric = Number(reboundSkills[idx] ?? 0);
    return {
      playerId: pid,
      team: offense.has(Number(pid)) ? 'Offense' : 'Defense',
      skill: Number.isFinite(numeric) ? numeric : 0,
    };
  });
});

async function applyOffenseSkillOverrides() {
  if (!props.gameState) return;
  skillsUpdating.value = true;
  skillsError.value = null;
  try {
    const payload = {
      skills: {
        layup: (offenseSkillInputs.value?.layup || []).map(percentToProb),
        three_pt: (offenseSkillInputs.value?.three_pt || []).map(percentToProb),
        dunk: (offenseSkillInputs.value?.dunk || []).map(percentToProb),
      },
    };
    const res = await setOffenseSkills(payload);
    if (res?.status === 'success' && res.state) {
      emit('state-updated', res.state);
    } else {
      throw new Error(res?.detail || 'Failed to update skills');
    }
  } catch (err) {
    console.error('[PlayerControls] Failed to update offense skills', err);
    skillsError.value = err?.message || 'Failed to update skills';
  } finally {
    skillsUpdating.value = false;
  }
}

async function resetOffenseSkillsToSampled() {
  if (!props.gameState) return;
  skillsUpdating.value = true;
  skillsError.value = null;
  try {
    const res = await setOffenseSkills({ reset_to_sampled: true });
    if (res?.status === 'success' && res.state) {
      emit('state-updated', res.state);
    } else {
      throw new Error(res?.detail || 'Failed to reset skills');
    }
  } catch (err) {
    console.error('[PlayerControls] Failed to reset offense skills', err);
    skillsError.value = err?.message || 'Failed to reset skills';
  } finally {
    skillsUpdating.value = false;
  }
}

async function handlePassTargetStrategyChange(event) {
  if (!props.gameState) return;
  const value = String(event?.target?.value || '').toLowerCase();
  if (!value || value === passTargetStrategyValue.value) return;
  passStrategyUpdating.value = true;
  passStrategyError.value = null;
  try {
    const res = await setPassTargetStrategy(value);
    if (res?.status === 'success' && res.state) {
      emit('state-updated', res.state);
    } else {
      throw new Error(res?.detail || 'Failed to update pass target strategy');
    }
  } catch (err) {
    console.error('[PlayerControls] Failed to update pass target strategy', err);
    passStrategyError.value = err?.message || 'Failed to update pass target strategy';
  } finally {
    passStrategyUpdating.value = false;
  }
}

function normalizePassLogitBias(value) {
  const num = Number(value);
  return Number.isFinite(num) ? num : 0.0;
}

async function applyPassLogitBiasOverride() {
  if (!props.gameState) return;
  passLogitBiasUpdating.value = true;
  passLogitBiasError.value = null;
  try {
    const bias = normalizePassLogitBias(passLogitBiasInput.value);
    const res = await setPassLogitBias(bias);
    if (res?.status === 'success' && res.state) {
      emit('state-updated', res.state);
    } else {
      throw new Error(res?.detail || 'Failed to update pass logit bias');
    }
  } catch (err) {
    console.error('[PlayerControls] Failed to update pass logit bias', err);
    passLogitBiasError.value = err?.message || 'Failed to update pass logit bias';
  } finally {
    passLogitBiasUpdating.value = false;
  }
}

async function resetPassLogitBiasDefault() {
  if (!props.gameState) return;
  passLogitBiasInput.value = passLogitBiasDefault;
  await applyPassLogitBiasOverride();
}

function normalizeIntentStatePayload(source = {}) {
  return {
    active: Boolean(source.active),
    intent_index: Math.max(
      0,
      Math.min(intentIndexMax.value, Number(source.intent_index) || 0),
    ),
    intent_age: Math.max(
      0,
      Math.min(intentAgeMax.value, Number(source.intent_age) || 0),
    ),
  };
}

async function commitIntentState(payload) {
  if (!props.gameState || intentControlsDisabled.value) return;
  intentStateUpdating.value = true;
  intentStateError.value = null;
  try {
    const normalizedPayload = normalizeIntentStatePayload(payload);
    const res = await setIntentState(normalizedPayload);
    if (res?.status === 'success' && res.state) {
      emit('state-updated', res.state);
    } else {
      throw new Error(res?.detail || 'Failed to update intent state');
    }
  } catch (err) {
    console.error('[PlayerControls] Failed to update intent state', err);
    intentStateError.value = err?.message || 'Failed to update intent state';
  } finally {
    intentStateUpdating.value = false;
  }
}

async function applyIntentStateOverride() {
  await commitIntentState(intentStateInput.value);
}

async function activateIntentPreference(item) {
  if (!props.gameState || intentControlsDisabled.value) return;
  const intentIndex = Number(item?.intent_index);
  if (!Number.isFinite(intentIndex)) return;
  const payload = normalizeIntentStatePayload({
    active: true,
    intent_index: intentIndex,
    intent_age: 0,
  });
  intentStateInput.value = payload;
  await commitIntentState(payload);
}

function resetIntentStateInputs() {
  intentStateInput.value = {
    active: Boolean(props.gameState?.intent_active_current),
    intent_index: Math.max(
      0,
      Math.min(intentIndexMax.value, Number(props.gameState?.intent_index_current ?? 0) || 0),
    ),
    intent_age: Math.max(
      0,
      Math.min(intentAgeMax.value, Number(props.gameState?.intent_age ?? 0) || 0),
    ),
  };
  intentStateError.value = null;
}

async function handleCaptureCounterfactualSnapshot() {
  if (!props.gameState || counterfactualSnapshotControlsDisabled.value) return;
  counterfactualSnapshotUpdating.value = true;
  counterfactualSnapshotError.value = null;
  try {
    const res = await captureCounterfactualSnapshot();
    if (res?.status === 'success' && res.state) {
      emit('state-updated', res.state);
    } else {
      throw new Error(res?.detail || 'Failed to capture snapshot');
    }
  } catch (err) {
    console.error('[PlayerControls] Failed to capture counterfactual snapshot', err);
    counterfactualSnapshotError.value = err?.message || 'Failed to capture snapshot';
  } finally {
    counterfactualSnapshotUpdating.value = false;
  }
}

async function handleRestoreCounterfactualSnapshot() {
  if (!props.gameState || counterfactualSnapshotControlsDisabled.value) return;
  counterfactualSnapshotUpdating.value = true;
  counterfactualSnapshotError.value = null;
  try {
    const res = await restoreCounterfactualSnapshot();
    if (res?.status === 'success' && res.state) {
      emit('state-updated', res.state);
    } else {
      throw new Error(res?.detail || 'Failed to restore snapshot');
    }
  } catch (err) {
    console.error('[PlayerControls] Failed to restore counterfactual snapshot', err);
    counterfactualSnapshotError.value = err?.message || 'Failed to restore snapshot';
  } finally {
    counterfactualSnapshotUpdating.value = false;
  }
}

async function handleReplayCounterfactualSnapshot() {
  if (
    !props.gameState ||
    counterfactualSnapshotControlsDisabled.value ||
    !counterfactualSnapshotAvailable.value ||
    props.gameState.done
  ) {
    return;
  }
  counterfactualSnapshotUpdating.value = true;
  counterfactualSnapshotError.value = null;
  try {
    const res = await replayCounterfactualSnapshot({
      player_deterministic: true,
      opponent_deterministic: true,
    });
    if (res?.status === 'success' && Array.isArray(res.states) && res.states.length > 0) {
      emit('counterfactual-replay-loaded', res);
    } else {
      throw new Error(res?.detail || 'Failed to replay from current branch state');
    }
  } catch (err) {
    console.error('[PlayerControls] Failed to replay counterfactual snapshot', err);
    counterfactualSnapshotError.value = err?.message || 'Failed to replay current state';
  } finally {
    counterfactualSnapshotUpdating.value = false;
  }
}

function currentReboundSkillInputValues() {
  const totalPlayers = allPlayerIds.value.length;
  return Array.from({ length: totalPlayers }, (_, idx) => {
    const numeric = Number(reboundSkillInputs.value?.[idx] ?? 0);
    return Number.isFinite(numeric) ? numeric : 0;
  });
}

function resetReboundSkillInputsToCurrent() {
  fillReboundSkillInputsFromGameState();
  reboundSkillError.value = null;
}

async function applyReboundSkillOverrides() {
  if (!props.gameState || !allPlayerIds.value.length) return;
  reboundSkillUpdating.value = true;
  reboundSkillError.value = null;
  try {
    const res = await setCurrentReboundSkills({
      rebound_skills: currentReboundSkillInputValues(),
    });
    if (res?.status === 'success' && res.state) {
      emit('state-updated', res.state);
    } else {
      throw new Error(res?.detail || 'Failed to apply rebound skills');
    }
  } catch (err) {
    console.error('[PlayerControls] Failed to apply rebound skills', err);
    reboundSkillError.value = err?.message || 'Failed to apply rebound skills';
  } finally {
    reboundSkillUpdating.value = false;
  }
}

function resetPlaybookProgressState(total = 0) {
  playbookProgress.value = {
    running: total > 0,
    completed: 0,
    total: Math.max(0, Number(total || 0)),
    fraction: 0,
    status: total > 0 ? 'running' : 'idle',
    error: null,
  };
}

function stopPlaybookProgressPolling() {
  if (playbookProgressPollHandle !== null) {
    clearInterval(playbookProgressPollHandle);
    playbookProgressPollHandle = null;
  }
}

async function pollPlaybookProgressOnce() {
  if (playbookProgressPollBusy) return;
  playbookProgressPollBusy = true;
  try {
    const payload = await getPlaybookProgress();
    playbookProgress.value = {
      ...playbookProgress.value,
      ...(payload || {}),
    };
  } catch (err) {
    console.error('[PlayerControls] Failed to fetch playbook progress', err);
  } finally {
    playbookProgressPollBusy = false;
  }
}

function startPlaybookProgressPolling(total = 0) {
  stopPlaybookProgressPolling();
  resetPlaybookProgressState(total);
  void pollPlaybookProgressOnce();
  playbookProgressPollHandle = window.setInterval(() => {
    void pollPlaybookProgressOnce();
  }, 750);
}

function getPlaybookShotStatsForPanel(panel) {
  const rawByPlayer = panel?.shot_stats?.by_player || {};
  const offenseIds = Array.isArray(props.gameState?.offense_ids)
    ? props.gameState.offense_ids.map((id) => Number(id)).filter((id) => Number.isFinite(id))
    : [];
  const seen = new Set();
  const orderedIds = [];
  for (const pid of offenseIds) {
    const key = String(pid);
    seen.add(key);
    orderedIds.push(key);
  }
  for (const key of Object.keys(rawByPlayer)) {
    if (!seen.has(String(key))) {
      orderedIds.push(String(key));
    }
  }
  return orderedIds.map((key) => {
    const stats = rawByPlayer?.[key] || {};
    return {
      playerId: Number(key),
      attempts: Number(stats?.attempts || 0),
      makes: Number(stats?.makes || 0),
    };
  });
}

const playbookOffenseColumnIds = computed(() => {
  const ids = [];
  const seen = new Set();
  const pushId = (rawId) => {
    const playerId = Number(rawId);
    if (!Number.isFinite(playerId)) return;
    const key = String(playerId);
    if (seen.has(key)) return;
    seen.add(key);
    ids.push(playerId);
  };

  const liveOffenseIds = Array.isArray(props.gameState?.offense_ids) ? props.gameState.offense_ids : [];
  liveOffenseIds.forEach(pushId);

  const panels = Array.isArray(playbookResult.value?.panels) ? playbookResult.value.panels : [];
  panels.forEach((panel) => {
    getPlaybookShotStatsForPanel(panel).forEach((entry) => pushId(entry?.playerId));
  });

  return ids;
});

function formatPlaybookTotalShots(panel) {
  const attempts = Number(panel?.shot_stats?.total?.attempts || 0);
  const makes = Number(panel?.shot_stats?.total?.makes || 0);
  return `${attempts} / ${makes}`;
}

function formatPlaybookPlayerShotCell(panel, playerId) {
  const match = getPlaybookShotStatsForPanel(panel).find((entry) => Number(entry?.playerId) === Number(playerId));
  if (!match) return '0 / 0';
  return `${Number(match.attempts || 0)} / ${Number(match.makes || 0)}`;
}

function getPlaybookPrimaryShooterSummary(panel) {
  const raw = panel?.primary_shooter_distribution || {};
  const entries = Object.entries(raw)
    .map(([key, value]) => {
      const playerId = Number(key);
      const count = Number(value?.count || 0);
      const rate = Number(value?.rate || 0);
      if (!Number.isFinite(playerId) || count <= 0) return null;
      return { playerId, count, rate };
    })
    .filter(Boolean)
    .sort((a, b) => {
      if (b.count !== a.count) return b.count - a.count;
      return a.playerId - b.playerId;
    });
  if (!entries.length) return 'none';
  return entries
    .map((entry) => `P${entry.playerId} ${entry.count} (${(entry.rate * 100).toFixed(0)}%)`)
    .join(', ');
}

function formatPlaybookNextIntentSummary(panel) {
  const raw = panel?.next_intent_distribution || {};
  const playMap = playbookResult.value?.play_name_map || props.gameState?.play_name_map;
  const entries = Object.entries(raw)
    .map(([key, value]) => {
      const intentIndex = Number(key);
      const count = Number(value?.count || 0);
      const rate = Number(value?.rate || 0);
      if (!Number.isFinite(intentIndex) || count <= 0) return null;
      return { intentIndex, count, rate, playName: value?.play_name };
    })
    .filter(Boolean)
    .sort((a, b) => {
      if (b.count !== a.count) return b.count - a.count;
      return a.intentIndex - b.intentIndex;
    });
  if (!entries.length) return 'none';
  return entries
    .map((entry) => `${formatPlayLabel(entry.intentIndex, playMap, entry.playName)}: ${entry.count} (${(entry.rate * 100).toFixed(0)}%)`)
    .join(', ');
}

function formatPlaybookOutcomeSummary(panel) {
  const raw = panel?.terminal_outcomes || {};
  const entries = Object.entries(raw)
    .map(([key, count]) => ({
      key: String(key),
      count: Number(count || 0),
      label: formatPlaybookOutcomeKey(key),
    }))
    .filter((entry) => entry.count > 0)
    .sort((a, b) => {
      if (b.count !== a.count) return b.count - a.count;
      return a.label.localeCompare(b.label);
    });
  if (!entries.length) return 'none';
  return entries.map((entry) => `${entry.label}: ${entry.count}`).join(', ');
}

function formatPlaybookOutcomeKey(rawKey) {
  const key = String(rawKey || '').trim();
  switch (key) {
    case 'shot_make':
      return 'Made shots';
    case 'shot_miss':
      return 'Missed shots';
    case 'turnover':
      return 'Turnovers';
    case 'defensive_violation':
      return 'Defensive violations';
    case 'shot_clock_expiration':
      return 'Shot clock expirations';
    case 'horizon_cutoff':
      return 'Horizon cutoffs';
    case 'other_terminal':
      return 'Other terminal';
    default:
      return key.replaceAll('_', ' ');
  }
}

function formatPlaybookTurnoverReason(rawKey) {
  const key = String(rawKey || '').trim();
  switch (key) {
    case 'steal':
      return 'Steal';
    case 'out_of_bounds':
      return 'Out of bounds';
    case 'pressure':
      return 'Pressure';
    case 'offensive_three_seconds':
      return 'Offensive 3 seconds';
    case 'unknown':
      return 'Unknown';
    default:
      return key.replaceAll('_', ' ');
  }
}

function formatPlaybookTurnoverSummary(panel) {
  const raw = panel?.turnover_reasons || {};
  const entries = Object.entries(raw)
    .map(([key, count]) => ({
      key: String(key),
      count: Number(count || 0),
      label: formatPlaybookTurnoverReason(key),
    }))
    .filter((entry) => entry.count > 0)
    .sort((a, b) => {
      if (b.count !== a.count) return b.count - a.count;
      return a.label.localeCompare(b.label);
    });
  if (!entries.length) return 'none';
  return entries.map((entry) => `${entry.label}: ${entry.count}`).join(', ');
}

async function handleRunPlaybookAnalysis() {
  if (!props.gameState || playbookControlsDisabled.value) return;
  if (!playbookSelectedIntentIndices.value.length) {
    playbookError.value = 'Provide at least one valid intent index.';
    return;
  }
  if (playbookUseSnapshot.value && !counterfactualSnapshotAvailable.value) {
    playbookError.value = 'Capture a snapshot first, or switch the source to current state.';
    return;
  }

  playbookRunning.value = true;
  playbookError.value = null;
  const rolloutsPerIntent = playbookRolloutsPerIntent.value;
  playbookNumRollouts.value = rolloutsPerIntent;
  const totalRollouts = playbookSelectedIntentIndices.value.length * rolloutsPerIntent;
  startPlaybookProgressPolling(totalRollouts);
  try {
    const res = await runPlaybookAnalysis({
      intent_indices: playbookSelectedIntentIndices.value,
      num_rollouts: rolloutsPerIntent,
      max_steps: Number(playbookMaxSteps.value || 8),
      run_to_end: Boolean(playbookRunToEnd.value),
      use_snapshot: Boolean(playbookUseSnapshot.value),
      player_deterministic: Boolean(playbookPlayerDeterministic.value),
      opponent_deterministic: Boolean(playbookOpponentDeterministic.value),
    });
    if (res?.status === 'success') {
      playbookResult.value = res;
      emit('playbook-analysis-loaded', res);
      playbookProgress.value = {
        ...playbookProgress.value,
        running: false,
        completed: Number(res?.total_rollouts || totalRollouts || 0),
        total: Number(res?.total_rollouts || totalRollouts || 0),
        fraction: 1,
        status: 'completed',
        error: null,
      };
    } else if (res?.status === 'cancelled') {
      playbookProgress.value = {
        ...playbookProgress.value,
        running: false,
        status: 'cancelled',
        error: null,
      };
    } else {
      throw new Error(res?.detail || 'Failed to generate playbook analysis');
    }
  } catch (err) {
    console.error('[PlayerControls] Failed to run playbook analysis', err);
    playbookError.value = err?.message || 'Failed to run playbook analysis';
    playbookProgress.value = {
      ...playbookProgress.value,
      running: false,
      status: 'failed',
      error: err?.message || 'Failed to run playbook analysis',
    };
  } finally {
    stopPlaybookProgressPolling();
    playbookRunning.value = false;
  }
}

async function handleCancelPlaybookAnalysis() {
  if (!playbookRunning.value) return;
  playbookError.value = null;
  try {
    const res = await cancelPlaybookAnalysis();
    playbookProgress.value = {
      ...playbookProgress.value,
      ...(res?.progress || {}),
      status: res?.progress?.status || 'cancel_requested',
      error: null,
    };
  } catch (err) {
    console.error('[PlayerControls] Failed to cancel playbook analysis', err);
    playbookError.value = err?.message || 'Failed to cancel playbook analysis';
  }
}

function _normalizePressurePayload(input) {
  return {
    three_pt_extra_hex_decay: Number(input?.three_pt_extra_hex_decay ?? 0.05),
    shot_pressure_enabled: Boolean(input?.shot_pressure_enabled),
    shot_pressure_max: Number(input?.shot_pressure_max ?? 0.5),
    shot_pressure_lambda: Number(input?.shot_pressure_lambda ?? 1.0),
    shot_pressure_arc_degrees: Number(input?.shot_pressure_arc_degrees ?? 60.0),
    shot_contest_skill_mean: Number(input?.shot_contest_skill_mean ?? 0.0),
    shot_contest_skill_std: Number(input?.shot_contest_skill_std ?? 0.0),
    shot_contest_skill_effect_weight: Number(input?.shot_contest_skill_effect_weight ?? 0.0),
    base_steal_rate: Number(input?.base_steal_rate ?? 0.35),
    steal_perp_decay: Number(input?.steal_perp_decay ?? 1.5),
    steal_distance_factor: Number(input?.steal_distance_factor ?? 0.08),
    steal_position_weight_min: Number(input?.steal_position_weight_min ?? 0.3),
    pass_interception_model: String(input?.pass_interception_model || 'line'),
    pass_passer_pressure_weight: Number(input?.pass_passer_pressure_weight ?? 0.0),
    pass_receiver_pressure_weight: Number(input?.pass_receiver_pressure_weight ?? 0.0),
    pass_lob_lane_multiplier: Number(input?.pass_lob_lane_multiplier ?? 0.35),
    pass_lob_receiver_distance: Number(input?.pass_lob_receiver_distance ?? 1.0),
    pass_speed: Number(input?.pass_speed ?? 3.5),
    defender_reaction_time: Number(input?.defender_reaction_time ?? 0.35),
    defender_speed: Number(input?.defender_speed ?? 1.25),
    defender_reach_radius: Number(input?.defender_reach_radius ?? 0.65),
    reaction_softness: Number(input?.reaction_softness ?? 0.55),
    base_passer_risk: Number(input?.base_passer_risk ?? 0.06),
    passer_pressure_decay: Number(input?.passer_pressure_decay ?? 1.35),
    base_receiver_risk: Number(input?.base_receiver_risk ?? 0.35),
    receiver_alignment_min: Number(input?.receiver_alignment_min ?? 0.35),
    receiver_alignment_width: Number(input?.receiver_alignment_width ?? 2.0),
    max_receiver_hazard: Number(input?.max_receiver_hazard ?? 0.85),
    lane_weight: Number(input?.lane_weight ?? 0.0),
    rebound_winner_distance_weight: Number(input?.rebound_winner_distance_weight ?? 1.0),
    rebound_basket_position_weight: Number(input?.rebound_basket_position_weight ?? 0.0),
    rebound_winner_temperature: Number(input?.rebound_winner_temperature ?? 1.0),
    rebound_skill_std: Number(input?.rebound_skill_std ?? 0.0),
    rebound_skill_sampling_mode: normalizeReboundSkillSamplingModeValue(input?.rebound_skill_sampling_mode),
    rebound_skill_high: Number(input?.rebound_skill_high ?? 1.0),
    rebound_skill_low: Number(input?.rebound_skill_low ?? -0.25),
    rebound_skill_weight: Number(input?.rebound_skill_weight ?? 0.0),
    rebound_contest_mode: normalizeReboundContestModeValue(input?.rebound_contest_mode),
    rebound_contest_radius: Math.max(0, Math.round(Number(input?.rebound_contest_radius ?? 1))),
    defender_pressure_distance: Math.round(Number(input?.defender_pressure_distance ?? 1)),
    defender_pressure_turnover_chance: Number(input?.defender_pressure_turnover_chance ?? 0.05),
    defender_pressure_decay_lambda: Number(input?.defender_pressure_decay_lambda ?? 1.0),
  };
}

function _buildPressureSubsetPayload(keys) {
  const normalized = _normalizePressurePayload(pressureParamsInput.value);
  const payload = {};
  for (const key of keys || []) {
    if (Object.prototype.hasOwnProperty.call(normalized, key)) {
      payload[key] = normalized[key];
    }
  }
  return payload;
}

function _buildSectionResetPayload(keys) {
  const defaults = props.gameState?.mlflow_env_defaults || {};
  const fallbackState = props.gameState || {};
  const payload = {};
  for (const key of keys || []) {
    const defaultVal = defaults[key];
    if (defaultVal !== undefined && defaultVal !== null) {
      payload[key] = defaultVal;
      continue;
    }
    const stateVal = fallbackState[key];
    if (stateVal !== undefined && stateVal !== null) {
      payload[key] = stateVal;
    }
  }
  return payload;
}

async function _submitPressureParams(
  requestFn,
  payload,
  fallbackErrorMessage,
  syncKeys = null,
  section = null
) {
  if (!props.gameState) return;
  if (pressureParamsUpdating.value) return;
  pressureParamsUpdating.value = true;
  pressureParamsError.value = null;
  activePressureUpdateSection.value = section || null;
  pendingPressureSyncKeys.value = Array.isArray(syncKeys) ? [...syncKeys] : null;
  try {
    const reqPayload = payload || {};
    const res = await requestFn(reqPayload);
    if (res?.status === 'success' && res.state) {
      // Ignore the immediate props-sync from this emitted state update.
      // We explicitly sync only the intended section below.
      suppressNextPressurePropsSync.value = true;
      emit('state-updated', res.state);
      syncPressureParamsInputs(res.state);
    } else {
      throw new Error(res?.detail || fallbackErrorMessage);
    }
  } catch (err) {
    console.error('[PlayerControls] Failed to update pressure parameters', err);
    pressureParamsError.value = err?.message || fallbackErrorMessage;
    pendingPressureSyncKeys.value = null;
  } finally {
    activePressureUpdateSection.value = null;
    pressureParamsUpdating.value = false;
  }
}

async function applyPressureParameterOverrides() {
  const payload = _buildPressureSubsetPayload(SHOT_PRESSURE_PARAM_KEYS);
  await _submitPressureParams(
    setShotPressureParams,
    payload,
    'Failed to update shot pressure parameters',
    SHOT_PRESSURE_PARAM_KEYS,
    'shot'
  );
}

async function resetPressureParametersToMlflowDefaults() {
  const payload = _buildSectionResetPayload(SHOT_PRESSURE_PARAM_KEYS);
  if (Object.keys(payload).length > 0) {
    await _submitPressureParams(
      setShotPressureParams,
      payload,
      'Failed to reset shot pressure parameters',
      SHOT_PRESSURE_PARAM_KEYS,
      'shot'
    );
    return;
  }
  await _submitPressureParams(
    setShotPressureParams,
    { reset_to_mlflow_defaults: true },
    'Failed to reset shot pressure parameters',
    SHOT_PRESSURE_PARAM_KEYS,
    'shot'
  );
}

async function applyDefenderTurnoverPressureOverrides() {
  const payload = _buildPressureSubsetPayload(DEFENDER_PRESSURE_PARAM_KEYS);
  await _submitPressureParams(
    setDefenderPressureParams,
    payload,
    'Failed to update defender turnover pressure parameters',
    DEFENDER_PRESSURE_PARAM_KEYS,
    'defender'
  );
}

async function resetDefenderTurnoverPressureToMlflowDefaults() {
  const payload = _buildSectionResetPayload(DEFENDER_PRESSURE_PARAM_KEYS);
  if (Object.keys(payload).length > 0) {
    await _submitPressureParams(
      setDefenderPressureParams,
      payload,
      'Failed to reset defender turnover pressure parameters',
      DEFENDER_PRESSURE_PARAM_KEYS,
      'defender'
    );
    return;
  }
  await _submitPressureParams(
    setDefenderPressureParams,
    { reset_to_mlflow_defaults: true },
    'Failed to reset defender turnover pressure parameters',
    DEFENDER_PRESSURE_PARAM_KEYS,
    'defender'
  );
}

async function applyPassInterceptionOverrides() {
  const payload = _buildPressureSubsetPayload(PASS_INTERCEPTION_PARAM_KEYS);
  await _submitPressureParams(
    setPassInterceptionParams,
    payload,
    'Failed to update pass interception parameters',
    PASS_INTERCEPTION_PARAM_KEYS,
    'pass'
  );
}

async function resetPassInterceptionToMlflowDefaults() {
  const payload = _buildSectionResetPayload(PASS_INTERCEPTION_PARAM_KEYS);
  if (Object.keys(payload).length > 0) {
    await _submitPressureParams(
      setPassInterceptionParams,
      payload,
      'Failed to reset pass interception parameters',
      PASS_INTERCEPTION_PARAM_KEYS,
      'pass'
    );
    return;
  }
  await _submitPressureParams(
    setPassInterceptionParams,
    { reset_to_mlflow_defaults: true },
    'Failed to reset pass interception parameters',
    PASS_INTERCEPTION_PARAM_KEYS,
    'pass'
  );
}

async function applyReboundParameterOverrides() {
  const payload = _buildPressureSubsetPayload(REBOUND_PARAM_KEYS);
  await _submitPressureParams(
    setReboundParams,
    payload,
    'Failed to update rebound parameters',
    REBOUND_PARAM_KEYS,
    'rebound'
  );
}

async function resetReboundParametersToMlflowDefaults() {
  await _submitPressureParams(
    setReboundParams,
    { reset_to_mlflow_defaults: true, reset_group: 'rebounding' },
    'Failed to reset rebound parameters',
    REBOUND_PARAM_KEYS,
    'rebound'
  );
}

async function handleBallHolderChange(val) {
  if (val === null || val === undefined) return;
  const pid = Number(val);
  if (Number.isNaN(pid) || !offenseIdsLive.value.includes(pid)) {
    return;
  }
  if (!props.gameState || props.isEvaluating || props.isReplaying) return;
  const prevBallHolder = props.gameState?.ball_holder;
  if (prevBallHolder === pid) return;
  ballHolderUpdating.value = true;
  emit('ball-holder-updating', true);
  ballHolderError.value = null;
  try {
    const res = await setBallHolder(pid);
    if (res?.status === 'success' && res.state) {
      emit('state-updated', res.state);
      emit('ball-holder-changed', { from: prevBallHolder, to: pid });
      // Clear any queued selections so we don't treat the manual ball-handler change as an action.
      selectedActions.value = {};
      selectedPassTargets.value = {};
      emit('selections-changed', {});
    } else {
      throw new Error(res?.detail || 'Failed to set ball holder');
    }
  } catch (err) {
    console.error('[PlayerControls] Failed to set ball holder', err);
    ballHolderError.value = err?.message || 'Failed to set ball holder';
  } finally {
    ballHolderUpdating.value = false;
    emit('ball-holder-updating', false);
  }
}

// Add rewards tracking
const DEV_TABS_STORAGE_KEY = 'basketworld.dev.tab_order';
const DEFAULT_DEV_TABS = Object.freeze([
  { id: 'environment', label: 'Environment' },
  { id: 'template', label: 'Template' },
  { id: 'rewards', label: 'Rewards' },
  { id: 'stats', label: 'Stats' },
  { id: 'entropy', label: 'Entropy' },
  { id: 'policy', label: 'Policy' },
  { id: 'playbook', label: 'Playbook' },
  { id: 'advisor', label: 'Advisor' },
  { id: 'moves', label: 'Moves' },
  { id: 'pass_lab', label: 'Pass Lab' },
  { id: 'eval', label: 'Eval' },
  { id: 'skill_ratings', label: 'Skill Ratings' },
  { id: 'training', label: 'Training' },
  { id: 'phi', label: 'Phi Shaping' },
  { id: 'observation', label: 'Observation' },
  { id: 'attention', label: 'Attention' },
]);
const DEFAULT_DEV_TAB_ORDER = DEFAULT_DEV_TABS.map((tab) => tab.id);
const DEV_TAB_ID_SET = new Set(DEFAULT_DEV_TAB_ORDER);

function normalizeDevTabOrder(rawOrder) {
  const candidateOrder = Array.isArray(rawOrder) ? rawOrder : [];
  const seen = new Set();
  const normalized = [];
  for (const tabId of candidateOrder) {
    if (typeof tabId !== 'string' || seen.has(tabId) || !DEV_TAB_ID_SET.has(tabId)) continue;
    seen.add(tabId);
    normalized.push(tabId);
  }
  for (const tabId of DEFAULT_DEV_TAB_ORDER) {
    if (!seen.has(tabId)) normalized.push(tabId);
  }
  return normalized;
}

function loadStoredDevTabOrder() {
  if (typeof window === 'undefined') return [...DEFAULT_DEV_TAB_ORDER];
  try {
    const raw = window.localStorage.getItem(DEV_TABS_STORAGE_KEY);
    if (!raw) return [...DEFAULT_DEV_TAB_ORDER];
    return normalizeDevTabOrder(JSON.parse(raw));
  } catch (err) {
    console.warn('[PlayerControls] Failed to load tab order preference', err);
    return [...DEFAULT_DEV_TAB_ORDER];
  }
}

const activeTab = ref(String(props.initialActiveTab || 'environment'));


watch(
  () => [
    activeTab.value,
    passLabBallHolder.value,
    JSON.stringify(passLabPositions.value || []),
    JSON.stringify(passLabPassProbs.value || {}),
  ],
  () => {
    emitPassLabConfig();
  },
);

const devTabOrder = ref(loadStoredDevTabOrder());
const draggedDevTabId = ref(null);
const modelCapabilities = computed(() => {
  const raw = props.gameState?.model_capabilities;
  return raw && typeof raw === 'object' ? raw : {};
});
const jaxModelMetadata = computed(() => {
  const raw = props.gameState?.model_metadata;
  return raw && typeof raw === 'object' ? raw : null;
});
const isJaxModel = computed(() => isJaxModelState(props.gameState));
const jaxEnvConfig = computed(() => {
  const meta = jaxModelMetadata.value || {};
  const env = meta.env_config || meta.frozen_config || {};
  return env && typeof env === 'object' ? env : {};
});
const jaxTrainerConfig = computed(() => {
  const raw = jaxModelMetadata.value?.trainer_config;
  return raw && typeof raw === 'object' ? raw : {};
});
const jaxPolicySpec = computed(() => {
  const raw = jaxModelMetadata.value?.policy_spec;
  return raw && typeof raw === 'object' ? raw : {};
});
const jaxTrainerConfigText = computed(() => prettyJson(jaxModelMetadata.value?.trainer_config || null));
const jaxPolicySpecText = computed(() => prettyJson(jaxModelMetadata.value?.policy_spec || null));
function firstPresent(...values) {
  for (const value of values) {
    if (value !== null && value !== undefined && value !== '') return value;
  }
  return 'N/A';
}
function formatConfigValue(value, fallback = 'N/A') {
  if (value === null || value === undefined || value === '') return fallback;
  if (typeof value === 'number' && !Number.isFinite(value)) return fallback;
  const numeric = Number(value);
  return Number.isFinite(numeric) ? numeric.toLocaleString() : String(value);
}
function formatScheduleWindow(params, prefix) {
  const warmupUpdates = params?.[`${prefix}_warmup_updates`];
  const rampUpdates = params?.[`${prefix}_ramp_updates`];
  if (warmupUpdates !== null && warmupUpdates !== undefined && warmupUpdates !== '') {
    return `warmup ${formatConfigValue(warmupUpdates, '0')} updates, ramp ${formatConfigValue(rampUpdates, '0')} updates`;
  }
  const warmupSteps = params?.[`${prefix}_warmup_steps`];
  const rampSteps = params?.[`${prefix}_ramp_steps`];
  return `warmup ${formatConfigValue(warmupSteps, '0')} steps, ramp ${formatConfigValue(rampSteps, '0')} steps`;
}
const jaxRuntimeRows = computed(() => {
  if (!isJaxModel.value) return [];
  const spec = jaxPolicySpec.value || {};
  const metadata = jaxModelMetadata.value || {};
  const reboundRuntime = props.gameState?.rebound_runtime || {};
  const reboundEnabledRaw = firstPresent(
    reboundRuntime.enabled,
    reboundRuntime.kernel_enabled,
    jaxEnvConfig.value?.enable_rebounds,
    trainingParamsForUi.value?.enable_rebounds,
    envOptionalParamsForUi.value?.enable_rebounds,
  );
  const reboundEnabledLabel = reboundEnabledRaw === 'N/A'
    ? 'N/A'
    : (coerceTrainingBool(reboundEnabledRaw, false) ? 'Enabled' : 'Disabled');
  const rows = [
    {
      label: 'Backend',
      value: props.gameState?.model_backend || 'jax',
      tooltip: 'Inference/training backend for the currently loaded model.',
    },
    {
      label: 'Checkpoint',
      value: metadata.checkpoint_path || 'N/A',
      tooltip: 'MLflow checkpoint artifact currently loaded into the dev runtime.',
    },
    {
      label: 'Saved update',
      value: metadata.update_index ?? 'N/A',
      tooltip: 'Training update index stored in the loaded checkpoint metadata.',
    },
    {
      label: 'Saved at',
      value: metadata.saved_at || 'N/A',
      tooltip: 'Checkpoint save timestamp from checkpoint metadata.',
    },
    {
      label: 'Model type',
      value: spec.model_type || 'N/A',
      tooltip: 'JAX policy representation: attention or MLP.',
    },
    {
      label: 'Rebounding',
      value: reboundEnabledLabel,
      tooltip: 'Whether half-court rebound continuation is enabled in the loaded JAX runtime/checkpoint.',
    },
    {
      label: 'Hidden dim',
      value: firstPresent(spec.hidden_dim, spec.attention_embed_dim),
      tooltip: 'Main hidden/embedding width for the JAX policy network.',
    },
    {
      label: 'Attention layers',
      value: firstPresent(spec.attention_num_layers),
      tooltip: 'Number of attention blocks when this is an attention checkpoint.',
    },
    {
      label: 'Attention heads',
      value: firstPresent(spec.attention_num_heads),
      tooltip: 'Number of attention heads when this is an attention checkpoint.',
    },
  ];
  if (paramCounts.value?.total !== undefined) {
    rows.push({
      label: 'Params',
      value: formatParamCount(paramCounts.value.total),
      tooltip: 'Total trainable parameter count exposed by backend metadata.',
    });
  }
  return rows;
});

const reboundingRows = computed(() => {
  if (!isJaxModel.value) return [];
  const runtime = props.gameState?.rebound_runtime || {};
  const env = jaxEnvConfig.value || {};
  const training = trainingParamsForUi.value || {};
  const optional = envOptionalParamsForUi.value || {};
  const valueFor = (runtimeKey, configKey) => firstPresent(
    runtime?.[runtimeKey],
    env?.[configKey],
    training?.[configKey],
    optional?.[configKey],
  );
  const boolLabel = (value) => (
    value === 'N/A' ? 'N/A' : (coerceTrainingBool(value, false) ? 'Enabled' : 'Disabled')
  );
  const tableShape = Array.isArray(runtime.target_table_shape) && runtime.target_table_shape.length > 0
    ? runtime.target_table_shape.map((v) => formatConfigValue(v)).join(' × ')
    : 'N/A';
  const rows = [
    {
      label: 'Runtime enabled',
      value: boolLabel(valueFor('enabled', 'enable_rebounds')),
      tooltip: 'Whether the display/runtime environment has rebound continuation enabled.',
    },
    {
      label: 'Kernel enabled',
      value: boolLabel(firstPresent(runtime.kernel_enabled, env.enable_rebounds, training.enable_rebounds, optional.enable_rebounds)),
      tooltip: 'Whether the loaded JAX static kernel was compiled/configured with rebound continuation enabled.',
    },
    {
      label: 'Table model dir',
      value: valueFor('table_model_dir', 'rebound_table_model_dir'),
      tooltip: 'Directory containing the fitted rebound target table used by the JAX environment.',
    },
    {
      label: 'Target table shape',
      value: tableShape,
      tooltip: 'Shape of the rebound target probability table currently loaded into the runtime.',
    },
    {
      label: 'Target temperature',
      value: formatConfigValue(valueFor('target_temperature', 'rebound_target_temperature')),
      tooltip: 'Softmax temperature for sampling rebound target cells from the fitted table.',
    },
    {
      label: 'Target uniform mix',
      value: formatConfigValue(valueFor('target_uniform_mix', 'rebound_target_uniform_mix')),
      tooltip: 'Uniform-probability mixture added to rebound target sampling.',
    },
    {
      label: 'Winner distance weight',
      value: formatConfigValue(valueFor('winner_distance_weight', 'rebound_winner_distance_weight')),
      inputKey: 'rebound_winner_distance_weight',
      inputMin: 0,
      inputStep: 0.1,
      tooltip: 'Weight on player distance to the sampled rebound target when computing rebound winner probabilities.',
    },
    {
      label: 'Basket position weight',
      value: formatConfigValue(valueFor('basket_position_weight', 'rebound_basket_position_weight')),
      inputKey: 'rebound_basket_position_weight',
      inputMin: 0,
      inputStep: 0.1,
      tooltip: 'Extra penalty for rebounders farther from the basket than the sampled rebound target. Zero preserves existing winner logits.',
    },
    {
      label: 'Winner temperature',
      value: formatConfigValue(valueFor('winner_temperature', 'rebound_winner_temperature')),
      inputKey: 'rebound_winner_temperature',
      inputMin: 0.000001,
      inputStep: 0.1,
      tooltip: 'Softmax temperature for sampling the player who wins the rebound.',
    },
    {
      label: 'Skill sampling mode',
      value: valueFor('skill_sampling_mode', 'rebound_skill_sampling_mode') || 'gaussian',
      inputKey: 'rebound_skill_sampling_mode',
      inputType: 'select',
      options: [
        { value: 'gaussian', label: 'Gaussian' },
        { value: 'one_high_per_team', label: 'One high per team' },
      ],
      tooltip: 'Reset-time rebound skill sampling. Gaussian uses rebound skill std; one-high-per-team disables Gaussian sampling and assigns one specialist per team.',
    },
    ...(
      reboundUsesOneHighPerTeamSkill.value
        ? [
            {
              label: 'Specialist skill',
              value: formatConfigValue(valueFor('skill_high', 'rebound_skill_high')),
              inputKey: 'rebound_skill_high',
              inputStep: 0.1,
              tooltip: 'Skill assigned to the randomly selected high-skill rebounder on each team at reset.',
            },
            {
              label: 'Teammate skill',
              value: formatConfigValue(valueFor('skill_low', 'rebound_skill_low')),
              inputKey: 'rebound_skill_low',
              inputStep: 0.1,
              tooltip: 'Skill assigned to non-specialist teammates when one-high-per-team sampling is active.',
            },
          ]
        : [
            {
              label: 'Rebound skill std',
              value: formatConfigValue(valueFor('skill_std', 'rebound_skill_std')),
              inputKey: 'rebound_skill_std',
              inputMin: 0,
              inputStep: 0.1,
              tooltip: 'Standard deviation used to sample each player\'s per-episode rebound skill. Applies on reset. Zero disables variation.',
            },
          ]
    ),
    {
      label: 'Rebound skill weight',
      value: formatConfigValue(valueFor('skill_weight', 'rebound_skill_weight')),
      inputKey: 'rebound_skill_weight',
      inputMin: 0,
      inputStep: 0.1,
      tooltip: 'Multiplier converting rebound skill into effective hex-distance offset in winner logits.',
    },
    {
      label: 'Contest mode',
      value: valueFor('contest_mode', 'rebound_contest_mode') || 'global_contest',
      inputKey: 'rebound_contest_mode',
      inputType: 'select',
      options: [
        { value: 'global_contest', label: 'Global contest' },
        { value: 'local_contest', label: 'Local contest' },
      ],
      tooltip: 'Winner sampling mode. Global contest uses all players; local contest masks to players within the configured target radius and falls back to global when nobody is close.',
    },
    ...(
      reboundUsesLocalContest.value
        ? [
            {
              label: 'Contest radius',
              value: formatConfigValue(valueFor('contest_radius', 'rebound_contest_radius')),
              inputKey: 'rebound_contest_radius',
              inputMin: 0,
              inputStep: 1,
              tooltip: 'Fixed hex radius around the sampled rebound target. Players within this radius are eligible; if no players qualify, local contest falls back to global contest.',
            },
          ]
        : []
    ),
    {
      label: 'ORB clock reset',
      value: formatConfigValue(valueFor('offensive_rebound_shot_clock_reset', 'offensive_rebound_shot_clock_reset')),
      tooltip: 'Shot clock reset value after an offensive rebound when the current clock is below this threshold.',
    },
    {
      label: 'Terminal reward mode',
      value: valueFor('terminal_reward_mode', 'rebound_terminal_reward_mode'),
      tooltip: 'Reward accounting mode used for possessions with rebounding enabled.',
    },
  ];
  return rows.filter((row) => row.value !== undefined && row.value !== null && row.value !== '');
});
const jaxTrainingLoopRows = computed(() => {
  if (!isJaxModel.value) return [];
  const training = selectorTrainingParams.value || {};
  const trainer = jaxTrainerConfig.value || {};
  const batchSize = firstPresent(training.kernel_batch_size, trainer.kernel_batch_size);
  const horizon = firstPresent(training.rollout_horizon, trainer.rollout_horizon);
  const explicitStepsPerUpdate = firstPresent(
    training.steps_per_update,
    trainer.steps_per_update,
    training.ppo_batch_size,
    trainer.ppo_batch_size
  );
  const roleMultiplier = String(firstPresent(training.mode, trainer.mode, 'train_loop')).toLowerCase() === 'train_loop' ? 2 : 1;
  const numericStepsPerUpdate = Number(batchSize) * Number(horizon) * roleMultiplier;
  const stepsPerUpdate = explicitStepsPerUpdate !== 'N/A'
    ? formatConfigValue(explicitStepsPerUpdate)
    : formatConfigValue(numericStepsPerUpdate);
  return [
    {
      label: 'Batch envs',
      value: batchSize,
      tooltip: 'Number of parallel JAX environment states stepped in one compiled rollout.',
    },
    {
      label: 'Rollout horizon',
      value: horizon,
      tooltip: 'Compiled rollout length per PPO update.',
    },
    {
      label: 'Steps/update',
      value: stepsPerUpdate,
      tooltip: 'Environment steps collected per PPO update. In train-loop mode this includes both offense and defense role rollouts.',
    },
    {
      label: 'Updates',
      value: firstPresent(training.num_updates, trainer.num_updates),
      tooltip: 'Total PPO update count configured for the run.',
    },
    {
      label: 'Update epochs',
      value: firstPresent(training.policy_update_epochs, trainer.policy_update_epochs),
      tooltip: 'Number of PPO passes through each collected rollout batch.',
    },
    {
      label: 'Minibatches',
      value: firstPresent(training.ppo_minibatches, trainer.ppo_minibatches),
      tooltip: 'Number of minibatches each PPO update is split into.',
    },
    {
      label: 'Learning rate',
      value: firstPresent(training.learning_rate, trainer.learning_rate),
      tooltip: 'Optax optimizer learning rate.',
    },
    {
      label: 'Clip range',
      value: firstPresent(training.ppo_clip_range, trainer.ppo_clip_range),
      tooltip: 'PPO ratio clipping range.',
    },
    {
      label: 'Value coef',
      value: firstPresent(training.value_coef, trainer.value_coef),
      tooltip: 'Weight applied to value-function loss.',
    },
    {
      label: 'Entropy coef',
      value: firstPresent(training.entropy_coef, trainer.entropy_coef, training.ent_coef),
      tooltip: 'Weight applied to low-level action entropy.',
    },
  ];
});
const playDiagnosticsEnabled = computed(() => {
  const caps = modelCapabilities.value || {};
  const hasIntentConfig = Boolean(
    props.gameState?.enable_intent_learning
    || Number(props.gameState?.num_intents || 0) > 0
  );
  return caps.play_metadata !== false && hasIntentConfig;
});
const selectorDistributionCapabilityEnabled = computed(() =>
  (modelCapabilities.value || {}).selector_distribution !== false
);
function formatDebugNumber(value, digits = 3) {
  const num = Number(value);
  return Number.isFinite(num) ? num.toFixed(digits) : 'N/A';
}
function formatDebugProb(value) {
  const num = Number(value);
  return Number.isFinite(num) ? `${(num * 100).toFixed(1)}%` : 'N/A';
}
const selectorDebug = computed(() => {
  const raw = props.gameState?.selector_debug;
  return raw && typeof raw === 'object' ? raw : {};
});
const liveSelectorDebugSummary = computed(() => {
  const debug = selectorDebug.value || {};
  const transition = debug.last_transition && typeof debug.last_transition === 'object'
    ? debug.last_transition
    : null;
  const currentProbs = debug.current_play_probabilities && typeof debug.current_play_probabilities === 'object'
    ? debug.current_play_probabilities
    : null;
  return {
    runtimeEnabled: debug.runtime_enabled === true ? 'Yes' : debug.runtime_enabled === false ? 'No' : 'N/A',
    modelSelectorEnabled: debug.model_selector_enabled === true ? 'Yes' : debug.model_selector_enabled === false ? 'No' : 'N/A',
    trainingSelectorEnabled: debug.training_selector_enabled === true ? 'Yes' : debug.training_selector_enabled === false ? 'No' : 'N/A',
    multiselectEnabled: debug.multiselect_enabled === true ? 'Yes' : debug.multiselect_enabled === false ? 'No' : 'N/A',
    alpha: formatDebugNumber(debug.alpha_current),
    eps: formatDebugNumber(debug.eps_current),
    trainingAlpha: formatDebugNumber(debug.training_alpha_current),
    trainingEps: formatDebugNumber(debug.training_eps_current),
    forceLearnedRuntime: debug.force_learned_runtime === true ? 'Yes' : debug.force_learned_runtime === false ? 'No' : 'N/A',
    minPlaySteps: debug.min_play_steps ?? 'N/A',
    commitmentSteps: debug.commitment_steps ?? 'N/A',
    eligibleBoundary: debug.eligible_boundary_reason || 'None',
    lastCompletedPassBoundary: debug.last_completed_pass_boundary === true ? 'Yes' : 'No',
    lastOffensiveReboundBoundary: debug.last_offensive_rebound_boundary === true ? 'Yes' : 'No',
    completedPassMinStepsMet: debug.completed_pass_min_steps_met === true ? 'Yes' : debug.completed_pass_min_steps_met === false ? 'No' : 'N/A',
    completedPassMinStepsRemaining: debug.completed_pass_min_steps_remaining ?? 'N/A',
    lastTransitionSource: debug.last_transition_source || 'N/A',
    lastTransitionPreviousIntent: transition?.previous_intent_index ?? 'N/A',
    lastTransitionIntent: transition?.intent_index ?? 'N/A',
    lastTransitionChanged: transition?.changed_intent === true ? 'Yes' : transition?.changed_intent === false ? 'No' : 'N/A',
    lastTransitionUsedSelector: transition?.used_selector === true ? 'Yes' : transition?.used_selector === false ? 'No' : 'N/A',
    lastTransitionAlpha: formatDebugNumber(transition?.alpha),
    lastTransitionEps: formatDebugNumber(transition?.eps),
    currentRawProb: formatDebugProb(currentProbs?.raw_prob),
    currentMixedProb: formatDebugProb(currentProbs?.mixed_prob),
    currentDeployedProb: formatDebugProb(currentProbs?.deployed_prob),
    currentDeployedRank: currentProbs?.rank_deployed ?? debug.current_play_rank_deployed ?? 'N/A',
  };
});
const livePlaySummary = computed(() => {
  const state = props.gameState || {};
  const active = Boolean(state.intent_active_current);
  const intentIndex = Number(state.intent_index_current ?? 0);
  return {
    active,
    playLabel: active
      ? formatPlayLabel(intentIndex, state.play_name_map, state.current_play_name)
      : 'No active play',
    age: state.intent_age ?? 'N/A',
    commitmentRemaining: state.intent_commitment_remaining ?? 'N/A',
    selectorSegmentIndex: state.selector_segment_index_current ?? 'N/A',
    boundaryReason: state.selector_last_boundary_reason || 'N/A',
    visibleToDefense: Boolean(state.intent_visible_to_defense_current),
    defensePlayLabel: state.defense_intent_active_current
      ? formatPlayLabel(
        Number(state.defense_intent_index_current ?? 0),
        state.play_name_map,
        state.current_defense_play_name,
      )
      : 'No active defense play',
  };
});
const selectorIntentUnavailableReason = computed(() => {
  if (!selectorEnabled.value) return 'Selector is not enabled for this checkpoint.';
  if (!selectorDistributionCapabilityEnabled.value) {
    return 'Loaded model does not expose selector distribution diagnostics.';
  }
  if (!props.gameState?.intent_active_current) {
    return 'No active offense play is present in the current state.';
  }
  return 'Selector preferences are unavailable for the current state.';
});

function isDevTabVisible(tabId) {
  const caps = modelCapabilities.value || {};
  if (tabId === 'advisor') return caps.mcts !== false;
  if (tabId === 'playbook') return caps.playbook !== false && caps.playbook_preview !== false;
  if (tabId === 'attention') return caps.attention !== false;
  if (tabId === 'environment' || tabId === 'training') {
    return isJaxModel.value || caps.env_training_tabs !== false;
  }
  if (tabId === 'phi') {
    return caps.env_training_tabs !== false;
  }
  if (tabId === 'observation') return caps.observation_panel !== false;
  if (tabId === 'eval') return caps.eval !== false;
  if (tabId === 'skill_ratings') return isJaxModel.value;
  return true;
}

const orderedDevTabs = computed(() => {
  const tabsById = new Map(DEFAULT_DEV_TABS.map((tab) => [tab.id, tab]));
  return devTabOrder.value
    .map((tabId) => tabsById.get(tabId))
    .filter((tab) => Boolean(tab) && isDevTabVisible(tab.id));
});
const rewardHistory = ref([]);
const episodeRewards = ref({ offense: 0.0, defense: 0.0 });
const rewardParams = ref(null);
const mlflowPhiParams = ref(null);
const phiParamsSource = ref(null);
const phiRewardsEnabled = computed(() => Boolean(mlflowPhiParams.value?.enable_phi_shaping));
const phiColumnsVisible = computed(() => {
  if (phiRewardsEnabled.value) return true;
  return rewardHistory.value.some((row) => (
    Object.prototype.hasOwnProperty.call(row || {}, 'mlflow_phi_r_shape')
    || Object.prototype.hasOwnProperty.call(row || {}, 'env_phi_r_shape')
    || Object.prototype.hasOwnProperty.call(row || {}, 'mlflow_phi_potential')
  ));
});
const phiStatusLabel = computed(() => {
  if (phiRewardsEnabled.value) return 'Enabled';
  if (mlflowPhiParams.value) return 'Disabled in loaded params';
  return 'No phi params loaded';
});
const phiSourceLabel = computed(() => {
  if (phiParamsSource.value === 'mlflow') return 'MLflow run params';
  if (phiParamsSource.value === 'env') return 'Live environment params';
  return 'None';
});
function phiRewardForRow(row) {
  if (!row || typeof row !== 'object') return 0;
  if (row.mlflow_phi_r_shape !== undefined) return Number(row.mlflow_phi_r_shape) || 0;
  if (row.env_phi_r_shape !== undefined) return Number(row.env_phi_r_shape) || 0;
  return 0;
}

// Advisor (MCTS) state
const advisorMaxDepth = ref(3);
const advisorTimeBudget = ref(200);
const advisorExplorationC = ref(1.4);
const advisorUsePriors = ref(true);
const advisorResults = ref({}); // playerId -> advisor result
const advisorError = ref(null);
const advisorLoading = ref(false);
const ballHolderUpdating = ref(false);
const ballHolderError = ref(null);
const advisorSelectedPlayerIds = ref([]);
const advisorProgress = ref(0);
const useMctsForStep = ref(!!props.initialUseMcts);
const advisorPolicyTop = computed(() => {
  const topByPlayer = {};
  for (const [pid, res] of Object.entries(advisorResults.value || {})) {
    if (!res || !res.policy) continue;
    const pairs = res.policy.map((p, idx) => ({ idx, prob: p }));
    pairs.sort((a, b) => b.prob - a.prob);
    topByPlayer[pid] = pairs.slice(0, 5);
  }
  return topByPlayer;
});

// Auto-scroll to current shot clock in moves table
const isMounted = ref(false);

watch(() => props.currentShotClock, async (newShotClock) => {
  try {
    if (isMounted.value && newShotClock !== null) {
      await nextTick();
      if (activeTab.value === 'moves') {
        const currentRow = document.querySelector('.current-shot-clock-row');
        if (currentRow) {
          currentRow.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
        }
      } else if (activeTab.value === 'rewards') {
        const currentRow = document.querySelector('.current-reward-row');
        if (currentRow) {
          currentRow.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
        }
      }
    }
  } catch (err) {
    console.warn('Failed to scroll to current shot clock:', err);
  }
}, { flush: 'post' });

// Also scroll when switching tabs
watch(activeTab, async (newTab) => {
  try {
    emit('active-tab-changed', newTab);
    if (isMounted.value && props.currentShotClock !== null) {
      await nextTick();
      if (newTab === 'moves') {
        const currentRow = document.querySelector('.current-shot-clock-row');
        if (currentRow) {
          currentRow.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
        }
      } else if (newTab === 'rewards') {
        const currentRow = document.querySelector('.current-reward-row');
        if (currentRow) {
          currentRow.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
        }
      }
    }
  } catch (err) {
    console.warn('Failed to scroll to current shot clock on tab change:', err);
  }
}, { flush: 'post' });

watch(orderedDevTabs, (tabs) => {
  const visibleIds = tabs.map((tab) => tab.id);
  if (visibleIds.length === 0) return;
  if (!visibleIds.includes(activeTab.value)) {
    activeTab.value = visibleIds[0];
  }
}, { immediate: true });

watch(() => props.initialActiveTab, (nextTab) => {
  const normalized = String(nextTab || '').trim();
  if (!normalized || activeTab.value === normalized) return;
  if (!DEV_TAB_ID_SET.has(normalized)) return;
  activeTab.value = normalized;
});

watch(devTabOrder, (newOrder) => {
  if (typeof window === 'undefined') return;
  try {
    window.localStorage.setItem(DEV_TABS_STORAGE_KEY, JSON.stringify(newOrder));
  } catch (err) {
    console.warn('[PlayerControls] Failed to persist tab order preference', err);
  }
});

function handleDevTabDragStart(tabId, event) {
  draggedDevTabId.value = tabId;
  if (event?.dataTransfer) {
    event.dataTransfer.effectAllowed = 'move';
    event.dataTransfer.setData('text/plain', tabId);
  }
}

function handleDevTabDragOver(event) {
  if (!draggedDevTabId.value) return;
  event.dataTransfer.dropEffect = 'move';
}

function handleDevTabDrop(targetTabId) {
  const sourceTabId = draggedDevTabId.value;
  draggedDevTabId.value = null;
  if (!sourceTabId || sourceTabId === targetTabId) return;
  const nextOrder = [...devTabOrder.value];
  const sourceIndex = nextOrder.indexOf(sourceTabId);
  const targetIndex = nextOrder.indexOf(targetTabId);
  if (sourceIndex === -1 || targetIndex === -1) return;
  nextOrder.splice(sourceIndex, 1);
  nextOrder.splice(targetIndex, 0, sourceTabId);
  devTabOrder.value = nextOrder;
}

function handleDevTabDragEnd() {
  draggedDevTabId.value = null;
}

// Move tracking is now handled by parent component

// --- Stats tracking (persistent across sessions) ---
const statsState = ref(loadStats());
function safeDiv(n, d) { return d > 0 ? (n / d) : 0; }
const totalAssists = computed(() => (statsState.value.dunk.assists + statsState.value.twoPt.assists + statsState.value.threePt.assists));
const totalPotentialAssists = computed(() => (
  statsState.value.dunk.potentialAssists
  + statsState.value.twoPt.potentialAssists
  + statsState.value.threePt.potentialAssists
));
const totalViolations = computed(() => (
  Number(statsState.value?.violations?.defensiveLane || 0)
  + Number(statsState.value?.violations?.offensiveThreeSeconds || 0)
));
const totalCompletedPossessions = computed(() => Number(statsState.value?.totalPossessions || 0));
const offensivePossessions = computed(() => Number(statsState.value?.offensivePossessions || 0));
const opponentOffensivePossessions = computed(() => (
  Number(statsState.value?.opponentOffensivePossessions || 0)
));
const ppp = computed(() => safeDiv(statsState.value.points, offensivePossessions.value));
const opponentPpp = computed(() => (
  safeDiv(Number(statsState.value?.opponentPoints || 0), opponentOffensivePossessions.value)
));
const playerCheckPickups = computed(() => (
  statsState.value?.checkPickups?.player || { opportunities: 0, pickups: 0 }
));
const aiCheckPickups = computed(() => (
  statsState.value?.checkPickups?.ai || { opportunities: 0, pickups: 0 }
));
const playerCheckPickupRate = computed(() => (
  safeDiv(playerCheckPickups.value.pickups, playerCheckPickups.value.opportunities) * 100
));
const aiCheckPickupRate = computed(() => (
  safeDiv(aiCheckPickups.value.pickups, aiCheckPickups.value.opportunities) * 100
));
const avgRewardPerEp = computed(() => safeDiv(statsState.value.rewardSum, Math.max(1, statsState.value.episodes)));
const avgEpisodeLen = computed(() => safeDiv(statsState.value.episodeStepsSum, Math.max(1, statsState.value.episodes)));
const totalReboundChances = computed(() => (
  Number(statsState.value?.rebounds?.offensive || 0)
  + Number(statsState.value?.rebounds?.defensive || 0)
));
const overallOrbPct = computed(() => safeDiv(Number(statsState.value?.rebounds?.offensive || 0), totalReboundChances.value) * 100);
const overallDrbPct = computed(() => safeDiv(Number(statsState.value?.rebounds?.defensive || 0), totalReboundChances.value) * 100);
const reboundDiag = computed(() => statsState.value?.reboundDiagnostics || {});
const reboundResolvedParams = computed(() => reboundDiag.value?.resolvedParams || {});
const reboundEligibilityDiag = computed(() => reboundDiag.value?.eligibility || {});
const reboundEligibilityAttempts = computed(() => Number(reboundEligibilityDiag.value?.attempts || 0));
const reboundGlobalContestRate = computed(() => Number(reboundDiag.value?.globalContestRate || 0) * 100);
const reboundAvgEligiblePlayers = computed(() => safeDiv(Number(reboundEligibilityDiag.value?.eligible_players_sum || 0), reboundEligibilityAttempts.value));
const reboundAvgEligibleOffense = computed(() => safeDiv(Number(reboundEligibilityDiag.value?.eligible_offense_sum || 0), reboundEligibilityAttempts.value));
const reboundAvgEligibleDefense = computed(() => safeDiv(Number(reboundEligibilityDiag.value?.eligible_defense_sum || 0), reboundEligibilityAttempts.value));
const reboundAvgEligibleSkill = computed(() => safeDiv(Number(reboundEligibilityDiag.value?.eligible_skill_sum || 0), Number(reboundEligibilityDiag.value?.eligible_players_sum || 0)));
const reboundAvgEligibleOffenseSkill = computed(() => safeDiv(Number(reboundEligibilityDiag.value?.eligible_offense_skill_sum || 0), Number(reboundEligibilityDiag.value?.eligible_offense_sum || 0)));
const reboundAvgEligibleDefenseSkill = computed(() => safeDiv(Number(reboundEligibilityDiag.value?.eligible_defense_skill_sum || 0), Number(reboundEligibilityDiag.value?.eligible_defense_sum || 0)));
function reboundEligibleAverageForRole(role, key) {
  const prefix = role === 'defense' ? 'eligible_defense' : 'eligible_offense';
  const denom = Number(reboundEligibilityDiag.value?.[`${prefix}_sum`] || 0);
  return safeDiv(Number(reboundEligibilityDiag.value?.[`${prefix}_${key}_sum`] || 0), denom);
}
const reboundEligibleLogitRows = computed(() => [
  {
    key: 'target',
    label: 'Target dist logit',
    offense: reboundEligibleAverageForRole('offense', 'target_logit'),
    defense: reboundEligibleAverageForRole('defense', 'target_logit'),
  },
  {
    key: 'basket',
    label: 'Basket pos logit',
    offense: reboundEligibleAverageForRole('offense', 'basket_logit'),
    defense: reboundEligibleAverageForRole('defense', 'basket_logit'),
  },
  {
    key: 'skill',
    label: 'Skill logit',
    offense: reboundEligibleAverageForRole('offense', 'skill_logit'),
    defense: reboundEligibleAverageForRole('defense', 'skill_logit'),
  },
  {
    key: 'total',
    label: 'Total logit',
    offense: reboundEligibleAverageForRole('offense', 'total_logit'),
    defense: reboundEligibleAverageForRole('defense', 'total_logit'),
  },
]);
const reboundWinnerProbAttempts = computed(() => Number(reboundEligibilityDiag.value?.winner_prob_attempts || 0));
const reboundAvgOffenseWinnerProb = computed(() => safeDiv(Number(reboundEligibilityDiag.value?.offense_winner_prob_sum || 0), reboundWinnerProbAttempts.value) * 100);
const reboundAvgDefenseWinnerProb = computed(() => safeDiv(Number(reboundEligibilityDiag.value?.defense_winner_prob_sum || 0), reboundWinnerProbAttempts.value) * 100);
const reboundLocalMixedRate = computed(() => safeDiv(Number(reboundEligibilityDiag.value?.local_mixed_attempts || 0), reboundEligibilityAttempts.value) * 100);
const reboundLocalOffenseOnlyRate = computed(() => safeDiv(Number(reboundEligibilityDiag.value?.local_offense_only_attempts || 0), reboundEligibilityAttempts.value) * 100);
const reboundLocalDefenseOnlyRate = computed(() => safeDiv(Number(reboundEligibilityDiag.value?.local_defense_only_attempts || 0), reboundEligibilityAttempts.value) * 100);
const reboundTargetDistanceCount = computed(() => Number(statsState.value?.rebounds?.targetDistanceCount || 0));
const postOrbSampleCount = computed(() => Number(statsState.value?.rebounds?.postOrbSamples || 0));
const postOrbPoints = computed(() => Number(statsState.value?.rebounds?.postOrbPoints || 0));
const avgPostOrbPoints = computed(() => safeDiv(postOrbPoints.value, postOrbSampleCount.value));
const postOrbValueSampleCount = computed(() => Number(statsState.value?.rebounds?.postOrbValueSamples || 0));
const postOrbConsensusValue = computed(() => Number(statsState.value?.rebounds?.postOrbConsensusValue || 0));
const avgPostOrbConsensusValue = computed(() => safeDiv(postOrbConsensusValue.value, postOrbValueSampleCount.value));
const postOrbOffenseValue = computed(() => Number(statsState.value?.rebounds?.postOrbOffenseValue || 0));
const avgPostOrbOffenseValue = computed(() => safeDiv(postOrbOffenseValue.value, postOrbValueSampleCount.value));
const postOrbDefenseValue = computed(() => Number(statsState.value?.rebounds?.postOrbDefenseValue || 0));
const avgPostOrbDefenseValue = computed(() => safeDiv(postOrbDefenseValue.value, postOrbValueSampleCount.value));
const postOrbShapedReturnSampleCount = computed(() => Number(statsState.value?.rebounds?.postOrbShapedReturnSamples || 0));
const postOrbConsensusShapedReturn = computed(() => Number(statsState.value?.rebounds?.postOrbConsensusShapedReturn || 0));
const avgPostOrbConsensusShapedReturn = computed(() => safeDiv(postOrbConsensusShapedReturn.value, postOrbShapedReturnSampleCount.value));
const postOrbOffenseShapedReturn = computed(() => Number(statsState.value?.rebounds?.postOrbOffenseShapedReturn || 0));
const avgPostOrbOffenseShapedReturn = computed(() => safeDiv(postOrbOffenseShapedReturn.value, postOrbShapedReturnSampleCount.value));
const postOrbDefenseShapedReturn = computed(() => Number(statsState.value?.rebounds?.postOrbDefenseShapedReturn || 0));
const avgPostOrbDefenseShapedReturn = computed(() => safeDiv(postOrbDefenseShapedReturn.value, postOrbShapedReturnSampleCount.value));
const postOrbCriticReturnGap = computed(() => avgPostOrbConsensusValue.value - avgPostOrbConsensusShapedReturn.value);
const valueDiag = computed(() => statsState.value?.valueDiagnostics || {});
const valueDiagSampleCount = computed(() => Number(valueDiag.value?.sample_count || 0));
const valueDiagSource = computed(() => (valueDiagSampleCount.value > 0 ? 'native JAX eval' : 'unavailable'));
const valueDiagRows = computed(() => [
  { key: 'source', label: 'Source', value: valueDiagSource.value },
  { key: 'sample_count', label: 'Value samples', value: String(valueDiagSampleCount.value) },
  { key: 'completed_episode_count', label: 'Completed episodes', value: String(Number(valueDiag.value?.completed_episode_count || 0)) },
  { key: 'discount_gamma', label: 'Gamma', value: formatDebugNumber(valueDiag.value?.discount_gamma, 3) },
  { key: 'task_reward_scale', label: 'Task reward scale', value: formatDebugNumber(valueDiag.value?.task_reward_scale, 3) },
  { key: 'phi_beta', label: 'Phi beta', value: formatDebugNumber(valueDiag.value?.phi_beta, 3) },
  { key: 'includes_training_intent_bonus', label: 'Eval return includes intent bonus', value: valueDiag.value?.includes_training_intent_bonus ? 'Yes' : 'No' },
  { key: 'offense_value_mean', label: 'Mean Vo', value: formatDebugNumber(valueDiag.value?.offense_value_mean, 3) },
  { key: 'defense_value_mean', label: 'Mean Vd', value: formatDebugNumber(valueDiag.value?.defense_value_mean, 3) },
  { key: 'value_sum_mean', label: 'Mean Vo+Vd', value: formatDebugNumber(valueDiag.value?.value_sum_mean, 3) },
  { key: 'value_sum_abs_mean', label: 'Mean |Vo+Vd|', value: formatDebugNumber(valueDiag.value?.value_sum_abs_mean, 3) },
  { key: 'offense_return_mean', label: 'Mean OFF return', value: formatDebugNumber(valueDiag.value?.offense_return_mean, 3) },
  { key: 'defense_return_mean', label: 'Mean DEF return', value: formatDebugNumber(valueDiag.value?.defense_return_mean, 3) },
  { key: 'return_sum_mean', label: 'Mean return sum', value: formatDebugNumber(valueDiag.value?.return_sum_mean, 3) },
  { key: 'offense_value_bias_mean', label: 'OFF value bias', value: formatDebugNumber(valueDiag.value?.offense_value_bias_mean, 3) },
  { key: 'defense_value_bias_mean', label: 'DEF value bias', value: formatDebugNumber(valueDiag.value?.defense_value_bias_mean, 3) },
  { key: 'offense_value_mae', label: 'OFF value MAE', value: formatDebugNumber(valueDiag.value?.offense_value_mae, 3) },
  { key: 'defense_value_mae', label: 'DEF value MAE', value: formatDebugNumber(valueDiag.value?.defense_value_mae, 3) },
]);
const spatialDiag = computed(() => statsState.value?.spatialDiagnostics || {});
const spatialLiveStepCount = computed(() => Number(spatialDiag.value?.liveStepCount || 0));
function spatialDiagTooltip(key) {
  const descriptions = {
    live_steps: 'Live-play environment steps included in these spatial averages.',
    all_players: 'Mean hex distance over every unordered player pair. Lower values indicate the whole court has compressed.',
    offense_teammates: 'Mean hex distance over all active-offense teammate pairs.',
    defense_teammates: 'Mean hex distance over all active-defense teammate pairs.',
    boundary: 'Fraction of players occupying an outer boundary cell during live play.',
    corner: 'Fraction of players occupying a corner-zone cell during live play.',
    ball_handler_distance: 'Mean distance from the current ball handler to the nearest defender.',
    ball_handler_pressure: 'Fraction of ball-handler samples with a defender inside the configured pressure distance.',
    offense_coverage: 'For each offensive player, find the nearest defender, then average those distances.',
    unguarded_offense: 'Fraction of offensive players more than two hexes from every defender.',
    centroid_distance: 'Hex distance between the mean axial positions of the active offense and defense.',
  };
  return descriptions[key] || descriptions.live_steps;
}
const spatialDiagRows = computed(() => [
  {
    key: 'live_steps',
    label: 'Live-play samples',
    value: String(spatialLiveStepCount.value),
  },
  {
    key: 'all_players',
    label: 'All-player pair distance',
    value: `${formatDebugNumber(spatialDiag.value?.meanAllPlayerPairDistance, 2)} hex`,
  },
  {
    key: 'offense_teammates',
    label: 'OFF teammate distance',
    value: `${formatDebugNumber(spatialDiag.value?.meanOffenseTeammatePairDistance, 2)} hex`,
  },
  {
    key: 'defense_teammates',
    label: 'DEF teammate distance',
    value: `${formatDebugNumber(spatialDiag.value?.meanDefenseTeammatePairDistance, 2)} hex`,
  },
  {
    key: 'boundary',
    label: 'Boundary occupancy',
    value: formatDebugProb(spatialDiag.value?.meanBoundaryPlayerFraction),
  },
  {
    key: 'corner',
    label: 'Corner-zone occupancy',
    value: formatDebugProb(spatialDiag.value?.meanCornerPlayerFraction),
  },
  {
    key: 'ball_handler_distance',
    label: 'Ball handler to nearest DEF',
    value: `${formatDebugNumber(spatialDiag.value?.meanBallHandlerNearestDefenderDistance, 2)} hex`,
  },
  {
    key: 'ball_handler_pressure',
    label: 'Ball handler pressured',
    value: formatDebugProb(spatialDiag.value?.ballHandlerPressureRate),
  },
  {
    key: 'offense_coverage',
    label: 'OFF to nearest DEF',
    value: `${formatDebugNumber(spatialDiag.value?.meanOffenseNearestDefenderDistance, 2)} hex`,
  },
  {
    key: 'unguarded_offense',
    label: 'OFF players unguarded',
    value: formatDebugProb(spatialDiag.value?.meanUnguardedOffenseFraction),
  },
  {
    key: 'centroid_distance',
    label: 'Team centroid distance',
    value: `${formatDebugNumber(spatialDiag.value?.meanTeamCentroidDistance, 2)} hex`,
  },
]);
const actionModeMatrix = computed(() => statsState.value?.actionModeMatrix || {});
const actionModeMatrixRows = computed(() => {
  const cells = actionModeMatrix.value?.cells;
  if (!cells || typeof cells !== 'object') return [];
  return Object.entries(cells).map(([key, cell]) => ({
    key,
    label: `${teamNames.value.player} ${cell?.player_action_mode || '?'} · ${teamNames.value.ai} ${cell?.ai_action_mode || '?'}`,
    record: `${Number(cell?.player_wins || 0)}-${Number(cell?.ties || 0)}-${Number(cell?.player_losses || 0)}`,
    margin: formatDebugNumber(cell?.completed_margin_mean, 2),
    playerPpp: formatDebugNumber(cell?.user_points_per_completed_offensive_possession ?? cell?.user_points_per_possession, 2),
    aiPpp: formatDebugNumber(cell?.opponent_points_per_completed_offensive_possession ?? cell?.opponent_points_per_possession, 2),
    pressure: formatDebugProb(cell?.live_ball_handler_pressure_rate),
    centroid: formatDebugNumber(cell?.mean_live_team_centroid_distance, 2),
  }));
});
const avgOffenseReboundTargetDistance = computed(() => (
  safeDiv(Number(statsState.value?.rebounds?.targetDistanceSumOffense || 0), reboundTargetDistanceCount.value)
));
const avgDefenseReboundTargetDistance = computed(() => (
  safeDiv(Number(statsState.value?.rebounds?.targetDistanceSumDefense || 0), reboundTargetDistanceCount.value)
));

function ensureStatsDiagnosticFields(target) {
  if (!target || typeof target !== 'object') return;
  target.points = Number(target.points || 0);
  target.opponentPoints = Number(target.opponentPoints || 0);
  target.totalPossessions = Number(target.totalPossessions || 0);
  target.offensivePossessions = Number(target.offensivePossessions || 0);
  target.opponentOffensivePossessions = Number(target.opponentOffensivePossessions || 0);
  ensureCheckPickupStats(target);
  if (!target.intentSelectionCounts || typeof target.intentSelectionCounts !== 'object') {
    target.intentSelectionCounts = {};
  }
  target.intentInactiveCount = Number(target.intentInactiveCount || 0);
  if (!target.turnoverReasons || typeof target.turnoverReasons !== 'object') {
    target.turnoverReasons = {};
  }
  if (!target.rebounds || typeof target.rebounds !== 'object') {
    target.rebounds = {};
  }
  target.rebounds.offensive = Number(target.rebounds.offensive || 0);
  target.rebounds.defensive = Number(target.rebounds.defensive || 0);
  target.rebounds.targetDistanceSumOffense = Number(target.rebounds.targetDistanceSumOffense || 0);
  target.rebounds.targetDistanceSumDefense = Number(target.rebounds.targetDistanceSumDefense || 0);
  target.rebounds.targetDistanceCount = Number(target.rebounds.targetDistanceCount || 0);
  target.rebounds.postOrbSamples = Number(target.rebounds.postOrbSamples || 0);
  target.rebounds.postOrbPoints = Number(target.rebounds.postOrbPoints || 0);
  target.rebounds.postOrbValueSamples = Number(target.rebounds.postOrbValueSamples || 0);
  target.rebounds.postOrbConsensusValue = Number(target.rebounds.postOrbConsensusValue || 0);
  target.rebounds.postOrbOffenseValue = Number(target.rebounds.postOrbOffenseValue || 0);
  target.rebounds.postOrbDefenseValue = Number(target.rebounds.postOrbDefenseValue || 0);
  target.rebounds.postOrbShapedReturnSamples = Number(target.rebounds.postOrbShapedReturnSamples || 0);
  target.rebounds.postOrbConsensusShapedReturn = Number(target.rebounds.postOrbConsensusShapedReturn || 0);
  target.rebounds.postOrbOffenseShapedReturn = Number(target.rebounds.postOrbOffenseShapedReturn || 0);
  target.rebounds.postOrbDefenseShapedReturn = Number(target.rebounds.postOrbDefenseShapedReturn || 0);
  if (!target.rebounds.byPlayer || typeof target.rebounds.byPlayer !== 'object') {
    target.rebounds.byPlayer = {};
  }
  if (!target.rebounds.byPlayerOffensive || typeof target.rebounds.byPlayerOffensive !== 'object') {
    target.rebounds.byPlayerOffensive = { ...(target.rebounds.byPlayer || {}) };
  }
  if (!target.rebounds.byPlayerDefensive || typeof target.rebounds.byPlayerDefensive !== 'object') {
    target.rebounds.byPlayerDefensive = {};
  }
  for (const key of ['byPlayer', 'byPlayerOffensive', 'byPlayerDefensive']) {
    for (const [pid, count] of Object.entries(target.rebounds[key] || {})) {
      target.rebounds[key][String(pid)] = Number(count || 0);
    }
  }
  if (!target.actionMix || typeof target.actionMix !== 'object') {
    target.actionMix = {};
  }
  if (!target.rewardBreakdown || typeof target.rewardBreakdown !== 'object') {
    target.rewardBreakdown = {};
  }
  target.actionMix.noop = Number(target.actionMix.noop || 0);
  target.actionMix.move = Number(target.actionMix.move || 0);
  target.actionMix.shoot = Number(target.actionMix.shoot || 0);
  target.actionMix.pass = Number(target.actionMix.pass || 0);
  target.actionMix.other = Number(target.actionMix.other || 0);
  target.actionMix.total = Number(target.actionMix.total || 0);
  if (!target.actionMixHolder || typeof target.actionMixHolder !== 'object') {
    target.actionMixHolder = {};
  }
  target.actionMixHolder.noop = Number(target.actionMixHolder.noop || 0);
  target.actionMixHolder.move = Number(target.actionMixHolder.move || 0);
  target.actionMixHolder.shoot = Number(target.actionMixHolder.shoot || 0);
  target.actionMixHolder.pass = Number(target.actionMixHolder.pass || 0);
  target.actionMixHolder.other = Number(target.actionMixHolder.other || 0);
  target.actionMixHolder.total = Number(target.actionMixHolder.total || 0);
  target.rewardBreakdown.totalReward = Number(target.rewardBreakdown.totalReward || 0);
  target.rewardBreakdown.expectedPoints = Number(target.rewardBreakdown.expectedPoints || 0);
  target.rewardBreakdown.passReward = Number(target.rewardBreakdown.passReward || 0);
  target.rewardBreakdown.violationReward = Number(target.rewardBreakdown.violationReward || 0);
  target.rewardBreakdown.assistPotential = Number(target.rewardBreakdown.assistPotential || 0);
  target.rewardBreakdown.assistFullBonus = Number(target.rewardBreakdown.assistFullBonus || 0);
  target.rewardBreakdown.phiShaping = Number(target.rewardBreakdown.phiShaping || 0);
  target.rewardBreakdown.unexplained = Number(target.rewardBreakdown.unexplained || 0);
  if (!target.selectorDiagnostics || typeof target.selectorDiagnostics !== "object") {
    target.selectorDiagnostics = {};
  }
  target.selectorDiagnostics.source = String(target.selectorDiagnostics.source || "intent_fallback");
  target.selectorDiagnostics.enabled = Boolean(target.selectorDiagnostics.enabled);
  target.selectorDiagnostics.mode = String(target.selectorDiagnostics.mode || "");
  target.selectorDiagnostics.appliedEpisodeStarts = Number(target.selectorDiagnostics.appliedEpisodeStarts || 0);
  target.selectorDiagnostics.rawProbCount = Number(target.selectorDiagnostics.rawProbCount || 0);
  target.selectorDiagnostics.meanRawMaxProb = Number(target.selectorDiagnostics.meanRawMaxProb || 0);
  target.selectorDiagnostics.meanRawProbs = Array.isArray(target.selectorDiagnostics.meanRawProbs)
    ? target.selectorDiagnostics.meanRawProbs.map((v) => Number(v) || 0)
    : [];
  target.selectorDiagnostics.sampleCounts = target.selectorDiagnostics.sampleCounts || {};
  target.selectorDiagnostics.argmaxCounts = target.selectorDiagnostics.argmaxCounts || {};
  if (!target.reboundDiagnostics || typeof target.reboundDiagnostics !== "object") {
    target.reboundDiagnostics = {};
  }
  target.reboundDiagnostics.globalContestRate = Number(target.reboundDiagnostics.globalContestRate || 0);
  target.reboundDiagnostics.totalGlobalContests = Number(target.reboundDiagnostics.totalGlobalContests || 0);
  target.reboundDiagnostics.eligibility = (
    target.reboundDiagnostics.eligibility
    && typeof target.reboundDiagnostics.eligibility === "object"
  ) ? target.reboundDiagnostics.eligibility : {};
  target.reboundDiagnostics.resolvedParams = (
    target.reboundDiagnostics.resolvedParams
    && typeof target.reboundDiagnostics.resolvedParams === "object"
  ) ? target.reboundDiagnostics.resolvedParams : {};
  target.valueDiagnostics = (
    target.valueDiagnostics
    && typeof target.valueDiagnostics === "object"
  ) ? target.valueDiagnostics : {};
  if (!target.spatialDiagnostics || typeof target.spatialDiagnostics !== 'object') {
    target.spatialDiagnostics = {};
  }
  target.spatialDiagnostics.liveStepCount = Number(
    target.spatialDiagnostics.liveStepCount || 0,
  );
  target.spatialDiagnostics.meanAllPlayerPairDistance = Number(
    target.spatialDiagnostics.meanAllPlayerPairDistance || 0,
  );
  target.spatialDiagnostics.meanOffenseTeammatePairDistance = Number(
    target.spatialDiagnostics.meanOffenseTeammatePairDistance || 0,
  );
  target.spatialDiagnostics.meanDefenseTeammatePairDistance = Number(
    target.spatialDiagnostics.meanDefenseTeammatePairDistance || 0,
  );
  target.spatialDiagnostics.meanBoundaryPlayerFraction = Number(
    target.spatialDiagnostics.meanBoundaryPlayerFraction || 0,
  );
  target.spatialDiagnostics.meanCornerPlayerFraction = Number(
    target.spatialDiagnostics.meanCornerPlayerFraction || 0,
  );
  target.spatialDiagnostics.ballHandlerSampleCount = Number(
    target.spatialDiagnostics.ballHandlerSampleCount || 0,
  );
  target.spatialDiagnostics.meanBallHandlerNearestDefenderDistance = Number(
    target.spatialDiagnostics.meanBallHandlerNearestDefenderDistance || 0,
  );
  target.spatialDiagnostics.ballHandlerPressureRate = Number(
    target.spatialDiagnostics.ballHandlerPressureRate || 0,
  );
  target.spatialDiagnostics.meanOffenseNearestDefenderDistance = Number(
    target.spatialDiagnostics.meanOffenseNearestDefenderDistance || 0,
  );
  target.spatialDiagnostics.meanUnguardedOffenseFraction = Number(
    target.spatialDiagnostics.meanUnguardedOffenseFraction || 0,
  );
  target.spatialDiagnostics.meanTeamCentroidDistance = Number(
    target.spatialDiagnostics.meanTeamCentroidDistance || 0,
  );
  if (!target.actionModeMatrix || typeof target.actionModeMatrix !== 'object') {
    target.actionModeMatrix = { enabled: false, cells: {} };
  }
  target.actionModeMatrix.cells = (
    target.actionModeMatrix.cells && typeof target.actionModeMatrix.cells === 'object'
  ) ? target.actionModeMatrix.cells : {};
}

ensureStatsDiagnosticFields(statsState.value);

function normalizeTurnoverReason(reason) {
  const key = String(reason || 'unknown');
  if (key === 'shot_clock') return 'shot_clock_violation';
  return key;
}

function getReboundEntries(results) {
  if (!results) return [];
  if (Array.isArray(results)) {
    return results.filter((entry) => entry && entry.attempt !== false);
  }
  if (typeof results !== 'object') return [];
  const entries = Array.isArray(results.rebounds) && results.rebounds.length > 0
    ? results.rebounds
    : (results.rebound ? [results.rebound] : []);
  return entries.filter((entry) => entry && entry.attempt !== false);
}

function getReboundWinnerId(rebound) {
  const raw = rebound?.winner ?? rebound?.winner_player_id ?? rebound?.player_id;
  const winner = Number(raw);
  return Number.isFinite(winner) && winner >= 0 ? winner : null;
}

function addReboundStats(target, results) {
  if (!target || typeof target !== 'object') return;
  if (!target.rebounds || typeof target.rebounds !== 'object') {
    target.rebounds = {
      offensive: 0,
      defensive: 0,
      byPlayer: {},
      byPlayerOffensive: {},
      byPlayerDefensive: {},
      targetDistanceSumOffense: 0,
      targetDistanceSumDefense: 0,
      targetDistanceCount: 0,
      postOrbSamples: 0,
      postOrbPoints: 0,
      postOrbValueSamples: 0,
      postOrbConsensusValue: 0,
      postOrbOffenseValue: 0,
      postOrbDefenseValue: 0,
      postOrbShapedReturnSamples: 0,
      postOrbConsensusShapedReturn: 0,
      postOrbOffenseShapedReturn: 0,
      postOrbDefenseShapedReturn: 0,
    };
  }
  target.rebounds.targetDistanceSumOffense = Number(target.rebounds.targetDistanceSumOffense || 0);
  target.rebounds.targetDistanceSumDefense = Number(target.rebounds.targetDistanceSumDefense || 0);
  target.rebounds.targetDistanceCount = Number(target.rebounds.targetDistanceCount || 0);
  target.rebounds.postOrbSamples = Number(target.rebounds.postOrbSamples || 0);
  target.rebounds.postOrbPoints = Number(target.rebounds.postOrbPoints || 0);
  target.rebounds.postOrbValueSamples = Number(target.rebounds.postOrbValueSamples || 0);
  target.rebounds.postOrbConsensusValue = Number(target.rebounds.postOrbConsensusValue || 0);
  target.rebounds.postOrbOffenseValue = Number(target.rebounds.postOrbOffenseValue || 0);
  target.rebounds.postOrbDefenseValue = Number(target.rebounds.postOrbDefenseValue || 0);
  target.rebounds.postOrbShapedReturnSamples = Number(target.rebounds.postOrbShapedReturnSamples || 0);
  target.rebounds.postOrbConsensusShapedReturn = Number(target.rebounds.postOrbConsensusShapedReturn || 0);
  target.rebounds.postOrbOffenseShapedReturn = Number(target.rebounds.postOrbOffenseShapedReturn || 0);
  target.rebounds.postOrbDefenseShapedReturn = Number(target.rebounds.postOrbDefenseShapedReturn || 0);
  if (!target.rebounds.byPlayer || typeof target.rebounds.byPlayer !== 'object') {
    target.rebounds.byPlayer = {};
  }
  if (!target.rebounds.byPlayerOffensive || typeof target.rebounds.byPlayerOffensive !== 'object') {
    target.rebounds.byPlayerOffensive = { ...(target.rebounds.byPlayer || {}) };
  }
  if (!target.rebounds.byPlayerDefensive || typeof target.rebounds.byPlayerDefensive !== 'object') {
    target.rebounds.byPlayerDefensive = {};
  }
  for (const rebound of getReboundEntries(results)) {
    const winner = getReboundWinnerId(rebound);
    if (rebound.offensive) {
      target.rebounds.offensive = Number(target.rebounds.offensive || 0) + 1;
      if (winner !== null) {
        const key = String(winner);
        target.rebounds.byPlayer[key] = Number(target.rebounds.byPlayer[key] || 0) + 1;
        target.rebounds.byPlayerOffensive[key] = Number(target.rebounds.byPlayerOffensive[key] || 0) + 1;
      }
    } else if (rebound.defensive) {
      target.rebounds.defensive = Number(target.rebounds.defensive || 0) + 1;
      if (winner !== null) {
        const key = String(winner);
        target.rebounds.byPlayerDefensive[key] = Number(target.rebounds.byPlayerDefensive[key] || 0) + 1;
      }
    }
    const offenseTargetDistance = Number(rebound.offense_avg_distance_to_target);
    const defenseTargetDistance = Number(rebound.defense_avg_distance_to_target);
    if (Number.isFinite(offenseTargetDistance) && Number.isFinite(defenseTargetDistance)) {
      target.rebounds.targetDistanceSumOffense += offenseTargetDistance;
      target.rebounds.targetDistanceSumDefense += defenseTargetDistance;
      target.rebounds.targetDistanceCount += 1;
    }
  }
}

function formatTurnoverReason(reason) {
  const key = normalizeTurnoverReason(reason);
  const map = {
    intercepted: 'Intercepted',
    steal: 'Intercepted',
    defender_pressure: 'Pressure',
    pass_out_of_bounds: 'Pass OOB',
    move_out_of_bounds: 'Move OOB',
    offensive_three_seconds: 'Offensive 3-second violation',
    shot_clock_violation: 'Shot Clock',
  };
  return map[key] || key;
}

function getTurnoverReasonTooltip(reason) {
  const key = normalizeTurnoverReason(reason);
  const map = {
    intercepted: 'A defender intercepted a pass before it reached the target.',
    steal: 'Legacy label for an intercepted pass turnover.',
    defender_pressure: 'The ball handler turned it over due to defender pressure probability.',
    pass_out_of_bounds: 'The selected pass trajectory went out of bounds.',
    move_out_of_bounds: 'The ball handler moved out of bounds.',
    offensive_three_seconds: 'An offensive player stayed in the lane longer than the 3-second limit.',
    shot_clock_violation: 'Possession ended because the shot clock expired. This is a team turnover and is not attributed to an individual offensive player.',
  };
  return map[key] || 'Turnover category reported by the environment.';
}

function getActionMixTooltip(key) {
  const map = {
    noop: 'Player selected NOOP (no action this step).',
    move: 'Player selected one of the six movement directions.',
    shoot: 'Player selected SHOOT.',
    pass: 'Player selected a PASS action.',
    other: 'Any non-standard action id outside NOOP/MOVE/SHOOT/PASS buckets.',
  };
  return map[String(key)] || 'Action category count and rate over evaluated decisions.';
}

function getRewardBreakdownTooltip(key) {
  const map = {
    totalReward: 'Sum of all user-team rewards across evaluated episodes.',
    expectedPoints: 'Shot reward component paid by the env. With rebounding this may be actual points or terminal-shot EP, depending on reward mode.',
    passReward: 'Reward term from successful passes.',
    assistPotential: 'Potential-assist shaping reward component.',
    assistFullBonus: 'Full-assist bonus reward component.',
    violationReward: 'Reward term from defensive-lane violations.',
    phiShaping: 'Potential-based shaping component (if phi shaping is enabled).',
    unexplained: 'Residual: totalReward minus tracked components.',
  };
  return map[String(key)] || 'Reward component contribution.';
}

const turnoverReasonRows = computed(() => {
  const counts = {};
  for (const [reason, count] of Object.entries(statsState.value?.turnoverReasons || {})) {
    const key = normalizeTurnoverReason(reason);
    counts[key] = Number(counts[key] || 0) + Number(count || 0);
  }
  const rows = Object.entries(counts).map(([reason, count]) => ({
    reason,
    label: formatTurnoverReason(reason),
    count: Number(count || 0),
  }));
  rows.sort((a, b) => b.count - a.count);
  return rows;
});

const shotClockViolationCount = computed(() => Number(
  statsState.value?.turnoverReasons?.shot_clock_violation || 0
) + Number(
  statsState.value?.turnoverReasons?.shot_clock || 0
));

function buildActionMixRows(mix) {
  const total = Number(mix?.total || 0);
  const asRow = (key, label) => {
    const count = Number(mix?.[key] || 0);
    return {
      key,
      label,
      count,
      rate: total > 0 ? (count / total) * 100 : 0,
    };
  };
  return {
    total,
    rows: [
      asRow('noop', 'NOOP'),
      asRow('move', 'MOVE'),
      asRow('shoot', 'SHOOT'),
      asRow('pass', 'PASS'),
      asRow('other', 'OTHER'),
    ],
  };
}

const actionMixRows = computed(() => buildActionMixRows(statsState.value?.actionMix || {}));
const holderActionMixRows = computed(() => buildActionMixRows(statsState.value?.actionMixHolder || {}));

const intentSelectionRows = computed(() => {
  const raw = statsState.value?.intentSelectionCounts || {};
  const rows = Object.entries(raw)
    .map(([intent, count]) => ({
      intent: Number(intent),
      label: formatPlayLabel(Number(intent), props.gameState?.play_name_map),
      count: Number(count || 0),
    }))
    .filter((row) => Number.isFinite(row.intent))
    .sort((a, b) => a.intent - b.intent);
  return {
    rows,
    inactiveCount: Number(statsState.value?.intentInactiveCount || 0),
    total: rows.reduce((acc, row) => acc + row.count, 0) + Number(statsState.value?.intentInactiveCount || 0),
  };
});

const selectorEvalDiagnostics = computed(() => {
  const diag = statsState.value?.selectorDiagnostics || {};
  const meanRawProbs = Array.isArray(diag.meanRawProbs) ? diag.meanRawProbs : [];
  const rawRows = meanRawProbs
    .map((prob, intent) => ({
      intent,
      label: formatPlayLabel(intent, props.gameState?.play_name_map),
      prob: Number(prob || 0),
      argmaxCount: Number(diag.argmaxCounts?.[String(intent)] || 0),
      sampleCount: Number(diag.sampleCounts?.[String(intent)] || 0),
    }))
    .sort((a, b) => b.prob - a.prob);
  return {
    source: String(diag.source || "intent_fallback"),
    enabled: Boolean(diag.enabled),
    specEnabled: Boolean(diag.specEnabled),
    configEnabled: Boolean(diag.configEnabled),
    configMode: String(diag.configMode || ""),
    disabledReason: String(diag.disabledReason || ""),
    mode: String(diag.mode || ""),
    appliedEpisodeStarts: Number(diag.appliedEpisodeStarts || 0),
    rawProbCount: Number(diag.rawProbCount || 0),
    meanRawMaxProb: Number(diag.meanRawMaxProb || 0),
    rawRows,
  };
});

const rewardBreakdownRows = computed(() => {
  const rb = statsState.value?.rewardBreakdown || {};
  return [
    { key: 'totalReward', label: 'Total reward', value: Number(rb.totalReward || 0) },
    { key: 'expectedPoints', label: 'Shot reward', value: Number(rb.expectedPoints || 0) },
    { key: 'passReward', label: 'Pass reward', value: Number(rb.passReward || 0) },
    { key: 'assistPotential', label: 'Potential assist', value: Number(rb.assistPotential || 0) },
    { key: 'assistFullBonus', label: 'Full assist bonus', value: Number(rb.assistFullBonus || 0) },
    { key: 'violationReward', label: 'Violation reward', value: Number(rb.violationReward || 0) },
    { key: 'phiShaping', label: 'Phi shaping', value: Number(rb.phiShaping || 0) },
    { key: 'unexplained', label: 'Unexplained', value: Number(rb.unexplained || 0) },
  ];
});

const selectedShotChartTarget = ref('team');
const offensePlayerIdsForStats = computed(() => {
  const fromEval = Object.keys(props.perPlayerEvalStats || {}).map((k) => Number(k)).filter((n) => !Number.isNaN(n));
  if (fromEval.length > 0) {
    const offense = props.gameState?.offense_ids || [];
    if (Array.isArray(offense) && offense.length > 0) {
      return fromEval.filter((pid) => offense.includes(pid)).sort((a, b) => a - b);
    }
    return fromEval.sort((a, b) => a - b);
  }
  const offense = props.gameState?.offense_ids || [];
  return Array.isArray(offense) ? offense.map(Number) : [];
});

const defensePlayerIdsForStats = computed(() => {
  const defense = props.gameState?.defense_ids || [];
  return Array.isArray(defense) ? defense.map(Number).filter((pid) => Number.isFinite(pid)) : [];
});


function aggregatePlayerStats(entries) {
  const base = {
    shots: 0,
    makes: 0,
    assists: 0,
    potential_assists: 0,
    turnovers: 0,
    steals: 0,
    blocks: 0,
    points: 0,
    offensive_rebounds: 0,
    defensive_rebounds: 0,
    rebound_chances: 0,
    rebound_target_distance_sum: 0,
    rebound_target_distance_count: 0,
    shot_types: { dunk: [0, 0], two: [0, 0], three: [0, 0] },
    shot_chart: {},
  };
  entries.forEach((entry) => {
    if (!entry) return;
    base.shots += Number(entry.shots || 0);
    base.makes += Number(entry.makes || 0);
    base.assists += Number(entry.assists || 0);
    base.potential_assists += Number(entry.potential_assists || 0);
    base.turnovers += Number(entry.turnovers || 0);
    base.steals += Number(entry.steals || 0);
    base.blocks += Number(entry.blocks || 0);
    base.points += Number(entry.points || 0);
    base.offensive_rebounds += Number(entry.offensive_rebounds || 0);
    base.defensive_rebounds += Number(entry.defensive_rebounds || 0);
    base.rebound_chances = Math.max(base.rebound_chances, Number(entry.rebound_chances || 0));
    base.rebound_target_distance_sum += Number(entry.rebound_target_distance_sum || 0);
    base.rebound_target_distance_count += Number(entry.rebound_target_distance_count || 0);
    const st = entry.shot_types || {};
    ['dunk', 'two', 'three'].forEach((k) => {
      const vals = st[k] || [0, 0];
      base.shot_types[k][0] += Number(vals[0] || 0);
      base.shot_types[k][1] += Number(vals[1] || 0);
    });
    const chart = entry.shot_chart || {};
    Object.entries(chart).forEach(([loc, vals]) => {
      const target = base.shot_chart[loc] || [0, 0];
      target[0] += Number((vals || [])[0] || 0);
      target[1] += Number((vals || [])[1] || 0);
      base.shot_chart[loc] = target;
    });
  });
  return base;
}

function getShotTypePair(shotTypes, key) {
  const vals = shotTypes?.[key] || [0, 0];
  return {
    att: Number(vals[0] || 0),
    mk: Number(vals[1] || 0),
  };
}

function buildEvalAggregateRow(entry) {
  const shotTypes = entry?.shot_types || { dunk: [0, 0], two: [0, 0], three: [0, 0] };
  const assistByType = entry?.assist_full_by_type || {};
  const dunk = getShotTypePair(shotTypes, 'dunk');
  const two = getShotTypePair(shotTypes, 'two');
  const three = getShotTypePair(shotTypes, 'three');
  const attempts = Number(entry?.shots || 0);
  const makes = Number(entry?.makes || 0);
  const episodes = Number(entry?.episodes || 0);
  const points = Number(entry?.points || 0);
  const offensiveRebounds = Number(entry?.offensive_rebounds || 0);
  const defensiveRebounds = Number(entry?.defensive_rebounds || 0);
  const reboundChances = Number(entry?.rebound_chances || 0);
  const reboundTargetDistanceSum = Number(entry?.rebound_target_distance_sum || 0);
  const reboundTargetDistanceCount = Number(entry?.rebound_target_distance_count || 0);
  const reboundWinProbabilitySum = Number(entry?.rebound_win_probability_sum || 0);
  const reboundWinProbabilityCount = Number(entry?.rebound_win_probability_count || 0);
  const reboundSkillSum = Number(entry?.rebound_skill_sum || 0);
  const reboundSkillCount = Number(entry?.rebound_skill_count || 0);
  const sampledSkills = entry?.sampled_skills && typeof entry.sampled_skills === 'object'
    ? entry.sampled_skills
    : {};
  return {
    attempts,
    makes,
    fg: attempts > 0 ? (makes / attempts) * 100 : 0,
    dunk,
    two,
    three,
    assists: Number(entry?.assists || 0),
    potentialAssists: Number(entry?.potential_assists || 0),
    turnovers: Number(entry?.turnovers || 0),
    steals: Number(entry?.steals || 0),
    blocks: Number(entry?.blocks || 0),
    points,
    offensiveRebounds,
    defensiveRebounds,
    reboundChances,
    reboundTargetDistanceSum,
    reboundTargetDistanceCount,
    avgReboundTargetDistance: reboundTargetDistanceCount > 0
      ? reboundTargetDistanceSum / reboundTargetDistanceCount
      : null,
    avgReboundWinProb: reboundWinProbabilityCount > 0
      ? (reboundWinProbabilitySum / reboundWinProbabilityCount) * 100
      : null,
    avgEligibleReboundSkill: reboundSkillCount > 0
      ? reboundSkillSum / reboundSkillCount
      : null,
    sampledSkills,
    sampledSkillCount: Number(entry?.sampled_skill_count || 0),
    orbPct: reboundChances > 0 ? (offensiveRebounds / reboundChances) * 100 : 0,
    drbPct: reboundChances > 0 ? (defensiveRebounds / reboundChances) * 100 : 0,
    episodes,
    pointsPerEpisode: episodes > 0 ? points / episodes : 0,
    unassisted: {
      dunk: Math.max(0, dunk.mk - Number(assistByType.dunk || 0)),
      two: Math.max(0, two.mk - Number(assistByType.two || 0)),
      three: Math.max(0, three.mk - Number(assistByType.three || 0)),
    },
  };
}

function recordPossessionTotals(target, {
  completedPossessions,
  teamACompletedPossessions,
  teamBCompletedPossessions,
  startingOffenseTeam,
  multiPossession,
  userTeamIsA,
}) {
  if (!target || typeof target !== 'object') return;
  const completed = Math.max(0, Math.trunc(Number(completedPossessions) || 0));
  if (multiPossession) {
    const teamA = Number(teamACompletedPossessions);
    const teamB = Number(teamBCompletedPossessions);
    const hasStableTeamCounts = (
      Number.isFinite(teamA) && teamA >= 0
      && Number.isFinite(teamB) && teamB >= 0
    );
    const playerPossessions = hasStableTeamCounts
      ? Math.trunc(userTeamIsA ? teamA : teamB)
      : countTeamOffensivePossessions(
        completed,
        startingOffenseTeam,
        userTeamIsA,
      );
    const aiPossessions = hasStableTeamCounts
      ? Math.trunc(userTeamIsA ? teamB : teamA)
      : completed - playerPossessions;
    target.totalPossessions += hasStableTeamCounts
      ? playerPossessions + aiPossessions
      : completed;
    target.offensivePossessions += playerPossessions;
    target.opponentOffensivePossessions += aiPossessions;
    return;
  }
  // Legacy episodes are a single offensive possession. Preserve their prior
  // semantics while allowing the multi-possession path to be exact.
  target.totalPossessions += 1;
  if (userTeamIsA) target.offensivePossessions += 1;
  else target.opponentOffensivePossessions += 1;
}

const selectedEvalStats = computed(() => {
  const stats = props.perPlayerEvalStats || {};
  const offenseIds = offensePlayerIdsForStats.value;
  if (!stats || Object.keys(stats).length === 0 || offenseIds.length === 0) return null;
  if (selectedShotChartTarget.value === 'team') {
    const offenseEntries = offenseIds.map((pid) => stats[pid] || stats[String(pid)]).filter(Boolean);
    return aggregatePlayerStats(offenseEntries);
  }
  const key = selectedShotChartTarget.value;
  return stats[key] || stats[String(key)] || null;
});

const selectedEvalSummary = computed(() => {
  const s = selectedEvalStats.value;
  if (!s) return null;
  const attempts = Number(s.shots || 0);
  const makes = Number(s.makes || 0);
  const fgPct = attempts > 0 ? (makes / attempts) * 100 : 0;
  const turnovers = Number(s.turnovers || 0);
  const points = Number(s.points || 0);
  return {
    attempts,
    makes,
    fgPct,
    turnovers,
    points,
    shotTypes: s.shot_types || { dunk: [0, 0], two: [0, 0], three: [0, 0] },
    shotChart: s.shot_chart || {},
  };
});

function evalPlayerTeam(playerId) {
  const pid = Number(playerId);
  const userIds = new Set((props.gameState?.user_player_ids || []).map(Number));
  const aiIds = new Set((props.gameState?.ai_player_ids || []).map(Number));
  if (userIds.has(pid)) return { label: teamNames.value.player, order: 0, className: 'player-team' };
  if (aiIds.has(pid)) return { label: teamNames.value.ai, order: 1, className: 'ai-team' };
  const teamAIds = new Set((props.gameState?.team_a_ids || []).map(Number));
  if (teamAIds.has(pid)) return { label: 'Team A', order: 0, className: 'player-team' };
  return { label: 'Team B', order: 1, className: 'ai-team' };
}

function formatEvalProbabilitySkill(value) {
  const numeric = Number(value);
  return Number.isFinite(numeric) ? `${(numeric * 100).toFixed(1)}%` : '—';
}

function formatEvalLatentSkill(value) {
  const numeric = Number(value);
  return Number.isFinite(numeric) ? numeric.toFixed(2) : '—';
}

const allPlayerStatsTable = computed(() => {
  const stats = props.perPlayerEvalStats || {};
  if (!stats || Object.keys(stats).length === 0) return [];
  return Object.keys(stats).map(Number).filter(Number.isFinite).map((pid) => {
    const entry = stats[pid] || stats[String(pid)] || {};
    const row = buildEvalAggregateRow(entry);
    const team = evalPlayerTeam(pid);
    return {
      playerId: pid,
      playerLabel: formatPlayerIdentity(pid),
      team,
      ...row,
    };
  }).sort((left, right) => (
    left.team.order - right.team.order || left.playerId - right.playerId
  ));
});

const perIntentEvalStatsTable = computed(() => {
  const stats = props.perIntentEvalStats || {};
  const rows = Object.entries(stats)
    .map(([intentKey, entry]) => {
      const base = buildEvalAggregateRow(entry || {});
      const idx = Number(intentKey);
      return {
        intentKey: String(intentKey),
        label:
          String(intentKey) === 'none'
            ? 'No intent'
            : (Number.isFinite(idx)
              ? formatPlayLabel(idx, props.gameState?.play_name_map)
              : String(intentKey)),
        ...base,
      };
    })
    .filter((row) => row.episodes > 0 || row.attempts > 0 || row.points > 0);
  rows.sort((a, b) => {
    if (a.intentKey === 'none') return 1;
    if (b.intentKey === 'none') return -1;
    const ai = Number(a.intentKey);
    const bi = Number(b.intentKey);
    if (Number.isFinite(ai) && Number.isFinite(bi)) return ai - bi;
    return a.label.localeCompare(b.label);
  });
  return rows;
});

const CHART_HEX_RADIUS = 12;
function chartAxialToCartesian(q, r, radius = CHART_HEX_RADIUS) {
  const x = radius * (Math.sqrt(3) * q + (Math.sqrt(3) / 2) * r);
  const y = radius * (1.5 * r);
  return { x, y };
}

const shotChartConfig = computed(() => {
  const points = [];
  const stats = selectedEvalSummary.value;
  if (!stats || !stats.shotChart) {
    return { points: [], width: 0, height: 0, radius: CHART_HEX_RADIUS };
  }
  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  Object.entries(stats.shotChart).forEach(([loc, vals]) => {
    const [q, r] = loc.split(',').map((v) => Number(v));
    const { x, y } = chartAxialToCartesian(q, r);
    const att = Number((vals || [])[0] || 0);
    const makes = Number((vals || [])[1] || 0);
    points.push({ x, y, attempts: att, makes, ratio: att > 0 ? makes / att : 0 });
    minX = Math.min(minX, x);
    minY = Math.min(minY, y);
    maxX = Math.max(maxX, x);
    maxY = Math.max(maxY, y);
  });
  if (points.length === 0) {
    return { points: [], width: 0, height: 0, radius: CHART_HEX_RADIUS };
  }
  const margin = CHART_HEX_RADIUS * 2;
  const width = maxX - minX + margin * 2;
  const height = maxY - minY + margin * 2;
  const adjusted = points.map((p) => ({
    ...p,
    x: p.x - minX + margin,
    y: p.y - minY + margin,
  }));
  return { points: adjusted, width, height, radius: CHART_HEX_RADIUS };
});

async function recordEpisodeStats(finalState, skipApiCall = false, episodeData = null) {
  ensureStatsDiagnosticFields(statsState.value);
  const multiPossession = Boolean(finalState?.enable_multi_possession);
  const results = finalState?.last_action_results || {};
  // Shot attempt (at most one at termination)
  const shots = results?.shots || {};
  const shotEntries = Object.entries(shots);
  if (shotEntries.length > 0) {
    const [, shot] = shotEntries[0];
    const distance = Number(shot?.distance ?? 9999);
    const isDunk = Boolean(shot?.is_dunk ?? (distance === 0));
    const isThree = !isDunk && Boolean(shot?.is_three ?? (distance >= Number(finalState?.three_point_distance ?? 4)));
    const isTwo = !isDunk && !isThree;
    const made = Boolean(shot?.success);
    const assisted = Boolean(shot?.assist_full);
    const potentialAssisted = Boolean(shot?.assist_potential) && !made;

    if (isDunk) {
      statsState.value.dunk.attempts += 1;
      if (made) statsState.value.dunk.made += 1;
      if (assisted) statsState.value.dunk.assists += 1;
      if (potentialAssisted) statsState.value.dunk.potentialAssists += 1;
    } else if (isThree) {
      statsState.value.threePt.attempts += 1;
      if (made) statsState.value.threePt.made += 1;
      if (assisted) statsState.value.threePt.assists += 1;
      if (potentialAssisted) statsState.value.threePt.potentialAssists += 1;
    } else if (isTwo) {
      statsState.value.twoPt.attempts += 1;
      if (made) statsState.value.twoPt.made += 1;
      if (assisted) statsState.value.twoPt.assists += 1;
      if (potentialAssisted) statsState.value.twoPt.potentialAssists += 1;
    }

    if (made && !multiPossession) {
      statsState.value.points += isThree ? 3 : 2;
    }
  }

  // Rebounds after missed shots. Prefer the full possession history when JAX rebounding extends play.
  const episodeRebounds = Array.isArray(finalState?.episode_rebounds) ? finalState.episode_rebounds : [];
  addReboundStats(statsState.value, episodeRebounds.length > 0 ? episodeRebounds : results);
  addEpisodeCheckPickupStats(
    statsState.value,
    finalState?.episode_check_stats,
    finalState?.team_ownership,
  );

  // Turnovers at termination (array contains a single turnover if present)
  const turnovers = Array.isArray(results?.turnovers) ? results.turnovers : [];
  const tovCount = turnovers.length;
  statsState.value.turnovers += Number(tovCount || 0);
  for (const turnover of turnovers) {
    const reason = normalizeTurnoverReason(turnover?.reason);
    statsState.value.turnoverReasons[reason] = Number(statsState.value.turnoverReasons[reason] || 0) + 1;
  }
  if (!statsState.value.violations) {
    statsState.value.violations = { defensiveLane: 0, offensiveThreeSeconds: 0 };
  }
  const defensiveLaneCount = Array.isArray(results?.defensive_lane_violations)
    ? results.defensive_lane_violations.length
    : 0;
  const offensiveThreeCount = turnovers.filter(
    (turnover) => String(turnover?.reason || '') === 'offensive_three_seconds'
  ).length;
  // Defensive 3-second violation awards offense 1 point.
  if (!multiPossession) {
    statsState.value.points += Number(defensiveLaneCount || 0);
  }
  statsState.value.violations.defensiveLane += Number(defensiveLaneCount || 0);
  statsState.value.violations.offensiveThreeSeconds += Number(offensiveThreeCount || 0);

  // Add episode reward for user's team
  let episodeRewardAdded = 0;
  // If episodeData is provided (from evaluation), use it directly
  // Otherwise, fetch from API if not skipping
  if (episodeData && episodeData.episode_rewards && episodeData.steps !== undefined) {
    const ep = episodeData.episode_rewards;
    const userTeam = finalState?.user_team_name || 'OFFENSE';
    episodeRewardAdded = Number(userTeam === 'OFFENSE' ? ep.offense : ep.defense) || 0;
    statsState.value.rewardSum += episodeRewardAdded;
    statsState.value.episodeStepsSum += Number(episodeData.steps || 0);
  } else if (!skipApiCall) {
    try {
      const data = await getRewards();
      const ep = data?.episode_rewards || { offense: 0.0, defense: 0.0 };
      const userTeam = finalState?.user_team_name || 'OFFENSE';
      episodeRewardAdded = Number(userTeam === 'OFFENSE' ? ep.offense : ep.defense) || 0;
      statsState.value.rewardSum += episodeRewardAdded;
      const steps = Array.isArray(data?.reward_history) ? data.reward_history.length : 0;
      statsState.value.episodeStepsSum += Number(steps || 0);
    } catch (_) { /* ignore */ }
  }
  statsState.value.rewardBreakdown.totalReward += Number(episodeRewardAdded || 0);
  statsState.value.rewardBreakdown.unexplained += Number(episodeRewardAdded || 0);

  const userTeamIsA = Boolean(
    finalState?.team_ownership?.team_a === 'user'
    || String(finalState?.user_team_name || 'OFFENSE').toUpperCase() === 'OFFENSE'
  );
  recordPossessionTotals(statsState.value, {
    completedPossessions: finalState?.completed_possessions,
    teamACompletedPossessions: finalState?.team_a_completed_possessions,
    teamBCompletedPossessions: finalState?.team_b_completed_possessions,
    startingOffenseTeam: finalState?.starting_offense_team,
    multiPossession,
    userTeamIsA,
  });

  // A completed multi-possession game contains many scoring events.  The
  // final stable-team scoreboard is therefore the only exact source for the
  // Player and AI totals; `last_action_results` describes just the final tick.
  if (multiPossession) {
    const playerScore = Number(finalState?.user_score);
    const aiScore = Number(finalState?.ai_score);
    if (Number.isFinite(playerScore)) {
      statsState.value.points += playerScore;
    }
    if (Number.isFinite(aiScore)) {
      statsState.value.opponentPoints += aiScore;
    }
  }

  // Increment episode count last
  statsState.value.episodes += 1;
  saveStats(statsState.value);
}

function applyEvaluationStats(
  episodeResults = [],
  perPlayerStats = {},
  userTeamName = 'OFFENSE',
  evalDiagnostics = null,
) {
  const next = resetStatsStorage();
  ensureStatsDiagnosticFields(next);
  const statsByPlayer = perPlayerStats || {};
  const evaluationUsesMultiPossession = Boolean(
    isMultiPossessionGame.value
    || (episodeResults || []).some((row) => row?.final_state?.enable_multi_possession)
  );

  const offenseIds = (props.gameState?.offense_ids || []).map((id) => Number(id));
  const defenseIds = (props.gameState?.defense_ids || []).map((id) => Number(id));
  const stableUserIds = (props.gameState?.user_player_ids || []).map((id) => Number(id));

  // In multi-possession play offense_ids/defense_ids describe the current
  // possession and change after every switch.  Player statistics must instead
  // remain attached to the fixed blue roster.
  let teamIds = evaluationUsesMultiPossession && stableUserIds.length > 0
    ? stableUserIds
    : (userTeamName === 'DEFENSE' ? defenseIds : offenseIds);
  if (!Array.isArray(teamIds) || teamIds.length === 0) {
    const allIds = Object.keys(statsByPlayer)
      .map((k) => Number(k))
      .filter((n) => Number.isFinite(n))
      .sort((a, b) => a - b);
    const half = Math.floor(allIds.length / 2);
    teamIds = userTeamName === 'DEFENSE' ? allIds.slice(half) : allIds.slice(0, half);
  }

  for (const pid of teamIds) {
    const entry = statsByPlayer?.[pid] || statsByPlayer?.[String(pid)] || null;
    if (!entry) continue;

    const shotTypes = entry.shot_types || {};
    const assistByType = entry.assist_full_by_type || {};

    const dunk = shotTypes.dunk || [0, 0];
    const two = shotTypes.two || [0, 0];
    const three = shotTypes.three || [0, 0];

    next.dunk.attempts += Number(dunk[0] || 0);
    next.dunk.made += Number(dunk[1] || 0);
    next.dunk.assists += Number(assistByType.dunk || 0);

    next.twoPt.attempts += Number(two[0] || 0);
    next.twoPt.made += Number(two[1] || 0);
    next.twoPt.assists += Number(assistByType.two || 0);

    next.threePt.attempts += Number(three[0] || 0);
    next.threePt.made += Number(three[1] || 0);
    next.threePt.assists += Number(assistByType.three || 0);

    next.turnovers += Number(entry.turnovers || 0);
    next.points += Number(entry.points || 0);
  }

  const teamIdSet = new Set(teamIds.map((id) => Number(id)));
  for (const row of episodeResults || []) {
    const shots = row?.final_state?.last_action_results?.shots || {};
    for (const [shooterRaw, shot] of Object.entries(shots)) {
      const shooterId = Number(shooterRaw);
      if (!Number.isFinite(shooterId) || !teamIdSet.has(shooterId)) continue;
      const made = Boolean(shot?.success);
      const potentialAssisted = Boolean(shot?.assist_potential) && !made;
      if (!potentialAssisted) continue;
      const distance = Number(shot?.distance ?? 9999);
      const isDunk = Boolean(shot?.is_dunk ?? (distance === 0));
      const isThree = !isDunk && Boolean(shot?.is_three ?? (distance >= Number(row?.final_state?.three_point_distance ?? 4)));
      if (isDunk) {
        next.dunk.potentialAssists += 1;
      } else if (isThree) {
        next.threePt.potentialAssists += 1;
      } else {
        next.twoPt.potentialAssists += 1;
      }
    }
  }

  let defensiveLaneCount = 0;
  let offensiveThreeCount = 0;
  let offensiveReboundCount = 0;
  let defensiveReboundCount = 0;
  let reboundTargetDistanceSumOffense = 0;
  let reboundTargetDistanceSumDefense = 0;
  let reboundTargetDistanceCountLocal = 0;
  const offensiveReboundsByPlayer = {};
  const defensiveReboundsByPlayer = {};
  for (const row of episodeResults || []) {
    const results = row?.final_state?.last_action_results || {};
    const defLane = Array.isArray(results?.defensive_lane_violations)
      ? results.defensive_lane_violations.length
      : 0;
    defensiveLaneCount += Number(defLane || 0);
    for (const rebound of getReboundEntries(results)) {
      if (rebound.offensive) {
        offensiveReboundCount += 1;
        const winner = getReboundWinnerId(rebound);
        if (winner !== null) {
          const key = String(winner);
          offensiveReboundsByPlayer[key] = Number(offensiveReboundsByPlayer[key] || 0) + 1;
        }
      } else if (rebound.defensive) {
        defensiveReboundCount += 1;
        const winner = getReboundWinnerId(rebound);
        if (winner !== null) {
          const key = String(winner);
          defensiveReboundsByPlayer[key] = Number(defensiveReboundsByPlayer[key] || 0) + 1;
        }
      }
      const offenseTargetDistance = Number(rebound.offense_avg_distance_to_target);
      const defenseTargetDistance = Number(rebound.defense_avg_distance_to_target);
      if (Number.isFinite(offenseTargetDistance) && Number.isFinite(defenseTargetDistance)) {
        reboundTargetDistanceSumOffense += offenseTargetDistance;
        reboundTargetDistanceSumDefense += defenseTargetDistance;
        reboundTargetDistanceCountLocal += 1;
      }
    }
    const turnovers = Array.isArray(results?.turnovers) ? results.turnovers : [];
    offensiveThreeCount += turnovers.filter(
      (turnover) => normalizeTurnoverReason(turnover?.reason) === 'offensive_three_seconds'
    ).length;
  }

  next.violations = {
    defensiveLane: Number(defensiveLaneCount || 0),
    offensiveThreeSeconds: Number(offensiveThreeCount || 0),
  };
  next.rebounds = {
    offensive: Number(offensiveReboundCount || 0),
    defensive: Number(defensiveReboundCount || 0),
    byPlayer: offensiveReboundsByPlayer,
    byPlayerOffensive: offensiveReboundsByPlayer,
    byPlayerDefensive: defensiveReboundsByPlayer,
    targetDistanceSumOffense: reboundTargetDistanceSumOffense,
    targetDistanceSumDefense: reboundTargetDistanceSumDefense,
    targetDistanceCount: reboundTargetDistanceCountLocal,
  };
  // Defensive lane violation awards one point to offense.
  if (String(userTeamName || 'OFFENSE').toUpperCase() === 'OFFENSE') {
    next.points += Number(defensiveLaneCount || 0);
  }

  for (const row of episodeResults || []) {
    next.episodes += 1;
    next.episodeStepsSum += Number(row?.steps || 0);
    const epRewards = row?.episode_rewards || {};
    const rewardVal = userTeamName === 'DEFENSE' ? epRewards?.defense : epRewards?.offense;
    next.rewardSum += Number(rewardVal || 0);

    const finalState = row?.final_state || {};
    addEpisodeCheckPickupStats(
      next,
      finalState?.episode_check_stats,
      finalState?.team_ownership,
    );
    const game = row?.game || {};
    const multiPossession = Boolean(
      isMultiPossessionGame.value || finalState?.enable_multi_possession
    );
    const userTeamIsA = multiPossession
      ? true
      : String(userTeamName || 'OFFENSE').toUpperCase() === 'OFFENSE';
    recordPossessionTotals(next, {
      completedPossessions: game?.completed_possessions ?? finalState?.completed_possessions,
      teamACompletedPossessions: (
        game?.team_a_completed_possessions
        ?? finalState?.team_a_completed_possessions
      ),
      teamBCompletedPossessions: (
        game?.team_b_completed_possessions
        ?? finalState?.team_b_completed_possessions
      ),
      startingOffenseTeam: game?.starting_offense_team ?? finalState?.starting_offense_team,
      multiPossession,
      userTeamIsA,
    });
  }

  if (evalDiagnostics && typeof evalDiagnostics === 'object') {
    const selectorStartRaw = evalDiagnostics.selector?.episode_start_selection_counts || {};
    const intentRaw = Object.keys(selectorStartRaw).length > 0
      ? selectorStartRaw
      : (evalDiagnostics.intent_selection_counts || {});
    next.intentSelectionCounts = {};
    for (const [intent, count] of Object.entries(intentRaw)) {
      const idx = Number(intent);
      if (!Number.isFinite(idx)) continue;
      next.intentSelectionCounts[String(idx)] = Number(count || 0);
    }
    next.intentInactiveCount = Number(evalDiagnostics.intent_inactive_count || 0);

    const reasonsRaw = evalDiagnostics.turnover_reasons || {};
    next.turnoverReasons = {};
    for (const [reason, count] of Object.entries(reasonsRaw)) {
      const key = normalizeTurnoverReason(reason);
      next.turnoverReasons[key] = Number(next.turnoverReasons[key] || 0) + Number(count || 0);
    }
    const turnoverReasonTotal = Object.values(next.turnoverReasons || {}).reduce(
      (sum, count) => sum + Number(count || 0),
      0
    );
    next.turnovers = Math.max(Number(next.turnovers || 0), turnoverReasonTotal);

    const mixRaw = evalDiagnostics.action_mix || {};
    next.actionMix = {
      noop: Number(mixRaw.noop || 0),
      move: Number(mixRaw.move || 0),
      shoot: Number(mixRaw.shoot || 0),
      pass: Number(mixRaw.pass || 0),
      other: Number(mixRaw.other || 0),
      total: Number(mixRaw.total || 0),
    };
    const holderMixRaw = evalDiagnostics.holder_action_mix || {};
    next.actionMixHolder = {
      noop: Number(holderMixRaw.noop || 0),
      move: Number(holderMixRaw.move || 0),
      shoot: Number(holderMixRaw.shoot || 0),
      pass: Number(holderMixRaw.pass || 0),
      other: Number(holderMixRaw.other || 0),
      total: Number(holderMixRaw.total || 0),
    };

    const selectorDiagRaw = evalDiagnostics.selector || {};
    const nativeSummary = evalDiagnostics.jax_native_summary || {};
    const nativeEpisodeCount = Number(nativeSummary.num_episodes ?? 0);
    const nativeMultiPossession = Boolean(
      nativeSummary.multi_possession_enabled
      || nativeSummary.paired_starting_team_evaluation?.enabled
    );
    const nativeMultiTotals = nativeMultiPossession
      ? getNativeMultiPossessionScoreTotals(nativeSummary)
      : null;
    const episodeMultiTotals = nativeMultiPossession && !nativeMultiTotals
      ? getEpisodeMultiPossessionScoreTotals(episodeResults, true)
      : null;
    const nativeTeamPrefix = String(userTeamName || 'OFFENSE').toUpperCase() === 'DEFENSE'
      ? 'defense'
      : 'offense';
    const nativeTotalPoints = Number(nativeSummary[`total_${nativeTeamPrefix}_points`]);
    const nativeRewardPerEpisode = Number(nativeSummary[`${nativeTeamPrefix}_reward_per_episode`]);
    if (nativeMultiTotals) {
      next.points = nativeMultiTotals.playerPoints;
      next.opponentPoints = nativeMultiTotals.aiPoints;
      next.totalPossessions = nativeMultiTotals.totalPossessions;
      next.offensivePossessions = nativeMultiTotals.playerOffensivePossessions;
      next.opponentOffensivePossessions = nativeMultiTotals.aiOffensivePossessions;
    } else if (episodeMultiTotals) {
      next.points = episodeMultiTotals.playerPoints;
      next.opponentPoints = episodeMultiTotals.aiPoints;
      next.totalPossessions = episodeMultiTotals.totalPossessions;
      next.offensivePossessions = episodeMultiTotals.playerOffensivePossessions;
      next.opponentOffensivePossessions = episodeMultiTotals.aiOffensivePossessions;
    } else if (Number.isFinite(nativeTotalPoints)) {
      next.points = nativeTotalPoints;
    }
    if (nativeEpisodeCount > 0 && Number.isFinite(nativeRewardPerEpisode)) {
      next.rewardSum = nativeRewardPerEpisode * nativeEpisodeCount;
      next.episodes = nativeEpisodeCount;
    }
    const rbDiag = evalDiagnostics.rebounds || {};
    const diagOffensiveRebounds = Number(
      rbDiag.offensive ?? nativeSummary.total_offensive_rebounds ?? next.rebounds?.offensive ?? 0
    );
    const diagDefensiveRebounds = Number(
      rbDiag.defensive ?? nativeSummary.total_defensive_rebounds ?? next.rebounds?.defensive ?? 0
    );
    const diagByPlayerOffensive = rbDiag.by_player_offensive || nativeSummary.offensive_rebounds_by_player || {};
    const diagByPlayerDefensive = rbDiag.by_player_defensive || nativeSummary.defensive_rebounds_by_player || {};
    const rbTargetDistanceCount = Number(rbDiag.target_distance_count);
    const nativeTargetDistanceCount = Number(nativeSummary.rebound_target_distance_count);
    const currentTargetDistanceCount = Number(next.rebounds?.targetDistanceCount || 0);
    const useNativeTargetDistance = Number.isFinite(nativeTargetDistanceCount) && nativeTargetDistanceCount > 0;
    const useDiagTargetDistance = !useNativeTargetDistance
      && Number.isFinite(rbTargetDistanceCount)
      && rbTargetDistanceCount > 0;
    const diagTargetDistanceCount = useNativeTargetDistance
      ? nativeTargetDistanceCount
      : (useDiagTargetDistance ? rbTargetDistanceCount : currentTargetDistanceCount);
    const rbOffTargetDistanceSum = Number(rbDiag.target_distance_sum_offense);
    const rbDefTargetDistanceSum = Number(rbDiag.target_distance_sum_defense);
    const nativeOffTargetDistanceAvg = Number(nativeSummary.avg_offense_rebound_target_distance);
    const nativeDefTargetDistanceAvg = Number(nativeSummary.avg_defense_rebound_target_distance);
    const nativePostOrbSamples = Number(nativeSummary.post_orb_sample_count);
    const nativePostOrbPoints = Number(nativeSummary.post_orb_points_total);
    const rbPostOrbSamples = Number(rbDiag.post_orb_samples);
    const rbPostOrbPoints = Number(rbDiag.post_orb_points_sum);
    const diagPostOrbSamples = Number.isFinite(nativePostOrbSamples) && nativePostOrbSamples > 0
      ? nativePostOrbSamples
      : (Number.isFinite(rbPostOrbSamples) ? rbPostOrbSamples : Number(next.rebounds?.postOrbSamples || 0));
    const diagPostOrbPoints = Number.isFinite(nativePostOrbPoints)
      ? nativePostOrbPoints
      : (Number.isFinite(rbPostOrbPoints) ? rbPostOrbPoints : Number(next.rebounds?.postOrbPoints || 0));
    const nativePostOrbValueSamples = Number(nativeSummary.post_orb_value_sample_count);
    const nativePostOrbConsensusValue = Number(nativeSummary.post_orb_consensus_value_total);
    const nativePostOrbOffenseValueAvg = Number(nativeSummary.post_orb_offense_value_per_sample);
    const nativePostOrbDefenseValueAvg = Number(nativeSummary.post_orb_defense_value_per_sample);
    const diagPostOrbValueSamples = Number.isFinite(nativePostOrbValueSamples) && nativePostOrbValueSamples > 0
      ? nativePostOrbValueSamples
      : Number(next.rebounds?.postOrbValueSamples || 0);
    const diagPostOrbConsensusValue = Number.isFinite(nativePostOrbConsensusValue)
      ? nativePostOrbConsensusValue
      : Number(next.rebounds?.postOrbConsensusValue || 0);
    const diagPostOrbOffenseValue = Number.isFinite(nativePostOrbOffenseValueAvg) && diagPostOrbValueSamples > 0
      ? nativePostOrbOffenseValueAvg * diagPostOrbValueSamples
      : Number(next.rebounds?.postOrbOffenseValue || 0);
    const diagPostOrbDefenseValue = Number.isFinite(nativePostOrbDefenseValueAvg) && diagPostOrbValueSamples > 0
      ? nativePostOrbDefenseValueAvg * diagPostOrbValueSamples
      : Number(next.rebounds?.postOrbDefenseValue || 0);
    const nativePostOrbShapedReturnSamples = Number(nativeSummary.post_orb_shaped_return_sample_count);
    const nativePostOrbConsensusShapedReturn = Number(nativeSummary.post_orb_consensus_shaped_return_total);
    const nativePostOrbOffenseShapedReturnAvg = Number(nativeSummary.post_orb_offense_shaped_return_per_sample);
    const nativePostOrbDefenseShapedReturnAvg = Number(nativeSummary.post_orb_defense_shaped_return_per_sample);
    const rbPostOrbShapedReturnSamples = Number(rbDiag.post_orb_shaped_return_samples);
    const rbPostOrbConsensusShapedReturn = Number(rbDiag.post_orb_consensus_shaped_return_sum);
    const rbPostOrbOffenseShapedReturn = Number(rbDiag.post_orb_offense_shaped_return_sum);
    const rbPostOrbDefenseShapedReturn = Number(rbDiag.post_orb_defense_shaped_return_sum);
    const diagPostOrbShapedReturnSamples = Number.isFinite(nativePostOrbShapedReturnSamples)
      && nativePostOrbShapedReturnSamples > 0
      ? nativePostOrbShapedReturnSamples
      : (Number.isFinite(rbPostOrbShapedReturnSamples)
        ? rbPostOrbShapedReturnSamples
        : Number(next.rebounds?.postOrbShapedReturnSamples || 0));
    const diagPostOrbConsensusShapedReturn = Number.isFinite(nativePostOrbConsensusShapedReturn)
      && diagPostOrbShapedReturnSamples > 0
      ? nativePostOrbConsensusShapedReturn
      : (Number.isFinite(rbPostOrbConsensusShapedReturn)
        ? rbPostOrbConsensusShapedReturn
        : Number(next.rebounds?.postOrbConsensusShapedReturn || 0));
    const diagPostOrbOffenseShapedReturn = Number.isFinite(nativePostOrbOffenseShapedReturnAvg)
      && diagPostOrbShapedReturnSamples > 0
      ? nativePostOrbOffenseShapedReturnAvg * diagPostOrbShapedReturnSamples
      : (Number.isFinite(rbPostOrbOffenseShapedReturn)
        ? rbPostOrbOffenseShapedReturn
        : Number(next.rebounds?.postOrbOffenseShapedReturn || 0));
    const diagPostOrbDefenseShapedReturn = Number.isFinite(nativePostOrbDefenseShapedReturnAvg)
      && diagPostOrbShapedReturnSamples > 0
      ? nativePostOrbDefenseShapedReturnAvg * diagPostOrbShapedReturnSamples
      : (Number.isFinite(rbPostOrbDefenseShapedReturn)
        ? rbPostOrbDefenseShapedReturn
        : Number(next.rebounds?.postOrbDefenseShapedReturn || 0));
    const diagTargetDistanceSumOffense = useNativeTargetDistance
      ? (Number.isFinite(nativeOffTargetDistanceAvg) ? nativeOffTargetDistanceAvg * nativeTargetDistanceCount : Number(next.rebounds?.targetDistanceSumOffense || 0))
      : (useDiagTargetDistance && Number.isFinite(rbOffTargetDistanceSum)
        ? rbOffTargetDistanceSum
        : Number(next.rebounds?.targetDistanceSumOffense || 0));
    const diagTargetDistanceSumDefense = useNativeTargetDistance
      ? (Number.isFinite(nativeDefTargetDistanceAvg) ? nativeDefTargetDistanceAvg * nativeTargetDistanceCount : Number(next.rebounds?.targetDistanceSumDefense || 0))
      : (useDiagTargetDistance && Number.isFinite(rbDefTargetDistanceSum)
        ? rbDefTargetDistanceSum
        : Number(next.rebounds?.targetDistanceSumDefense || 0));
    const mergedByPlayerOffensive = { ...(next.rebounds?.byPlayerOffensive || next.rebounds?.byPlayer || {}) };
    const mergedByPlayerDefensive = { ...(next.rebounds?.byPlayerDefensive || {}) };
    for (const [pid, count] of Object.entries(diagByPlayerOffensive || {})) {
      const key = String(pid);
      mergedByPlayerOffensive[key] = Math.max(Number(mergedByPlayerOffensive[key] || 0), Number(count || 0));
    }
    for (const [pid, count] of Object.entries(diagByPlayerDefensive || {})) {
      const key = String(pid);
      mergedByPlayerDefensive[key] = Math.max(Number(mergedByPlayerDefensive[key] || 0), Number(count || 0));
    }
    next.rebounds = {
      offensive: Math.max(Number(next.rebounds?.offensive || 0), Number(diagOffensiveRebounds || 0)),
      defensive: Math.max(Number(next.rebounds?.defensive || 0), Number(diagDefensiveRebounds || 0)),
      byPlayer: mergedByPlayerOffensive,
      byPlayerOffensive: mergedByPlayerOffensive,
      byPlayerDefensive: mergedByPlayerDefensive,
      targetDistanceSumOffense: Number.isFinite(diagTargetDistanceSumOffense)
        ? diagTargetDistanceSumOffense
        : Number(next.rebounds?.targetDistanceSumOffense || 0),
      targetDistanceSumDefense: Number.isFinite(diagTargetDistanceSumDefense)
        ? diagTargetDistanceSumDefense
        : Number(next.rebounds?.targetDistanceSumDefense || 0),
      targetDistanceCount: Number.isFinite(diagTargetDistanceCount)
        ? Math.max(Number(next.rebounds?.targetDistanceCount || 0), diagTargetDistanceCount)
        : Number(next.rebounds?.targetDistanceCount || 0),
      postOrbSamples: Number.isFinite(diagPostOrbSamples)
        ? Math.max(Number(next.rebounds?.postOrbSamples || 0), diagPostOrbSamples)
        : Number(next.rebounds?.postOrbSamples || 0),
      postOrbPoints: Number.isFinite(diagPostOrbPoints)
        ? diagPostOrbPoints
        : Number(next.rebounds?.postOrbPoints || 0),
      postOrbValueSamples: Number.isFinite(diagPostOrbValueSamples)
        ? Math.max(Number(next.rebounds?.postOrbValueSamples || 0), diagPostOrbValueSamples)
        : Number(next.rebounds?.postOrbValueSamples || 0),
      postOrbConsensusValue: Number.isFinite(diagPostOrbConsensusValue)
        ? diagPostOrbConsensusValue
        : Number(next.rebounds?.postOrbConsensusValue || 0),
      postOrbOffenseValue: Number.isFinite(diagPostOrbOffenseValue)
        ? diagPostOrbOffenseValue
        : Number(next.rebounds?.postOrbOffenseValue || 0),
      postOrbDefenseValue: Number.isFinite(diagPostOrbDefenseValue)
        ? diagPostOrbDefenseValue
        : Number(next.rebounds?.postOrbDefenseValue || 0),
      postOrbShapedReturnSamples: Number.isFinite(diagPostOrbShapedReturnSamples)
        ? Math.max(Number(next.rebounds?.postOrbShapedReturnSamples || 0), diagPostOrbShapedReturnSamples)
        : Number(next.rebounds?.postOrbShapedReturnSamples || 0),
      postOrbConsensusShapedReturn: Number.isFinite(diagPostOrbConsensusShapedReturn)
        ? diagPostOrbConsensusShapedReturn
        : Number(next.rebounds?.postOrbConsensusShapedReturn || 0),
      postOrbOffenseShapedReturn: Number.isFinite(diagPostOrbOffenseShapedReturn)
        ? diagPostOrbOffenseShapedReturn
        : Number(next.rebounds?.postOrbOffenseShapedReturn || 0),
      postOrbDefenseShapedReturn: Number.isFinite(diagPostOrbDefenseShapedReturn)
        ? diagPostOrbDefenseShapedReturn
        : Number(next.rebounds?.postOrbDefenseShapedReturn || 0),
    };
    const selectorStartCounts = selectorDiagRaw.episode_start_selection_counts || {};
    const selectorStartSource = Object.keys(selectorStartCounts).length > 0
      ? "selector_episode_start"
      : "intent_fallback";
    const meanRawProbs = Array.isArray(selectorDiagRaw.episode_start_mean_raw_probs)
      ? selectorDiagRaw.episode_start_mean_raw_probs.map((v) => Number(v) || 0)
      : (Array.isArray(nativeSummary.selector_episode_start_mean_raw_probs)
        ? nativeSummary.selector_episode_start_mean_raw_probs.map((v) => Number(v) || 0)
        : []);
    next.selectorDiagnostics = {
      source: selectorStartSource,
      enabled: Boolean(nativeSummary.selector_enabled),
      specEnabled: Boolean(nativeSummary.selector_spec_enabled),
      configEnabled: Boolean(nativeSummary.selector_config_enabled),
      configMode: String(nativeSummary.selector_config_mode || ""),
      disabledReason: String(nativeSummary.selector_disabled_reason || ""),
      mode: String(nativeSummary.selector_selection_mode || ""),
      appliedEpisodeStarts: Number(
        selectorDiagRaw.boundary_episode_start_count
        ?? nativeSummary.selector_boundary_episode_start_count
        ?? 0
      ),
      rawProbCount: Number(
        selectorDiagRaw.episode_start_raw_prob_count
        ?? nativeSummary.selector_episode_start_raw_prob_count
        ?? 0
      ),
      meanRawMaxProb: Number(
        selectorDiagRaw.episode_start_mean_raw_max_prob
        ?? nativeSummary.selector_episode_start_mean_raw_max_prob
        ?? 0
      ),
      meanRawProbs,
      sampleCounts: { ...selectorStartCounts },
      argmaxCounts: { ...(selectorDiagRaw.episode_start_argmax_counts || {}) },
    };
    next.reboundDiagnostics = {
      globalContestRate: Number(nativeSummary.rebound_global_contest_rate || 0),
      totalGlobalContests: Number(nativeSummary.total_rebound_global_contests || 0),
      eligibility: (
        nativeSummary.rebound_eligibility
        && typeof nativeSummary.rebound_eligibility === 'object'
      ) ? { ...nativeSummary.rebound_eligibility } : {},
      resolvedParams: (
        nativeSummary.resolved_rebound_params
        && typeof nativeSummary.resolved_rebound_params === 'object'
      ) ? { ...nativeSummary.resolved_rebound_params } : {},
    };
    const rawValueDiagnostics = (
      nativeSummary.value_diagnostics
      && typeof nativeSummary.value_diagnostics === 'object'
    ) ? nativeSummary.value_diagnostics : (
      evalDiagnostics.value_diagnostics
      && typeof evalDiagnostics.value_diagnostics === 'object'
    ) ? evalDiagnostics.value_diagnostics : {};
    next.valueDiagnostics = { ...rawValueDiagnostics };
    console.info('[Stats] Value diagnostics', next.valueDiagnostics);
    next.spatialDiagnostics = {
      liveStepCount: Number(nativeSummary.spatial_live_step_count || 0),
      meanAllPlayerPairDistance: Number(
        nativeSummary.mean_live_all_player_pair_distance || 0,
      ),
      meanOffenseTeammatePairDistance: Number(
        nativeSummary.mean_live_offense_teammate_pair_distance || 0,
      ),
      meanDefenseTeammatePairDistance: Number(
        nativeSummary.mean_live_defense_teammate_pair_distance || 0,
      ),
      meanBoundaryPlayerFraction: Number(
        nativeSummary.mean_live_boundary_player_fraction || 0,
      ),
      meanCornerPlayerFraction: Number(
        nativeSummary.mean_live_corner_player_fraction || 0,
      ),
      ballHandlerSampleCount: Number(
        nativeSummary.ball_handler_sample_count || 0,
      ),
      meanBallHandlerNearestDefenderDistance: Number(
        nativeSummary.mean_live_ball_handler_nearest_defender_distance || 0,
      ),
      ballHandlerPressureRate: Number(
        nativeSummary.live_ball_handler_pressure_rate || 0,
      ),
      meanOffenseNearestDefenderDistance: Number(
        nativeSummary.mean_live_offense_nearest_defender_distance || 0,
      ),
      meanUnguardedOffenseFraction: Number(
        nativeSummary.mean_live_unguarded_offense_fraction || 0,
      ),
      meanTeamCentroidDistance: Number(
        nativeSummary.mean_live_team_centroid_distance || 0,
      ),
    };
    next.actionModeMatrix = (
      evalDiagnostics.action_mode_matrix
      && typeof evalDiagnostics.action_mode_matrix === 'object'
    ) ? { ...evalDiagnostics.action_mode_matrix } : { enabled: false, cells: {} };
    console.info('[Stats] Spatial diagnostics', next.spatialDiagnostics);

    const rbRaw = evalDiagnostics.reward_breakdown || {};
    next.rewardBreakdown = {
      totalReward: Number(rbRaw.total_reward ?? next.rewardSum ?? 0),
      expectedPoints: Number(rbRaw.expected_points || 0),
      passReward: Number(rbRaw.pass_reward || 0),
      violationReward: Number(rbRaw.violation_reward || 0),
      assistPotential: Number(rbRaw.assist_potential || 0),
      assistFullBonus: Number(rbRaw.assist_full_bonus || 0),
      phiShaping: Number(rbRaw.phi_shaping || 0),
      unexplained: Number(rbRaw.unexplained ?? next.rewardSum ?? 0),
    };
  } else {
    next.rewardBreakdown.totalReward = Number(next.rewardSum || 0);
    next.rewardBreakdown.unexplained = Number(next.rewardSum || 0);
  }

  statsState.value = next;
  saveStats(statsState.value);
}

function showStatsTab() {
  activeTab.value = 'stats';
}

function resetStats() {
  statsState.value = resetStatsStorage();
  emit('stats-reset');
}

async function copyStatsMarkdown() {
  try {
    const s = statsState.value;
    ensureStatsDiagnosticFields(s);
    const fg = (made, att) => (safeDiv(made, Math.max(1, att)) * 100).toFixed(1) + '%';
    const summary = [
      ['Episodes', String(s.episodes)],
      ['Completed possessions', String(s.totalPossessions)],
      [`${teamNames.value.player} offensive possessions`, String(s.offensivePossessions)],
      [`${teamNames.value.ai} offensive possessions`, String(s.opponentOffensivePossessions)],
      [`${teamNames.value.player} points`, String(s.points)],
      [`${teamNames.value.ai} points`, String(s.opponentPoints)],
      [`${teamNames.value.player} check pickups`, `${playerCheckPickups.value.pickups} / ${playerCheckPickups.value.opportunities} (${playerCheckPickupRate.value.toFixed(1)}%)`],
      [`${teamNames.value.ai} check pickups`, `${aiCheckPickups.value.pickups} / ${aiCheckPickups.value.opportunities} (${aiCheckPickupRate.value.toFixed(1)}%)`],
      [`${teamNames.value.player} PPP`, ppp.value.toFixed(2)],
      [`${teamNames.value.ai} PPP`, opponentPpp.value.toFixed(2)],
      ['Avg total reward/ep', avgRewardPerEp.value.toFixed(2)],
      ['Avg ep length (steps)', safeDiv(s.episodeStepsSum, Math.max(1, s.episodes)).toFixed(1)],
      ['Total assists', String(s.dunk.assists + s.twoPt.assists + s.threePt.assists)],
      ['Total potential assists', String(s.dunk.potentialAssists + s.twoPt.potentialAssists + s.threePt.potentialAssists)],
      ['Total turnovers', String(s.turnovers)],
      ['Offensive rebounds', String(s.rebounds?.offensive || 0)],
      ['Defensive rebounds', String(s.rebounds?.defensive || 0)],
      ['DRB%', overallDrbPct.value.toFixed(1) + '%'],
      ['ORB%', overallOrbPct.value.toFixed(1) + '%'],
      ['Post-ORB points/sample', `${avgPostOrbPoints.value.toFixed(2)} (${postOrbPoints.value.toFixed(0)}/${postOrbSampleCount.value})`],
      ['Post-ORB shaped return/sample', `${avgPostOrbConsensusShapedReturn.value.toFixed(2)} (${postOrbConsensusShapedReturn.value.toFixed(1)}/${postOrbShapedReturnSampleCount.value})`],
      ['Post-ORB critic value/sample', `${avgPostOrbConsensusValue.value.toFixed(2)} (${postOrbConsensusValue.value.toFixed(1)}/${postOrbValueSampleCount.value})`],
      ['Post-ORB critic-return gap', postOrbCriticReturnGap.value.toFixed(2)],
      ['Shot clock violations', String(shotClockViolationCount.value)],
      ['Total violations', String((s.violations?.defensiveLane || 0) + (s.violations?.offensiveThreeSeconds || 0))],
      ['Illegal defense violations', String(s.violations?.defensiveLane || 0)],
      ['Offensive 3-second violations', String(s.violations?.offensiveThreeSeconds || 0)],
    ];
    const turnoverRows = Object.entries(s.turnoverReasons || {})
      .map(([reason, count]) => [formatTurnoverReason(reason), String(Number(count || 0))])
      .sort((a, b) => Number(b[1]) - Number(a[1]));
    const actionTotal = Number(s.actionMix?.total || 0);
    const actionRows = [
      ['NOOP', Number(s.actionMix?.noop || 0)],
      ['MOVE', Number(s.actionMix?.move || 0)],
      ['SHOOT', Number(s.actionMix?.shoot || 0)],
      ['PASS', Number(s.actionMix?.pass || 0)],
      ['OTHER', Number(s.actionMix?.other || 0)],
    ].map(([label, count]) => [
      label,
      String(count),
      `${(actionTotal > 0 ? (Number(count) / actionTotal) * 100 : 0).toFixed(1)}%`,
    ]);
    const intentRows = Object.entries(s.intentSelectionCounts || {})
      .map(([intent, count]) => [
        formatPlayLabel(Number(intent), props.gameState?.play_name_map),
        String(Number(count || 0)),
        Number(intent),
      ])
      .sort((a, b) => Number(a[2]) - Number(b[2]))
      .map(([label, count]) => [label, count]);
    if (Number(s.intentInactiveCount || 0) > 0) {
      intentRows.push(['No intent', String(Number(s.intentInactiveCount || 0))]);
    }
    const rb = s.rewardBreakdown || {};
    const rewardRows = [
      ['Total reward', Number(rb.totalReward || 0).toFixed(2)],
      ['Shot reward', Number(rb.expectedPoints || 0).toFixed(2)],
      ['Pass reward', Number(rb.passReward || 0).toFixed(2)],
      ['Potential assist', Number(rb.assistPotential || 0).toFixed(2)],
      ['Full assist bonus', Number(rb.assistFullBonus || 0).toFixed(2)],
      ['Violation reward', Number(rb.violationReward || 0).toFixed(2)],
      ['Phi shaping', Number(rb.phiShaping || 0).toFixed(2)],
      ['Unexplained', Number(rb.unexplained || 0).toFixed(2)],
    ];
    const spatialRows = spatialDiagRows.value.map((row) => [row.label, row.value]);
    const shotsHeader = ['Type', 'Attempts', 'Made', 'FG%', 'Assists', 'Potential assists (missed)'];
    const shotsRows = [
      ['Dunks', s.dunk.attempts, s.dunk.made, fg(s.dunk.made, s.dunk.attempts), s.dunk.assists, s.dunk.potentialAssists],
      ['2PT', s.twoPt.attempts, s.twoPt.made, fg(s.twoPt.made, s.twoPt.attempts), s.twoPt.assists, s.twoPt.potentialAssists],
      ['3PT', s.threePt.attempts, s.threePt.made, fg(s.threePt.made, s.threePt.attempts), s.threePt.assists, s.threePt.potentialAssists],
    ];
    const table = (rows) => rows.map(r => `| ${r.join(' | ')} |`).join('\n');
    const md = [
      '## Summary',
      '| Metric | Value |',
      '| --- | --- |',
      table(summary),
      '',
      '## Shots',
      `| ${shotsHeader.join(' | ')} |`,
      `| ${shotsHeader.map(()=>'---').join(' | ')} |`,
      table(shotsRows),
      '',
      '## Turnovers by Reason',
      '| Reason | Count |',
      '| --- | --- |',
      table(turnoverRows.length ? turnoverRows : [['(none)', '0']]),
      '',
      '## Action Mix',
      '| Action | Count | Rate |',
      '| --- | --- | --- |',
      table(actionRows),
      '',
      '## Offense Intent Starts',
      '| Intent | Count |',
      '| --- | --- |',
      table(intentRows.length ? intentRows : [['(none)', '0']]),
      '',
      '## Value Diagnostics',
      '| Metric | Value |',
      '| --- | --- |',
      table(valueDiagRows.value.map((row) => [row.label, row.value])),
      '',
      ...(spatialLiveStepCount.value > 0 ? [
        '## Spatial Diagnostics',
        '| Metric | Value |',
        '| --- | --- |',
        table(spatialRows),
        '',
      ] : []),
      '## Reward Decomposition',
      '| Component | Value |',
      '| --- | --- |',
      table(rewardRows),
      '',
    ].join('\n');
    if (navigator?.clipboard?.writeText) {
      await navigator.clipboard.writeText(md);
      alert('Stats copied to clipboard as Markdown');
    } else {
      const ta = document.createElement('textarea');
      ta.value = md;
      document.body.appendChild(ta);
      ta.select();
      document.execCommand('copy');
      document.body.removeChild(ta);
      alert('Stats copied to clipboard as Markdown');
    }
  } catch (e) {
    console.warn('[Stats] Failed to copy stats markdown', e);
    alert('Failed to copy stats');
  }
}

// Expose for parent (keyboard shortcut)
defineExpose({
  resetStats,
  copyStatsMarkdown,
  submitActions,
  recordEpisodeStats,
  applyEvaluationStats,
  showStatsTab,
  getSelectedActions,
  getRandomStartTemplateOptions,
  getRandomSelfPlayStartTemplateOptions,
  getPassLabBoardConfig,
  handlePassLabPlacementUpdate,
});

const isDefense = computed(() => {
  if (!props.gameState || props.activePlayerId === null) return false;
  return props.gameState.defense_ids.includes(props.activePlayerId);
});

const userControlledPlayerIds = computed(() => {
  if (!props.gameState || !props.gameState.user_team_name) {
    return [];
  }
  if (Array.isArray(props.gameState.user_player_ids)) {
    return props.gameState.user_player_ids;
  }
  return props.gameState.user_team_name === 'OFFENSE' 
    ? props.gameState.offense_ids 
    : props.gameState.defense_ids;
});

// All player IDs for AI mode
const allPlayerIds = computed(() => {
  if (!props.gameState) {
    return [];
  }
  return [...(props.gameState.offense_ids || []), ...(props.gameState.defense_ids || [])];
});

watch(
  [() => props.gameState?.player_rebound_skills, allPlayerIds],
  () => {
    if (!reboundSkillUpdating.value) {
      fillReboundSkillInputsFromGameState();
    }
  },
  { immediate: true, deep: true },
);

const controlsTabPlayerIds = computed(() => {
  // Show Opponent Actions affects board/diagnostic visibility only. Turn
  // Controls must remain limited to the player-owned roster.
  return userControlledPlayerIds.value;
});

const isActivePlayerUserControlled = computed(() => {
  const activePlayerId = Number(props.activePlayerId);
  if (!Number.isFinite(activePlayerId)) return false;
  return userControlledPlayerIds.value.some((playerId) => Number(playerId) === activePlayerId);
});

const offenseIdsLive = computed(() => props.gameState?.offense_ids || []);
const ballHolderSelection = computed(() => props.gameState?.ball_holder ?? null);

function normalizeLegalProbs(probArray, actionMask) {
  if (!Array.isArray(probArray)) return null;
  if (!Array.isArray(actionMask)) return probArray.map((v) => Number(v));

  let total = 0;
  const masked = probArray.map((raw, idx) => {
    const p = Number(raw);
    const allowed = actionMask[idx] > 0;
    if (!Number.isFinite(p) || p <= 0 || !allowed) return 0;
    total += p;
    return p;
  });

  if (total <= 0) return masked;
  return masked.map((p) => p / total);
}

function computeEntropy(probArray, actionMask) {
  const probs = normalizeLegalProbs(probArray, actionMask);
  if (!Array.isArray(probs)) return null;
  let entropy = 0;
  for (const raw of probs) {
    const p = Number(raw);
    if (!Number.isFinite(p) || p <= 0) continue;
    entropy -= p * Math.log(p);
  }
  return entropy;
}

const entropyRows = computed(() => {
  if (!props.gameState || !policyProbabilities.value) return [];
  const offenseIds = props.gameState.offense_ids || [];
  const defenseIds = props.gameState.defense_ids || [];
  const userTeam = props.gameState.user_team_name;
  const stableUserIds = Array.isArray(props.gameState.user_player_ids)
    ? props.gameState.user_player_ids
    : (userTeam === 'DEFENSE' ? defenseIds : offenseIds);
  const opponentHasOwnPolicy = !!props.gameState.opponent_unified_policy_name;

  return allPlayerIds.value.map((pid) => {
    const probs = policyProbabilities.value?.[pid] ?? policyProbabilities.value?.[String(pid)];
    const mask = props.gameState?.action_mask?.[pid];
    const entropy = computeEntropy(probs, mask);
    const isUserTeam = stableUserIds.includes(pid);
    const teamLabel = offenseIds.includes(pid) ? 'Offense' : 'Defense';
    const policyOwner = isUserTeam
      ? `${teamNames.value.player} policy`
      : opponentHasOwnPolicy
        ? `${teamNames.value.opponent} policy`
        : `${teamNames.value.player} policy (mirror)`;

    return { playerId: pid, teamLabel, policyOwner, entropy, isUserTeam };
  });
});

// entropy debug removed

const entropyTotals = computed(() => {
  let playerPolicy = 0;
  let opponentPolicy = 0;
  let hasPlayer = false;
  let hasOpponent = false;

  entropyRows.value.forEach((row) => {
    if (row.entropy === null || row.entropy === undefined) return;
    if (row.isUserTeam) {
      playerPolicy += row.entropy;
      hasPlayer = true;
    } else {
      opponentPolicy += row.entropy;
      hasOpponent = true;
    }
  });

  return {
    playerPolicy: hasPlayer ? playerPolicy : null,
    opponentPolicy: hasOpponent ? opponentPolicy : null,
  };
});

const hasEntropyData = computed(() => entropyRows.value.some((row) => row.entropy !== null && row.entropy !== undefined));
const policyTeamLabel = computed(() => props.gameState?.user_team_name || 'OFFENSE');
const selectorIntentPreferences = computed(() => {
  const payload = props.gameState?.selector_intent_preferences;
  const items = Array.isArray(payload?.intent_probs)
    ? [...payload.intent_probs].sort(
      (a, b) => Number(a?.intent_index ?? 0) - Number(b?.intent_index ?? 0),
    )
    : [];
  return {
    alphaCurrent: payload?.alpha_current ?? null,
    epsCurrent: payload?.eps_current ?? null,
    selectionMode: payload?.selection_mode ?? 'learned_sample',
    valueEstimate: payload?.value_estimate ?? null,
    currentIntentIndex: payload?.current_intent_index ?? null,
    items,
  };
});
const playbookSelectedIntentLabels = computed(() => {
  const indices = Array.isArray(playbookSelectedIntentIndices.value)
    ? playbookSelectedIntentIndices.value
    : [];
  return indices.map((intentIndex) => formatPlayLabel(intentIndex, props.gameState?.play_name_map));
});
function computeSelectorIntentDistributionStats(items, fieldName) {
  const rows = Array.isArray(items) ? items : [];
  if (!rows.length) {
    return {
      entropy: null,
      normalizedEntropy: null,
      klToUniform: null,
      normalizedKlToUniform: null,
    };
  }
  const probs = rows
    .map((item) => Number(item?.[fieldName]))
    .filter((prob) => Number.isFinite(prob) && prob > 0);
  if (!probs.length) {
    return {
      entropy: null,
      normalizedEntropy: null,
      klToUniform: null,
      normalizedKlToUniform: null,
    };
  }
  const entropy = -probs.reduce((sum, prob) => sum + (prob * Math.log(prob)), 0);
  const maxEntropy = Math.log(rows.length);
  const normalizedEntropy = maxEntropy > 0 ? entropy / maxEntropy : null;
  const klToUniform = maxEntropy > 0 ? (maxEntropy - entropy) : 0;
  const normalizedKlToUniform = maxEntropy > 0 ? (klToUniform / maxEntropy) : null;
  return {
    entropy,
    normalizedEntropy,
    klToUniform,
    normalizedKlToUniform,
  };
}

const selectorIntentDistributionStats = computed(() => {
  const items = selectorIntentPreferences.value.items || [];
  return {
    raw: computeSelectorIntentDistributionStats(items, 'raw_prob'),
    mixed: computeSelectorIntentDistributionStats(items, 'mixed_prob'),
    deployed: computeSelectorIntentDistributionStats(items, 'deployed_prob'),
  };
});
const SELECTOR_INTENT_PLOT_MODE_STORAGE_KEY = 'basketworld.selector_intent_plot_mode';
function loadStoredSelectorIntentPlotMode() {
  if (typeof window === 'undefined') return 'deployed';
  try {
    const raw = String(window.localStorage.getItem(SELECTOR_INTENT_PLOT_MODE_STORAGE_KEY) || '').trim().toLowerCase();
    return ['raw', 'mixed', 'deployed'].includes(raw) ? raw : 'deployed';
  } catch (err) {
    console.warn('[PlayerControls] Failed to load selector intent plot mode preference', err);
    return 'deployed';
  }
}
const selectedSelectorIntentPlotMode = ref(loadStoredSelectorIntentPlotMode());
const selectorIntentPlotModeOptions = Object.freeze([
  { value: 'raw', label: 'Raw' },
  { value: 'mixed', label: 'Mixed' },
  { value: 'deployed', label: 'Deployed' },
]);
const selectorIntentPlotField = computed(() => {
  return selectedSelectorIntentPlotMode.value === 'raw'
    ? 'raw_prob'
    : selectedSelectorIntentPlotMode.value === 'mixed'
      ? 'mixed_prob'
      : 'deployed_prob';
});
const selectorIntentPlotLabel = computed(() => {
  return selectedSelectorIntentPlotMode.value === 'raw'
    ? 'Raw'
    : selectedSelectorIntentPlotMode.value === 'mixed'
      ? 'Mixed'
      : 'Deployed';
});
const selectorIntentEntropy = computed(() => {
  const stats = selectorIntentDistributionStats.value?.[selectedSelectorIntentPlotMode.value];
  return stats || {
    entropy: null,
    normalizedEntropy: null,
    klToUniform: null,
    normalizedKlToUniform: null,
  };
});
function getSelectorIntentPlotProb(item) {
  const field = selectorIntentPlotField.value;
  const prob = Number(item?.[field] ?? 0);
  return Number.isFinite(prob) ? prob : 0;
}
watch(selectedSelectorIntentPlotMode, (nextMode) => {
  if (typeof window === 'undefined') return;
  try {
    window.localStorage.setItem(
      SELECTOR_INTENT_PLOT_MODE_STORAGE_KEY,
      String(nextMode || 'deployed'),
    );
  } catch (err) {
    console.warn('[PlayerControls] Failed to persist selector intent plot mode preference', err);
  }
});
const hasSelectorIntentPreferences = computed(() =>
  Array.isArray(selectorIntentPreferences.value.items)
  && selectorIntentPreferences.value.items.length > 0
);
const policyRowsByPlayer = computed(() => {
  if (!props.gameState || !policyProbabilities.value) return [];

  return controlsTabPlayerIds.value.map((pid) => {
    const probs =
      policyProbabilities.value?.[pid] ?? policyProbabilities.value?.[String(pid)];
    const mask = props.gameState?.action_mask?.[pid];
    const normalized = normalizeLegalProbs(probs, mask);
    if (!Array.isArray(normalized)) {
      return { playerId: pid, actions: [] };
    }

    const actions = [];
    for (let i = 0; i < normalized.length && i < actionNames.length; i += 1) {
      const allowed = !Array.isArray(mask) || Number(mask[i]) > 0;
      if (!allowed) continue;
      const prob = Number(normalized[i]);
      if (!Number.isFinite(prob)) continue;
      actions.push({
        action: actionNames[i] || `ACTION_${i}`,
        prob,
      });
    }

    actions.sort((a, b) => String(a.action).localeCompare(String(b.action)));
    return { playerId: pid, actions };
  });
});
const hasPolicyData = computed(() =>
  policyRowsByPlayer.value.some((row) => Array.isArray(row.actions) && row.actions.length > 0)
);

function isSelectedPolicyAction(playerId, actionName) {
  const selected =
    selectedActions.value?.[playerId]
    ?? selectedActions.value?.[String(playerId)]
    ?? null;
  return selected === actionName;
}

const playbookSelectedIntentIndices = computed(() => {
  const maxIntent = Math.max(0, Number(props.gameState?.num_intents || 1) - 1);
  const raw = String(playbookIntentInput.value || '')
    .split(',')
    .map((part) => Number(part.trim()))
    .filter((val) => Number.isFinite(val));
  const out = [];
  for (const val of raw) {
    const idx = Math.max(0, Math.min(maxIntent, Math.round(val)));
    if (!out.includes(idx)) out.push(idx);
  }
  return out;
});
const playbookMaxRolloutsPerIntent = computed(() => PLAYBOOK_MAX_ROLLOUTS_PER_INTENT);
const playbookRolloutsPerIntent = computed(() => {
  const raw = Number(playbookNumRollouts.value || PLAYBOOK_DEFAULT_ROLLOUTS_PER_INTENT);
  const rounded = Number.isFinite(raw) ? Math.round(raw) : PLAYBOOK_DEFAULT_ROLLOUTS_PER_INTENT;
  return Math.max(1, Math.min(playbookMaxRolloutsPerIntent.value, rounded));
});
const playbookTotalRollouts = computed(() =>
  playbookSelectedIntentIndices.value.length * playbookRolloutsPerIntent.value
);

// Shot probability display is handled on the board

// Sample an action from probability distribution
function sampleFromProbabilities(probabilities) {
  const cumSum = [];
  let sum = 0;
  
  for (let i = 0; i < probabilities.length; i++) {
    sum += probabilities[i];
    cumSum.push(sum);
  }
  
  if (sum === 0) return 0; // Default to NOOP if no valid probabilities
  
  const random = Math.random() * sum;
  for (let i = 0; i < cumSum.length; i++) {
    if (random <= cumSum[i]) {
      return i;
    }
  }
  return 0; // Fallback to NOOP
}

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

// Fetch action values for all players (needed for AI mode and display)
async function fetchAllActionValues() {
  if (!props.gameState || (props.gameState.done && !props.isManualStepping)) {
    return;
  }
  
  const allValues = {};
  const allIds = allPlayerIds.value;
  
  // Also calculate min/max for color scaling
  let allNumericValues = [];
  
  for (const playerId of allIds) {
    try {
      const values = await getActionValues(playerId);
      allValues[playerId] = values;
      // Collect numeric values for scaling
      const numericValues = Object.values(values).filter(v => typeof v === 'number');
      allNumericValues.push(...numericValues);
    } catch (error) {
      console.error(`[PlayerControls] Failed to fetch action values for player ${playerId}:`, error);
    }
  }
  
  actionValues.value = allValues;
  
  // Set min/max for color scaling
  if (allNumericValues.length > 0) {
    valueRange.value = {
      min: Math.min(...allNumericValues),
      max: Math.max(...allNumericValues)
    };
  } else {
    valueRange.value = { min: 0, max: 0 };
  }
}

// Watch for game state changes to fetch all action values when needed
watch(() => props.gameState, async (newGameState) => {
  let consumedStoredValues = false;
  if (newGameState && newGameState.action_values) {
    applyStoredActionValues(newGameState.action_values);
    consumedStoredValues = true;
  }
  const snapshotProbs = newGameState?.policy_probabilities;
  if (hasAnyProbabilities(snapshotProbs)) {
    policyProbabilities.value = snapshotProbs;
  } else {
    policyProbabilities.value = null;
  }

  const allowApiFetch = !props.fastSelfPlay && !props.isManualStepping && !props.isReplaying;
  const shouldFetchAIData = newGameState && (!newGameState.done || props.isManualStepping);
  const shouldFetchActionValues = shouldFetchAIData && allowApiFetch && !consumedStoredValues;
  if (shouldFetchActionValues) {
    try {
      await fetchAllActionValues();
    } catch (error) {
      console.error('[PlayerControls] Error during AI data fetch:', error);
    }
  } else if (!newGameState) {
    actionValues.value = null;
    if (!props.isManualStepping) {
      policyProbabilities.value = null;
    }
    valueRange.value = { min: 0, max: 0 };
  }
}, { immediate: true });

watch(
  () => [props.gameState?.num_intents, props.gameState?.intent_commitment_steps],
  ([numIntents, commitment]) => {
    if (!playbookIntentInput.value) {
      const count = Math.max(1, Math.min(4, Number(numIntents || 1)));
      playbookIntentInput.value = Array.from({ length: count }, (_, idx) => idx).join(', ');
    }
    if (!playbookMaxSteps.value || playbookMaxSteps.value <= 0) {
      playbookMaxSteps.value = Math.max(1, Number(commitment || 8));
    }
  },
  { immediate: true },
);


// Watch for the list of players to be populated, then set the first one as active.
// The `immediate` flag ensures this runs on component creation.
watch(allPlayerIds, (newPlayerIds) => {
    if (newPlayerIds && newPlayerIds.length > 0 && props.activePlayerId === null) {
        // Prefer first user-controlled player, otherwise just the first player
        const firstUser = userControlledPlayerIds.value.length > 0 ? userControlledPlayerIds.value[0] : newPlayerIds[0];
        emit('update:activePlayerId', firstUser);
    }
}, { immediate: true });

watch(
  [controlsTabPlayerIds, () => props.activePlayerId],
  ([visibleIds, activePlayerId]) => {
    if (!Array.isArray(visibleIds) || visibleIds.length === 0) return;
    if (activePlayerId === null || activePlayerId === undefined || !visibleIds.includes(activePlayerId)) {
      emit('update:activePlayerId', visibleIds[0]);
    }
  },
  { immediate: true },
);

watch(allPlayerIds, (newPlayerIds) => {
  if (!newPlayerIds || !newPlayerIds.length) {
    advisorSelectedPlayerIds.value = [];
    return;
  }
  // Keep only IDs that still exist
  advisorSelectedPlayerIds.value = advisorSelectedPlayerIds.value.filter(pid => newPlayerIds.includes(pid));
  // Default selection if empty
  if (!advisorSelectedPlayerIds.value.length) {
    const bh = props.gameState?.ball_holder;
    const defaultId = (bh !== null && bh !== undefined && newPlayerIds.includes(bh)) ? bh : newPlayerIds[0];
    advisorSelectedPlayerIds.value = [defaultId];
  }
}, { immediate: true });

watch(() => props.gameState?.ball_holder, (bh) => {
  if (bh === null || bh === undefined) return;
  // If nothing is selected yet, default to the ball handler
  if (!advisorSelectedPlayerIds.value.length) {
    advisorSelectedPlayerIds.value = [bh];
    return;
  }
  // Keep selection in sync if the current selection is not on the floor
  if (!advisorSelectedPlayerIds.value.includes(bh)) {
    const newList = [...advisorSelectedPlayerIds.value, bh];
    advisorSelectedPlayerIds.value = Array.from(new Set(newList));
  }
}, { immediate: true });

watch([advisorSelectedPlayerIds, advisorMaxDepth, advisorTimeBudget, advisorExplorationC, advisorUsePriors], () => {
  if (useMctsForStep.value) {
    emit('mcts-options-changed', buildMctsOptions());
  }
});

watch(() => props.initialUseMcts, (val) => {
  useMctsForStep.value = !!val;
}, { immediate: true });

// When backend runs MCTS on step, surface results in the table
watch(() => props.mctsResults, (newResults) => {
  if (newResults && typeof newResults === 'object') {
    advisorResults.value = { ...newResults };
  } else if (newResults === null) {
    advisorResults.value = {};
  }
});

const actionNames = Object.values({
  0: "NOOP", 
  1: "MOVE_E", 2: "MOVE_NE", 3: "MOVE_NW", 4: "MOVE_W", 5: "MOVE_SW", 6: "MOVE_SE", 
  7: "SHOOT", 
  8: "PASS_E", 9: "PASS_NE", 10: "PASS_NW", 11: "PASS_W", 12: "PASS_SW", 13: "PASS_SE"
});

function getLegalActions(playerId) {
  if (!props.gameState.action_mask || !props.gameState.action_mask[playerId]) {
    return [];
  }
  const mask = props.gameState.action_mask[playerId];
  const legalActions = [];
  for (let i = 0; i < mask.length; i++) {
    if (mask[i] === 1 && i < actionNames.length) {
      legalActions.push(actionNames[i]);
    }
  }

  // Hard invariant for UI correctness: only current ball holder can shoot/pass.
  if (!isBallHolderPlayer(playerId)) {
    return legalActions.filter((action) => action !== 'SHOOT' && !action.startsWith('PASS_'));
  }
  
  return legalActions;
}

function sanitizeSelectionsToCurrentLegality() {
  if (!props.gameState?.action_mask) return;
  const nextSelections = { ...selectedActions.value };
  const nextTargets = { ...selectedPassTargets.value };
  let changed = false;

  for (const [rawPid, rawAction] of Object.entries(nextSelections)) {
    const pid = Number(rawPid);
    const action = typeof rawAction === 'string' ? rawAction : '';
    if (!Number.isFinite(pid) || !action) {
      delete nextSelections[rawPid];
      delete nextTargets[rawPid];
      changed = true;
      continue;
    }

    const legal = getLegalActions(pid);
    const legalPassExists = legal.some((a) => a.startsWith('PASS_'));
    const isPassAction = action.startsWith('PASS_') || action.startsWith('PASS->');

    if (isPassAction) {
      if (isPointerPassMode.value && !isBallHolderPlayer(pid)) {
        delete nextSelections[rawPid];
        delete nextTargets[rawPid];
        changed = true;
        continue;
      }
      if (!legalPassExists) {
        delete nextSelections[rawPid];
        delete nextTargets[rawPid];
        changed = true;
        continue;
      }
      if (isPointerPassMode.value) {
        const resolvedTarget = resolvePointerPassTarget(pid, action);
        if (!Number.isFinite(Number(resolvedTarget))) {
          delete nextSelections[rawPid];
          delete nextTargets[rawPid];
          changed = true;
          continue;
        }
        if (Number(nextTargets[rawPid]) !== Number(resolvedTarget)) {
          nextTargets[rawPid] = Number(resolvedTarget);
          changed = true;
        }
      } else if (!legal.includes(action)) {
        delete nextSelections[rawPid];
        delete nextTargets[rawPid];
        changed = true;
      }
      continue;
    }

    if (!legal.includes(action)) {
      delete nextSelections[rawPid];
      delete nextTargets[rawPid];
      changed = true;
    }
  }

  for (const rawPid of Object.keys(nextTargets)) {
    const action = String(nextSelections[rawPid] || '');
    if (!action.startsWith('PASS')) {
      delete nextTargets[rawPid];
      changed = true;
    }
  }

  if (changed) {
    selectedActions.value = nextSelections;
    selectedPassTargets.value = nextTargets;
  }
}

function isSelectionLegalForPlayer(playerId, actionName) {
  const pid = Number(playerId);
  const action = typeof actionName === 'string' ? actionName : '';
  if (!Number.isFinite(pid) || !action) return false;
  if (action === 'SHOOT' && !isBallHolderPlayer(pid)) {
    return false;
  }

  const legal = getLegalActions(pid);
  if (!legal.length) return false;

  const isPassAction = action.startsWith('PASS_') || action.startsWith('PASS->');
  if (!isPassAction) {
    return legal.includes(action);
  }

  if (!isPointerPassMode.value) {
    return legal.includes(action);
  }

  if (!isBallHolderPlayer(pid)) {
    return false;
  }

  const hasLegalPass = legal.some((a) => a.startsWith('PASS_'));
  if (!hasLegalPass) return false;
  const resolvedTarget = resolvePointerPassTarget(pid, action);
  return Number.isFinite(Number(resolvedTarget));
}

function getEffectiveSelectedAction(playerId) {
  const selection = selectedActions.value?.[playerId];
  if (!selection) return '';
  return isSelectionLegalForPlayer(playerId, selection) ? selection : '';
}

function getPassStealProbability(move, playerId) {
  // Check if pass steal probabilities were calculated for this move
  // This shows the risk of passing TO this teammate (if they're in the dict)
  if (move.passStealProbabilities && move.passStealProbabilities[playerId] !== undefined) {
    return move.passStealProbabilities[playerId];
  }
  
  return null;
}

function getDefenderPressureProbability(move, playerId) {
  // Check if this player has defender pressure info
  if (!move.actionResults || !move.actionResults.defender_pressure) {
    return null;
  }
  
  const pressureInfo = move.actionResults.defender_pressure[playerId];
  if (!pressureInfo || pressureInfo.total_pressure_prob === undefined) {
    return null;
  }
  
  return pressureInfo.total_pressure_prob;
}

function getShotResultInfo(move, playerId) {
  const shots = move?.actionResults?.shots;
  if (!shots || typeof shots !== 'object') return null;
  const shot = shots[String(playerId)] ?? shots[Number(playerId)];
  if (!shot || typeof shot !== 'object') return null;
  const probability = Number(shot.probability ?? shot.shooter_fg_pct ?? shot.shot_probability_final);
  if (!Number.isFinite(probability)) return null;
  const shotType = shot.shot_type !== undefined ? Number(shot.shot_type) : null;
  const isThree = shot.is_three === true || shot.is_three === 'true' || shotType === 3;
  const isDunk = shotType === 1;
  return {
    probability,
    label: isDunk ? 'DUNK' : (isThree ? '3PT' : '2PT'),
    success: shot.success === true || shot.success === 'true' || shot.success === 1,
  };
}

function getReboundContestProbability(move, playerId) {
  const rebounds = Array.isArray(move?.actionResults?.rebounds)
    ? move.actionResults.rebounds
    : (move?.actionResults?.rebound ? [move.actionResults.rebound] : []);
  const numericPlayerId = Number(playerId);
  if (!Number.isFinite(numericPlayerId) || rebounds.length === 0) {
    return null;
  }
  for (const rebound of rebounds) {
    const rows = Array.isArray(rebound?.winner_probs) ? rebound.winner_probs : [];
    const row = rows.find((candidate) => Number(candidate?.player_id) === numericPlayerId);
    if (!row) continue;
    const prob = Number(row.conditional_prob);
    if (!Number.isFinite(prob) || prob <= 0) continue;
    return {
      prob,
      eligible: row.eligible !== false && row.eligible !== 'false' && row.eligible !== 0,
      contestMode: row.contest_mode || rebound.contest_mode || null,
      fallbackGlobal: row.contest_fallback_global === true || row.contest_fallback_global === 'true',
    };
  }
  return null;
}

function handleActionSelected(action) {
  if (props.disabled || !isActivePlayerUserControlled.value) return;
  if (props.activePlayerId !== null) {
    // If the same action is clicked again, deselect it. Otherwise, select the new one.
    if (selectedActions.value[props.activePlayerId] === action) {
      delete selectedActions.value[props.activePlayerId];
      delete selectedPassTargets.value[props.activePlayerId];
    } else {
      selectedActions.value[props.activePlayerId] = action;
      if (!action.startsWith('PASS_') || !isPointerPassMode.value) {
        delete selectedPassTargets.value[props.activePlayerId];
      }
      // Optional: automatically switch to next player only when a new action is chosen
      const currentIndex = userControlledPlayerIds.value.indexOf(props.activePlayerId);
      const nextIndex = (currentIndex + 1) % userControlledPlayerIds.value.length;
      emit('update:activePlayerId', userControlledPlayerIds.value[nextIndex]);
    }
    // If parent provided external selections (self-play), clear them so AI mode resumes fresh
    if (props.externalSelections) {
      // Emit a harmless update to notify parent to clear external selections if desired
      // Parent reads this indirectly by starting self-play; on manual override we stop mirroring
    }
  }
}

const activePassTargets = computed(() => {
  const active = props.activePlayerId;
  if (active === null || active === undefined) return [];
  return getPointerPassTeammatesForPlayer(active);
});

const activeCanSelectPointerPass = computed(() => {
  if (!isPointerPassMode.value) return false;
  if (props.activePlayerId === null || props.activePlayerId === undefined) return false;
  if (!isActivePlayerUserControlled.value) return false;
  if (!isBallHolderPlayer(props.activePlayerId)) return false;
  const legal = getLegalActions(props.activePlayerId);
  return legal.some(action => action.startsWith('PASS_'));
});

function handlePointerPassTargetSelected(targetId) {
  if (props.disabled || !isActivePlayerUserControlled.value || !isPointerPassMode.value) return;
  if (props.activePlayerId === null || props.activePlayerId === undefined) return;
  const pid = Number(props.activePlayerId);
  const tid = Number(targetId);
  if (!Number.isFinite(tid)) return;
  if (!activeCanSelectPointerPass.value) return;

  const alreadySelected = (
    selectedActions.value[pid]
    && selectedActions.value[pid].startsWith('PASS_')
    && Number(selectedPassTargets.value[pid]) === tid
  );
  if (alreadySelected) {
    delete selectedActions.value[pid];
    delete selectedPassTargets.value[pid];
    return;
  }

  selectedActions.value[pid] = 'PASS_E';
  selectedPassTargets.value[pid] = tid;

  const currentIndex = userControlledPlayerIds.value.indexOf(pid);
  const nextIndex = (currentIndex + 1) % userControlledPlayerIds.value.length;
  emit('update:activePlayerId', userControlledPlayerIds.value[nextIndex]);
}

function buildMctsOptions() {
  if (!useMctsForStep.value) return null;
  const targets = getAdvisorTargets();
  return {
    use_mcts: true,
    player_ids: targets,
    max_depth: advisorMaxDepth.value,
    time_budget_ms: advisorTimeBudget.value,
    exploration_c: advisorExplorationC.value,
    use_priors: advisorUsePriors.value,
  };
}

function submitActions() {
  let actionsToSubmit = {};

  // Player AI controls only the user team. In manual mode, omit opponents so
  // the backend always obtains their actions from the configured opponent policy.
  const playersToSubmit = props.aiMode
    ? allPlayerIds.value
    : userControlledPlayerIds.value;
  const mctsTargets = useMctsForStep.value ? new Set(getAdvisorTargets()) : new Set();

  for (const playerId of playersToSubmit) {
    // If MCTS is set to override this player, omit the explicit action so the backend can fill it
    if (mctsTargets.has(playerId)) continue;
    // If a selection exists, use it. Otherwise send 0 (NOOP). In manual mode
    // this applies only to the user team; opponent IDs are intentionally omitted.
    const actionName = getEffectiveSelectedAction(playerId) || 'NOOP';
    const pointerTarget = resolvePointerPassTarget(playerId, actionName);
    const hasPointerTarget = Number.isFinite(Number(pointerTarget));
    if (isPointerPassMode.value && actionName.startsWith('PASS_') && hasPointerTarget) {
      actionsToSubmit[playerId] = {
        type: 'PASS',
        target: Number(pointerTarget),
      };
    } else {
      const actionIndex = actionNames.indexOf(actionName);
      actionsToSubmit[playerId] = actionIndex !== -1 ? actionIndex : 0;
    }
  }
  
  // Track moves for the selected team
  const currentTurn = props.moveHistory.filter(m => !m?.isNoteRow).length + 1;
  const teamMoves = {};
  
  for (const playerId of playersToSubmit) {
    const actionName = getEffectiveSelectedAction(playerId) || 'NOOP';
    const pointerTarget = resolvePointerPassTarget(playerId, actionName);
    const hasPointerTarget = Number.isFinite(Number(pointerTarget));
    if (isPointerPassMode.value && actionName.startsWith('PASS_') && hasPointerTarget) {
      teamMoves[`Player ${playerId}`] = `PASS->${Number(pointerTarget)}`;
    } else {
      teamMoves[`Player ${playerId}`] = actionName;
    }
  }
  
  emit('move-recorded', {
    turn: currentTurn,
    moves: teamMoves,
    mctsPlayers: Array.from(mctsTargets),
  });
  
  emit('actions-submitted', actionsToSubmit);

  // Emit current MCTS options (or null) so parent can include in step
  emit('mcts-options-changed', buildMctsOptions());
  
  // Clear local selections after submit; next state/policy snapshot repopulates as needed.
  selectedActions.value = {};
  selectedPassTargets.value = {};
  // Reset to first available player (prefer user team)
  if (userControlledPlayerIds.value.length > 0) {
    emit('update:activePlayerId', userControlledPlayerIds.value[0]);
  } else if (allPlayerIds.value.length > 0) {
    emit('update:activePlayerId', allPlayerIds.value[0]);
  }
}

function getSelectedActions() {
  // Return current selections for parent to use
  return { ...selectedActions.value };
}

function getControlPadLegalActions(playerId) {
  const legal = getLegalActions(playerId);
  if (!isPointerPassMode.value) return legal;
  return legal.filter(action => !action.startsWith('PASS_'));
}

function getSelectedActionDisplay(playerId) {
  const selection = getEffectiveSelectedAction(playerId);
  if (!selection || selection === 'NOOP') return '';
  const isPassAction = selection.startsWith('PASS_') || selection.startsWith('PASS->');
  if (!isPassAction) {
    return selection;
  }
  const target = resolvePointerPassTarget(playerId, selection);
  if (Number.isFinite(Number(target))) {
    return `PASS->${Number(target)}`;
  }
  return selection;
}

function getSelectedActionBadge(playerId) {
  const label = getSelectedActionDisplay(playerId);
  if (!label) return '';
  if (label.startsWith('MOVE_')) return 'M';
  if (label.startsWith('PASS->')) return `P${label.replace('PASS->', '')}`;
  if (label.startsWith('PASS_')) return 'P';
  return label;
}

function shouldDisplaySelectedAction(playerId) {
  if (playerId === null || playerId === undefined) return false;
  if (props.showOpponentActions) return true;
  return userControlledPlayerIds.value.includes(Number(playerId));
}

function getAdvisorTargets() {
  const ids = advisorSelectedPlayerIds.value || [];
  if (ids.length > 0) {
    return Array.from(new Set(ids.map(pid => Number(pid))));
  }
  // Fallback to active player if nothing is selected
  if (props.activePlayerId !== null && props.activePlayerId !== undefined) {
    return [Number(props.activePlayerId)];
  }
  return [];
}

async function runAdvisor() {
  advisorLoading.value = true;
  advisorError.value = null;
  advisorResults.value = {};
  advisorProgress.value = 0;
  const targets = getAdvisorTargets();
  if (!targets.length) {
    advisorError.value = 'Select at least one player.';
    advisorLoading.value = false;
    return;
  }
  try {
    const payload = {
      max_depth: advisorMaxDepth.value,
      time_budget_ms: advisorTimeBudget.value,
      exploration_c: advisorExplorationC.value,
      use_priors: advisorUsePriors.value,
    };
    const results = {};
    let completed = 0;
    for (const pid of targets) {
      const res = await mctsAdvise({ ...payload, player_id: pid });
      results[pid] = res?.advice || null;
      completed += 1;
      advisorProgress.value = targets.length ? completed / targets.length : 1;
    }
    advisorResults.value = results;
  } catch (err) {
    advisorError.value = err?.message || 'Failed to fetch advice';
  } finally {
    advisorProgress.value = 1;
    advisorLoading.value = false;
  }
}

function applyAdvisorAction() {
  const targets = getAdvisorTargets();
  if (!targets.length) return;
  let errorMsg = null;
  const newSelections = { ...selectedActions.value };
  for (const pid of targets) {
    const res = advisorResults.value?.[pid];
    if (!res || res.action === undefined || res.action === null) continue;
    const actionIdx = Number(res.action);
    const actionName = actionNames[actionIdx] || 'NOOP';
    const legal = getLegalActions(pid);
    if (legal.length > 0 && !legal.includes(actionName)) {
      errorMsg = `Advisor suggested ${actionName} for Player ${pid}, but it is not legal now.`;
      continue;
    }
    newSelections[pid] = actionName;
  }
  selectedActions.value = newSelections;
  emit('selections-changed', buildDisplaySelections(selectedActions.value));
  advisorError.value = errorMsg;
}

function toggleUseMcts(val) {
  useMctsForStep.value = val;
  emit('mcts-toggle-changed', val);
  emit('mcts-options-changed', buildMctsOptions());
}

// Watch for AI mode or deterministic mode changes to pre-select actions
watch([() => props.aiMode, () => props.deterministic, () => props.opponentDeterministic, () => props.showOpponentActions], ([newAiMode, newDeterministic, newOpponentDeterministic]) => {
  // If parent is driving selections (self-play), don't override
  if (props.externalSelections) return;
  
  try {
    if (newAiMode || props.showOpponentActions) {
      // Player AI previews both teams. In manual-player mode, Show Opponent
      // Actions previews only the opponent policy; the player team remains
      // under manual control.
      const newSelections = {};
      const allIds = newAiMode
        ? allPlayerIds.value
        : allPlayerIds.value.filter(
          (playerId) => !userControlledPlayerIds.value.includes(playerId),
        );
      
      for (const playerId of allIds) {
        const legalActions = getLegalActions(playerId);
        
        if (legalActions.length > 0) {
          let selectedAction = null;
          
          // Determine if this is a user or opponent player to apply correct deterministic setting
          const isUserPlayer = userControlledPlayerIds.value.includes(playerId);
          const useDeterministic = isUserPlayer ? newDeterministic : newOpponentDeterministic;
          
          if (policyProbabilities.value && (policyProbabilities.value[playerId] || policyProbabilities.value[String(playerId)])) {
            const probs = policyProbabilities.value[playerId] || policyProbabilities.value[String(playerId)];
            
            if (useDeterministic) {
              // Deterministic: mimic policy.predict(..., deterministic=True) → argmax of policy distribution
              let bestIdx = -1;
              let bestProb = -1;
              for (let i = 0; i < probs.length && i < actionNames.length; i++) {
                const name = actionNames[i];
                if (!legalActions.includes(name)) continue;
                if (probs[i] > bestProb) {
                  bestProb = probs[i];
                  bestIdx = i;
                }
              }
              if (bestIdx >= 0) {
                selectedAction = actionNames[bestIdx];
              }
            } else {
              // Probabilistic: Sample from policy probabilities
              const legalActionIndices = [];
              const legalProbs = [];
              
              for (let i = 0; i < probs.length && i < actionNames.length; i++) {
                if (legalActions.includes(actionNames[i])) {
                  legalActionIndices.push(i);
                  legalProbs.push(probs[i]);
                }
              }
              
              if (legalProbs.length > 0) {
                const sampledIndex = sampleFromProbabilities(legalProbs);
                const actionIndex = legalActionIndices[sampledIndex];
                selectedAction = actionNames[actionIndex];
              }
            }
          }
          
          if (selectedAction) {
            newSelections[playerId] = selectedAction;
          }
        }
      }
      
      selectedActions.value = newSelections;
      selectedPassTargets.value = {};
    } else {
      // Clear selections when AI mode is disabled
      selectedActions.value = {};
      selectedPassTargets.value = {};
    }
  } catch (error) {
    console.error('[PlayerControls] Error in AI mode watch:', error);
  }
});

// Re-sample probabilistic actions whenever policy probabilities update
watch([() => policyProbabilities.value, () => props.showOpponentActions], () => {
  if (props.externalSelections) return;
  try {
    if (!policyProbabilities.value) {
      return;
    }

    const allIds = props.aiMode
      ? allPlayerIds.value
      : (props.showOpponentActions
        ? allPlayerIds.value.filter(
          (playerId) => !userControlledPlayerIds.value.includes(playerId),
        )
        : []);
    if (allIds.length === 0) return;

    // Keep any manually selected player-team actions while refreshing the
    // visible opponent-policy preview.
    const newSelections = props.aiMode ? {} : { ...selectedActions.value };

    for (const playerId of allIds) {
      const legalActions = getLegalActions(playerId);
      const playerProbs = policyProbabilities.value?.[playerId] ?? policyProbabilities.value?.[String(playerId)];
      if (!playerProbs || legalActions.length === 0) continue;

      // Build list of legal (index, prob)
      const legalActionIndices = [];
      const legalProbs = [];
      for (let i = 0; i < playerProbs.length && i < actionNames.length; i++) {
        if (legalActions.includes(actionNames[i])) {
          legalActionIndices.push(i);
          legalProbs.push(playerProbs[i]);
        }
      }

      if (legalProbs.length === 0) continue;

      // Determine if this is a user or opponent player to apply correct deterministic setting
      const isUserPlayer = userControlledPlayerIds.value.includes(playerId);
      const useDeterministic = isUserPlayer ? props.deterministic : props.opponentDeterministic;

      if (useDeterministic) {
        // Deterministic: argmax among legal
        let bestIdxLocal = 0;
        let bestProb = -1;
        for (let j = 0; j < legalProbs.length; j++) {
          if (legalProbs[j] > bestProb) {
            bestProb = legalProbs[j];
            bestIdxLocal = j;
          }
        }
        const actionIndex = legalActionIndices[bestIdxLocal];
        const selectedAction = actionNames[actionIndex];
        newSelections[playerId] = selectedAction;
      } else {
        // Probabilistic: sample among legal
        const sampledIndex = sampleFromProbabilities(legalProbs);
        const actionIndex = legalActionIndices[sampledIndex];
        const selectedAction = actionNames[actionIndex];
        newSelections[playerId] = selectedAction;
      }
    }

    if (Object.keys(newSelections).length > 0) {
      selectedActions.value = newSelections;
      selectedPassTargets.value = {};
    }
  } catch (error) {
    console.error('[PlayerControls] Error in policyProbabilities watch:', error);
  }
}, { immediate: true });

// Disable Q-value-driven deterministic preselection to match analytics behavior
watch(() => actionValues.value, () => { /* no-op for deterministic mode */ });

// Shot probability helpers removed

// Fetch rewards from API
const fetchRewards = async () => {
  try {
    const data = await getRewards();
    rewardHistory.value = data.reward_history || [];
    episodeRewards.value = data.episode_rewards || { offense: 0.0, defense: 0.0 };
    rewardParams.value = data.reward_params || null;
    mlflowPhiParams.value = data.mlflow_phi_params || null;
    phiParamsSource.value = data.phi_params_source || null;
  } catch (error) {
    console.error('Failed to fetch rewards:', error);
  }
};

// Watch for game state changes to update rewards and clear moves
watch(() => props.gameState, (newState, oldState) => {
  if (newState) {
    fetchRewards();
    
    // Move history clearing is now handled by parent component
  }
}, { deep: true });

// Watch for when user switches to Rewards tab
watch(() => activeTab.value, (newTab) => {
  if (newTab === 'rewards') {
    fetchRewards();
  }
});

onMounted(() => {
  isMounted.value = true;
  fetchRewards();
  nextTick(() => {
    refreshTabsTeleportTarget();
    setTimeout(() => refreshTabsTeleportTarget(), 0);
  });
  emit('active-tab-changed', activeTab.value);
});

onBeforeUnmount(() => {
  stopPlaybookProgressPolling();
});

watch(resolvedTabsMount, () => {
  nextTick(() => refreshTabsTeleportTarget());
});

watch(tabsMountTargetEl, () => {
  nextTick(() => refreshTabsTeleportTarget());
});

// Record stats once on episode completion (but skip during evaluation mode)
watch(() => props.gameState?.done, async (done, prevDone) => {
  if (done && !prevDone && props.gameState && !props.isReplaying && !props.isEvaluating) {
    try { await recordEpisodeStats(props.gameState); } catch (e) { console.warn('[Stats] record failed', e); }
  }
});

// Backend probability is declared at the top

const passProbabilities = computed(() => {
  // For now, return empty object - this was likely removed in previous changes
  return {};
});

// shotProbability computed removed

// Keep local selections in sync with externally applied selections during self-play
watch(() => props.externalSelections, (newSelections) => {
  if (newSelections && typeof newSelections === 'object') {
    // Replace entire selection map to match applied actions
    selectedActions.value = { ...newSelections };
    selectedPassTargets.value = {};
    sanitizeSelectionsToCurrentLegality();
  }
});

watch(
  [
    () => props.gameState?.action_mask,
    () => props.gameState?.ball_holder,
    () => props.gameState?.offense_ids,
    () => props.gameState?.defense_ids,
    isPointerPassMode,
  ],
  () => {
    sanitizeSelectionsToCurrentLegality();
  },
  { deep: true }
);

watch(isPointerPassMode, (enabled) => {
  if (!enabled) {
    selectedPassTargets.value = {};
  }
});

import PhiShaping from './PhiShaping.vue';
import { ref as vueRef } from 'vue';
const phiRef = vueRef(null);

// Observation parsing utilities
function getAngleDescription(cosAngle) {
  if (!Number.isFinite(cosAngle)) return '';
  const angle = Math.max(-1, Math.min(1, cosAngle));
  const absAngle = Math.abs(angle);
  if (absAngle < 0.05) return '➡️ On basket line';
  if (absAngle < 0.25) return angle > 0 ? '↗️ Left of basket line' : '↘️ Right of basket line';
  if (absAngle < 0.5) return angle > 0 ? '⬆️ Far left of basket line' : '⬇️ Far right of basket line';
  if (absAngle < 0.75) return angle > 0 ? '⬅️ Behind-left' : '➡️ Behind-right';
  return angle > 0 ? '⬅️ Opposite direction' : '➡️ Opposite direction';
}

function formatAngleValue(cosAngle) {
  const numeric = Number.isFinite(cosAngle) ? cosAngle : 0;
  const clamped = Math.max(-1, Math.min(1, numeric));
  const degrees = clamped * 180;
  return `${clamped.toFixed(4)} (${degrees.toFixed(1)}°)`;
}

function formatTokenValue(value) {
  const numeric = Number(value);
  if (!Number.isFinite(numeric)) return '—';
  return numeric.toFixed(4);
}

function formatAttentionValue(value) {
  if (value === null || value === undefined || value === '') return '—';
  const numeric = Number(value);
  return Number.isFinite(numeric) ? (numeric === 0 ? '0' : numeric.toPrecision(2)) : '—';
}

function attentionColor(value) {
  const numeric = Number(value);
  if (!Number.isFinite(numeric)) {
    return { r: 15, g: 23, b: 42, a: 0.0 };
  }
  const range = attentionRange.value;
  const denom = range.max - range.min;
  const normalized = denom > 0 ? (numeric - range.min) / denom : 0;
  const intensity = Math.max(0, Math.min(1, normalized));
  const start = { r: 59, g: 130, b: 246 }; // blue-500
  const end = { r: 249, g: 115, b: 22 }; // orange-500
  const r = Math.round(start.r + (end.r - start.r) * intensity);
  const g = Math.round(start.g + (end.g - start.g) * intensity);
  const b = Math.round(start.b + (end.b - start.b) * intensity);
  const a = 0.12 + intensity * 0.75;
  return { r, g, b, a };
}

function attentionCellStyle(value) {
  const color = attentionColor(value);
  return {
    backgroundColor: `rgba(${color.r}, ${color.g}, ${color.b}, ${color.a.toFixed(3)})`,
  };
}

// Computed properties for observation parsing
const offenseIds = computed(() => props.gameState?.offense_ids || []);
const defenseIds = computed(() => props.gameState?.defense_ids || []);

function formatOffenseId(index) {
  const ids = offenseIds.value;
  if (Number.isInteger(ids[index])) return ids[index];
  return index;
}

function formatDefenseId(index) {
  const ids = defenseIds.value;
  if (Number.isInteger(ids[index])) return ids[index];
  return offenseIds.value.length + index;
}

const numDefenders = computed(() => {
  if (!props.gameState) return 0;
  return props.gameState.defense_ids?.length || 0;
});

const numOffenders = computed(() => {
  if (!props.gameState) return 0;
  return props.gameState.offense_ids?.length || 0;
});

const playerPositionRows = computed(() => {
  if (!props.gameState || !props.gameState.obs) return [];
  const obs = props.gameState.obs;
  const nPlayers = (props.gameState.offense_ids?.length || 0) + (props.gameState.defense_ids?.length || 0);
  // First nPlayers*2 elements
  return obs.slice(0, nPlayers * 2);
});

const ballHolderOHE = computed(() => {
  if (!props.gameState || !props.gameState.obs) return [];
  const obs = props.gameState.obs;
  const nPlayers = (props.gameState.offense_ids?.length || 0) + (props.gameState.defense_ids?.length || 0);
  const startIdx = nPlayers * 2;
  return obs.slice(startIdx, startIdx + nPlayers);
});

const shotClockValue = computed(() => {
  const meta = obsMeta.value;
  const obs = props.gameState?.obs;
  if (!meta || !obs) return 0;
  return Number(obs[meta.shotClockIdx] || 0);
});

const pressureExposureObsValue = computed(() => {
  const meta = obsMeta.value;
  const obs = props.gameState?.obs;
  if (!meta || !obs || meta.pressureExposureIdx === null) return 0;
  return Number(obs[meta.pressureExposureIdx] || 0);
});

const teamEncodingRows = computed(() => {
  const meta = obsMeta.value;
  const obs = props.gameState?.obs;
  if (!meta || !obs) return [];
  return obs.slice(meta.teamEncodingStart, meta.teamEncodingStart + meta.nPlayers);
});

const ballHandlerPositionRows = computed(() => {
  const meta = obsMeta.value;
  const obs = props.gameState?.obs;
  if (!meta || !obs) return [];
  return obs.slice(meta.ballHandlerStart, meta.ballHandlerStart + 2);
});

const hoopVectorRows = computed(() => {
  const meta = obsMeta.value;
  const obs = props.gameState?.obs;
  if (!meta || !obs || meta.hoopLen === 0) return [];
  return obs.slice(meta.hoopStart, meta.hoopStart + meta.hoopLen);
});

const obsMeta = computed(() => {
  const gs = props.gameState;
  if (!gs || !gs.obs) return null;
  const nOffense = gs.offense_ids?.length || 0;
  const nDefense = gs.defense_ids?.length || 0;
  const nPlayers = nOffense + nDefense;
  const allPairsSize = nOffense * nDefense;
  const offensePairs = (nOffense * (nOffense - 1)) / 2;
  const defensePairs = (nDefense * (nDefense - 1)) / 2;
  const teammatePairCount = offensePairs + defensePairs;
  const teammateDistanceSize = teammatePairCount;
  const teammateAngleSize = (nOffense * (nOffense - 1)) + (nDefense * (nDefense - 1));
  let offset = 0;
  offset += nPlayers * 2; // player positions
  offset += nPlayers; // ball holder one-hot
  const shotClockIdx = offset;
  offset += 1;
  // Pressure exposure was inserted after shot clock in the flat observation schema.
  const pressureExposureIdx = offset;
  offset += 1;
  const teamEncodingStart = offset;
  offset += nPlayers;
  const ballHandlerStart = offset;
  offset += 2;
  const hoopLen = gs.include_hoop_vector ? 2 : 0;
  const hoopStart = offset;
  offset += hoopLen;
  const allPairsDistancesStart = offset;
  offset += allPairsSize;
  const allPairsAnglesStart = offset;
  offset += allPairsSize;
  const teammateDistanceStart = offset;
  offset += teammateDistanceSize;
  const teammateAngleStart = offset;
  offset += teammateAngleSize;
  const laneStepsStart = offset;
  const laneStepsLen = nPlayers;
  offset += laneStepsLen;
  const expectedPointsStart = offset;
  const expectedPointsLen = nOffense;
  offset += expectedPointsLen;
  const turnoverStart = offset;
  offset += nOffense;
  const stealStart = offset;
  offset += nOffense;
  const roleFlagIdx = offset;
  offset += 1;
  const offenseSkillDeltaStart = offset;
  const offenseSkillDeltaLen = nOffense * 3;
  offset += offenseSkillDeltaLen;
  return {
    nPlayers,
    shotClockIdx,
    pressureExposureIdx,
    teamEncodingStart,
    ballHandlerStart,
    hoopStart,
    hoopLen,
    allPairsDistancesStart,
    allPairsAnglesStart,
    allPairsSize,
    teammateDistanceStart,
    teammateAngleStart,
    teammateDistanceSize,
    teammateAngleSize,
    laneStepsStart,
    laneStepsLen,
    expectedPointsStart,
    expectedPointsLen,
    turnoverStart,
    stealStart,
    roleFlagIdx,
    offenseSkillDeltaStart,
    offenseSkillDeltaLen,
    nOffense,
    teammatePairCount,
  };
});

const obsTokens = computed(() => props.gameState?.obs_tokens || null);
const tokenFeatureBaseLabels = [
  'q_norm',
  'r_norm',
  'role',
  'has_ball',
  'layup%',
  '3pt%',
  'dunk%',
  'steps',
  'EP',
  'tov%',
  'stl%',
  'dist_to_ball',
  'dist_to_best_ep',
  'dist_to_nearest_opp',
  'dist_to_nearest_team',
];
const tokenFeatureReboundLabels = [
  'dist_to_expected_rebound_target',
  'rebound_skill',
  'rebound_skill_specialist',
  'rebound_win_probability',
];
const tokenGlobalBaseLabels = ['shot_clock', 'pressure_exposure', 'hoop_q_norm', 'hoop_r_norm'];
const tokenGlobalIntentLabels = ['intent_index_norm', 'intent_active', 'intent_visible', 'intent_age_norm'];

const tokenPlayers = computed(() => {
  const players = obsTokens.value?.players;
  return Array.isArray(players) ? players : [];
});

const tokenFeatureLabels = computed(() => {
  const maxLen = tokenPlayers.value.reduce((acc, row) => {
    if (!Array.isArray(row)) return acc;
    return Math.max(acc, row.length);
  }, 0);
  if (maxLen <= 0) return tokenFeatureBaseLabels;
  const provided = obsTokens.value?.players_labels;
  if (Array.isArray(provided) && provided.length > 0) {
    const labels = provided.slice(0, maxLen);
    while (labels.length < maxLen) labels.push(`feature_`);
    return labels;
  }
  const labels = [...tokenFeatureBaseLabels];
  if (maxLen > labels.length) {
    const reboundTake = Math.min(tokenFeatureReboundLabels.length, maxLen - labels.length);
    labels.push(...tokenFeatureReboundLabels.slice(0, reboundTake));
  }
  while (labels.length < maxLen) {
    labels.push(`feature_${labels.length}`);
  }
  return labels.slice(0, maxLen);
});

const tokenGlobals = computed(() => {
  const globals = obsTokens.value?.globals;
  return Array.isArray(globals) ? globals : [];
});

const tokenGlobalLabels = computed(() => {
  const provided = obsTokens.value?.globals_labels;
  if (Array.isArray(provided) && provided.length > 0) {
    const labels = provided.slice(0, tokenGlobals.value.length).map((label) => (
      isGameClockGame.value && label === 'possessions_remaining_norm'
        ? 'game_clock_remaining_norm'
        : label
    ));
    const hasReboundWinProbability = tokenPlayers.value.some(
      (row) => Array.isArray(row) && row.length > 18
    );
    if (
      hasReboundWinProbability
      && tokenGlobals.value.length > 7
      && labels.length === 7
    ) {
      labels.push('offensive_rebound_probability');
    }
    while (labels.length < tokenGlobals.value.length) {
      labels.push('global_' + labels.length);
    }
    return labels;
  }
  const labels = [...tokenGlobalBaseLabels];
  const extras = Math.max(0, tokenGlobals.value.length - labels.length);
  if (extras > 0) {
    const intentTake = Math.min(tokenGlobalIntentLabels.length, extras);
    labels.push(...tokenGlobalIntentLabels.slice(0, intentTake));
    for (let idx = intentTake; idx < extras; idx += 1) {
      labels.push('global_' + (tokenGlobalBaseLabels.length + idx));
    }
  }
  return labels;
});

const attentionObserverView = ref('player');
const tokenAttentionByObserver = computed(() => obsTokens.value?.attention_by_observer || null);
const tokenAttentionObserverOptions = computed(() => {
  const byObserver = tokenAttentionByObserver.value;
  if (!byObserver || typeof byObserver !== 'object') return [];
  const options = [];
  if (byObserver.player) options.push({ value: 'player', label: teamNames.value.player });
  if (byObserver.opponent) options.push({ value: 'opponent', label: teamNames.value.opponent });
  if (!options.length) {
    if (byObserver.offense) options.push({ value: 'offense', label: 'Offense' });
    if (byObserver.defense) options.push({ value: 'defense', label: 'Defense' });
  }
  return options;
});
const tokenAttention = computed(() => {
  const byObserver = tokenAttentionByObserver.value;
  if (byObserver && typeof byObserver === 'object') {
    const selected = byObserver[attentionObserverView.value];
    if (selected) return selected;
    if (byObserver.player) return byObserver.player;
    if (byObserver.offense) return byObserver.offense;
  }
  return obsTokens.value?.attention || null;
});
const tokenAttentionLabels = computed(() => {
  const state = props.gameState || {};
  return (tokenAttention.value?.labels || []).map(label => {
    if (label === 'CLS_OFF' || label === 'CLS_DEF') {
      const offense = label === 'CLS_OFF';
      const ids = state[offense ? 'offense_ids' : 'defense_ids'] || [];
      const team = playerTeamName(ids[0]) || (offense ? 'Offense' : 'Defense');
      return `Team summary\n${team}`;
    }
    // O/D describe the current role; the suffix is the stable player ID, not
    // an index into that role's lineup. Keep identities through possession changes.
    const match = /^([ODP])(\d+)$/.exec(String(label));
    if (!match) return label; // Other tokens have no known player/team mapping.
    const id = Number(match[2]);
    const team = playerTeamName(id);
    return [formatPlayerIdentity(id), team].filter(Boolean).join('\n');
  });
});
const tokenAttentionAvgWeights = computed(() => tokenAttention.value?.weights_avg || []);
const tokenAttentionHeadWeights = computed(() => tokenAttention.value?.weights_heads || []);
const tokenAttentionHeads = computed(() => tokenAttention.value?.heads ?? null);
const tokenAttentionRuntimeIntentIndex = computed(() => {
  const value = tokenAttention.value?.runtime_intent_index;
  if (value === null || value === undefined || value === 'null') return null;
  return Number.isFinite(Number(value)) ? Number(value) : null;
});
const tokenAttentionRuntimeIntentGate = computed(() => Boolean(tokenAttention.value?.runtime_intent_gate));
const tokenAttentionRuntimeIntentActive = computed(() => Boolean(tokenAttention.value?.runtime_intent_active));
const tokenAttentionRuntimeIntentVisible = computed(() => Boolean(tokenAttention.value?.runtime_intent_visible));
const tokenAttentionObserverRole = computed(() => String(tokenAttention.value?.observer_role || ''));
const tokenAttentionRuntimeSummary = computed(() => {
  if (!tokenAttention.value) return '';
  const parts = [];
  if (tokenAttentionObserverRole.value) {
    parts.push(`Observer: ${tokenAttentionObserverRole.value}`);
  }
  if (tokenAttentionRuntimeIntentIndex.value !== null) {
    parts.push(
      `Intent: ${formatPlayLabel(tokenAttentionRuntimeIntentIndex.value, props.gameState?.play_name_map)}`
    );
  } else {
    parts.push('Intent: null');
  }
  parts.push(`Gate: ${tokenAttentionRuntimeIntentGate.value ? 'on' : 'off'}`);
  parts.push(`Active: ${tokenAttentionRuntimeIntentActive.value ? 'yes' : 'no'}`);
  parts.push(`Visible: ${tokenAttentionRuntimeIntentVisible.value ? 'yes' : 'no'}`);
  return parts.join(' · ');
});
const attentionView = ref('avg');
const attentionHeadOptions = computed(() => {
  const count = tokenAttentionHeads.value || 0;
  return Array.from({ length: count }, (_, idx) => idx);
});
const tokenAttentionMatrix = computed(() => {
  if (attentionView.value === 'avg') {
    return tokenAttentionAvgWeights.value;
  }
  const idx = Number(attentionView.value);
  const heads = tokenAttentionHeadWeights.value;
  if (!Array.isArray(heads) || !Array.isArray(heads[idx])) {
    return tokenAttentionAvgWeights.value;
  }
  return heads[idx];
});
const tokenAttentionSubtitle = computed(() => {
  const count = tokenAttentionHeads.value;
  if (!count) return '';
  if (attentionView.value === 'avg') {
    return `Average of ${count} heads`;
  }
  const idx = Number(attentionView.value);
  if (!Number.isFinite(idx)) return `Average of ${count} heads`;
  return `Head ${idx + 1} of ${count}`;
});
const attentionRange = computed(() => {
  const weights = tokenAttentionMatrix.value;
  let min = Number.POSITIVE_INFINITY;
  let max = Number.NEGATIVE_INFINITY;
  for (const row of weights) {
    if (!Array.isArray(row)) continue;
    for (const val of row) {
      const num = Number(val);
      if (!Number.isFinite(num)) continue;
      if (num < min) min = num;
      if (num > max) max = num;
    }
  }
  if (!Number.isFinite(min) || !Number.isFinite(max)) {
    return { min: 0, max: 1 };
  }
  if (max <= min) {
    return { min, max: min + 1 };
  }
  return { min, max };
});

function downloadAttentionPng() {
  if (!tokenAttentionMatrix.value.length) {
    alert('No attention data available.');
    return;
  }
  const labels = tokenAttentionLabels.value;
  const matrix = tokenAttentionMatrix.value;
  const n = matrix.length;

  const padding = 12;
  const fontSize = 12;
  const font = `${fontSize}px "Courier New", monospace`;

  const canvas = document.createElement('canvas');
  const ctx = canvas.getContext('2d');
  if (!ctx) return;

  ctx.font = font;
  let maxLabelWidth = 0;
  labels.forEach((label) => {
    String(label).split('\n').forEach(line => {
      maxLabelWidth = Math.max(maxLabelWidth, ctx.measureText(line).width);
    });
  });
  const cellSize = Math.max(36, Math.ceil(maxLabelWidth) + 12);
  const headerSize = Math.max(cellSize + padding, Math.ceil(maxLabelWidth) + padding * 2);
  const width = headerSize + cellSize * n;
  const height = headerSize + cellSize * n;

  const scale = 2;
  canvas.width = Math.ceil(width * scale);
  canvas.height = Math.ceil(height * scale);
  ctx.scale(scale, scale);
  ctx.fillStyle = 'rgba(15, 23, 42, 0.95)';
  ctx.fillRect(0, 0, width, height);

  ctx.fillStyle = '#cbd5f5';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.font = font;
  const drawLabel = (label, x, y) => {
    const lines = String(label).split('\n');
    lines.forEach((line, index) => ctx.fillText(line, x, y + (index - (lines.length - 1) / 2) * (fontSize + 4)));
  };

  for (let c = 0; c < n; c += 1) {
    const label = labels[c] ?? `T${c}`;
    const x = headerSize + c * cellSize + cellSize / 2;
    const y = headerSize / 2;
    drawLabel(label, x, y);
  }

  for (let r = 0; r < n; r += 1) {
    const label = labels[r] ?? `T${r}`;
    const x = headerSize / 2;
    const y = headerSize + r * cellSize + cellSize / 2;
    drawLabel(label, x, y);
  }

  for (let r = 0; r < n; r += 1) {
    for (let c = 0; c < n; c += 1) {
      const val = matrix[r]?.[c];
      const color = attentionColor(val);
      const x = headerSize + c * cellSize;
      const y = headerSize + r * cellSize;
      ctx.fillStyle = `rgba(${color.r}, ${color.g}, ${color.b}, ${color.a})`;
      ctx.fillRect(x, y, cellSize, cellSize);
      ctx.strokeStyle = 'rgba(148, 163, 184, 0.35)';
      ctx.strokeRect(x, y, cellSize, cellSize);
      ctx.fillStyle = '#0b1020';
      ctx.font = `10px "Courier New", monospace`;
      ctx.fillText(formatTokenValue(val), x + cellSize / 2, y + cellSize / 2);
    }
  }

  const link = document.createElement('a');
  link.download = 'attention_map.png';
  link.href = canvas.toDataURL('image/png');
  link.click();
}

const tokenRows = computed(() => {
  if (!props.gameState) return [];
  return tokenPlayers.value.map((row, idx) => {
    const teamLabel = playerTeamName(idx) || 'Unknown';
    return {
      playerId: idx,
      teamLabel,
      features: Array.isArray(row) ? row : [],
    };
  });
});

const tokenGlobalRows = computed(() => {
  return tokenGlobals.value.map((value, idx) => ({
    label: tokenGlobalLabels.value[idx] || `global_${idx}`,
    value,
  }));
});

const allPairsDistances = computed(() => {
  const meta = obsMeta.value;
  const obs = props.gameState?.obs;
  if (!meta || !obs) return [];
  return obs.slice(meta.allPairsDistancesStart, meta.allPairsDistancesStart + meta.allPairsSize);
});

const allPairsAngles = computed(() => {
  const meta = obsMeta.value;
  const obs = props.gameState?.obs;
  if (!meta || !obs) return [];
  return obs.slice(meta.allPairsAnglesStart, meta.allPairsAnglesStart + meta.allPairsSize);
});

const teammateDistances = computed(() => {
  const meta = obsMeta.value;
  const obs = props.gameState?.obs;
  if (!meta || !obs || meta.teammateDistanceSize === 0) return [];
  return obs.slice(
    meta.teammateDistanceStart,
    meta.teammateDistanceStart + meta.teammateDistanceSize,
  );
});

const teammateAngles = computed(() => {
  const meta = obsMeta.value;
  const obs = props.gameState?.obs;
  if (!meta || !obs || meta.teammateAngleSize === 0) return [];
  return obs.slice(
    meta.teammateAngleStart,
    meta.teammateAngleStart + meta.teammateAngleSize,
  );
});

const teammateDistanceLabels = computed(() => {
  const meta = obsMeta.value;
  if (!meta || meta.teammatePairCount === 0) return [];
  const labels = [];
  const appendTeam = (teamIds) => {
    if (!teamIds || teamIds.length <= 1) return;
    for (let i = 0; i < teamIds.length - 1; i += 1) {
      const baseId = teamIds[i];
      for (let j = i + 1; j < teamIds.length; j += 1) {
        labels.push(`${observationPlayerLabel(baseId)} → ${observationPlayerLabel(teamIds[j])}`);
      }
    }
  };
  appendTeam(props.gameState.offense_ids);
  appendTeam(props.gameState.defense_ids);
  return labels;
});

const teammateAngleLabels = computed(() => {
  const meta = obsMeta.value;
  if (!meta || meta.teammateAngleSize === 0) return [];
  const labels = [];
  const appendTeam = (teamIds) => {
    if (!teamIds || teamIds.length <= 1) return;
    for (let i = 0; i < teamIds.length; i += 1) {
      const baseId = teamIds[i];
      for (let j = 0; j < teamIds.length; j += 1) {
        if (j === i) continue;
        labels.push(`${observationPlayerLabel(baseId)} → ${observationPlayerLabel(teamIds[j])}`);
      }
    }
  };
  appendTeam(props.gameState.offense_ids);
  appendTeam(props.gameState.defense_ids);
  return labels;
});

const laneSteps = computed(() => {
  const meta = obsMeta.value;
  const obs = props.gameState?.obs;
  if (!meta || !obs) return [];
  return obs.slice(meta.laneStepsStart, meta.laneStepsStart + meta.laneStepsLen);
});

const expectedPoints = computed(() => {
  const meta = obsMeta.value;
  const obs = props.gameState?.obs;
  if (!meta || !obs) return [];
  return obs.slice(
    meta.expectedPointsStart,
    meta.expectedPointsStart + meta.expectedPointsLen,
  );
});

const turnoverProbs = computed(() => {
  const meta = obsMeta.value;
  const obs = props.gameState?.obs;
  if (!meta || !obs) return [];
  return obs.slice(
    meta.turnoverStart,
    meta.turnoverStart + meta.nOffense,
  );
});

const stealRisks = computed(() => {
  const meta = obsMeta.value;
  const obs = props.gameState?.obs;
  if (!meta || !obs) return [];
  return obs.slice(
    meta.stealStart,
    meta.stealStart + meta.nOffense,
  );
});

const roleFlagObsValue = computed(() => {
  const meta = obsMeta.value;
  const obs = props.gameState?.obs;
  if (!meta || !obs) return 0;
  return Number(obs[meta.roleFlagIdx] || 0);
});

const offenseSkillDeltas = computed(() => {
  const meta = obsMeta.value;
  const obs = props.gameState?.obs;
  if (!meta || !obs || meta.offenseSkillDeltaLen === 0) return [];
  return obs.slice(
    meta.offenseSkillDeltaStart,
    meta.offenseSkillDeltaStart + meta.offenseSkillDeltaLen,
  );
});

function offenseSkillDeltaLabel(idx) {
  const skillNames = ['layup', '3pt', 'dunk'];
  const playerIdx = Math.floor(idx / 3);
  const skillIdx = idx % 3;
  return `${observationPlayerLabel(formatOffenseId(playerIdx))} ${skillNames[skillIdx] || 'skill'} delta`;
}
</script>

<template>
  <div class="player-controls-container">
    <div class="turn-controls-panel">
      <h3 class="turn-controls-title">Turn Controls</h3>
      <div class="ball-holder-row">
        <label>Ball handler</label>
        <select
          :value="ballHolderSelection ?? ''"
          @change="handleBallHolderChange($event.target.value)"
          :disabled="ballHolderUpdating || props.isEvaluating || props.isReplaying || props.isManualStepping || offenseIdsLive.length === 0"
        >
          <option v-if="offenseIdsLive.length === 0" disabled value="">No offense players</option>
          <option v-for="pid in offenseIdsLive" :key="`bh-${pid}`" :value="pid">Player {{ pid }}</option>
        </select>
        <span v-if="ballHolderUpdating" class="status-note">Updating…</span>
        <span v-if="ballHolderError" class="error-note">{{ ballHolderError }}</span>
      </div>

      <label class="self-play-template-toggle" :class="{ disabled: !hasLoadedStartTemplates }">
        <input
          v-model="randomStartTemplateForSelfPlay"
          type="checkbox"
          :disabled="!hasLoadedStartTemplates"
        />
        <span>Random start template on Self-Play</span>
        <span class="status-note">{{ startTemplatesDisabled ? 'Disabled for multi-possession' : (hasLoadedStartTemplates ? `${startTemplateOptions.length} loaded` : 'No templates loaded') }}</span>
      </label>

      <div class="player-tabs">
          <button
              v-for="playerId in controlsTabPlayerIds"
              :key="playerId"
              class="player-tab"
              :class="{ active: activePlayerId === playerId }"
              @click="$emit('update:activePlayerId', playerId)"
              :disabled="false"
          >
              Player {{ playerId }}
              <span v-if="shouldDisplaySelectedAction(playerId) && getSelectedActionDisplay(playerId)">
                ({{ getSelectedActionBadge(playerId) }})
              </span>
          </button>
      </div>

      <div class="control-pad-wrapper" v-if="activePlayerId !== null && controlsTabPlayerIds.includes(activePlayerId)">
          <HexagonControlPad
              :legal-actions="getControlPadLegalActions(activePlayerId)"
              :selected-action="shouldDisplaySelectedAction(activePlayerId) ? getEffectiveSelectedAction(activePlayerId) : ''"
              :pass-probabilities="passProbabilities"
              @action-selected="handleActionSelected"
              :action-values="actionValues && actionValues[activePlayerId] ? actionValues[activePlayerId] : null"
              :value-range="valueRange"
              :is-defense="isDefense"
              :read-only="!isActivePlayerUserControlled"
              layout-variant="court"
          />
          <div v-if="isPointerPassMode" class="pointer-pass-controls pointer-pass-wrap" :class="{ 'has-pass-selection': activeHasPassSelection }">
            <p class="pointer-pass-label">Pass Target</p>
            <p v-if="!isActivePlayerUserControlled" class="pointer-pass-note">
              Opponent actions are controlled by its policy.
            </p>
            <p v-else-if="props.gameState && !isBallHolderPlayer(activePlayerId)" class="pointer-pass-note">
              Select the ball handler to choose a teammate target.
            </p>
            <p v-else-if="!activeCanSelectPointerPass" class="pointer-pass-note">
              Passing is not legal from this state.
            </p>
            <div v-else class="pointer-pass-buttons">
              <button
                v-for="targetId in activePassTargets"
                :key="`pass-target-${activePlayerId}-${targetId}`"
                class="pointer-pass-button pointer-pass-btn"
                :class="{ selected: isPointerPassButtonSelected(targetId) }"
                :disabled="props.disabled || !isActivePlayerUserControlled"
                @click="handlePointerPassTargetSelected(targetId)"
              >
                Player {{ targetId }}
              </button>
            </div>
          </div>
          <p v-if="shouldDisplaySelectedAction(activePlayerId) && getSelectedActionDisplay(activePlayerId)">
              Selected for Player {{ activePlayerId }}: <strong>{{ getSelectedActionDisplay(activePlayerId) }}</strong>
          </p>
      </div>
    </div>
    
    <Teleport :to="resolvedTabsTeleportTarget" :disabled="!useExternalTabsTeleport">
      <div class="tabs-content-shell">
    <!-- Tab Navigation -->
    <div class="tab-navigation">
      <button
        v-for="tab in orderedDevTabs"
        :key="tab.id"
        :class="{ active: activeTab === tab.id, dragging: draggedDevTabId === tab.id }"
        draggable="true"
        @click="activeTab = tab.id"
        @dragstart="handleDevTabDragStart(tab.id, $event)"
        @dragover.prevent="handleDevTabDragOver"
        @drop="handleDevTabDrop(tab.id)"
        @dragend="handleDevTabDragEnd"
      >
        {{ tab.label }}
      </button>
    </div>

    <!-- Advisor Tab -->
    <div v-if="activeTab === 'advisor'" class="tab-content advisor-tab">
      <div class="advisor-table-wrapper">
        <table class="advisor-table">
          <thead>
            <tr>
              <th>Select</th>
              <th>Player</th>
              <th>Recommended</th>
              <th>Q</th>
              <th>Stats</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="pid in allPlayerIds" :key="pid">
              <td>
                <input type="checkbox" :value="Number(pid)" v-model="advisorSelectedPlayerIds" />
              </td>
              <td>Player {{ pid }}</td>
              <td>
                <span v-if="advisorResults?.[pid] && advisorResults[pid]?.action !== undefined">
                  {{ actionNames[advisorResults[pid].action] || 'UNKNOWN' }}
                </span>
                <span v-else>—</span>
                <div v-if="advisorPolicyTop?.[pid]?.length" class="policy-row">
                  <span v-for="item in advisorPolicyTop[pid]" :key="item.idx" class="policy-chip">
                    {{ actionNames[item.idx] || 'UNKNOWN' }} {{ (item.prob * 100).toFixed(0) }}%
                  </span>
                </div>
              </td>
              <td>
                <span v-if="advisorResults?.[pid]?.q_estimate !== null && advisorResults?.[pid]?.q_estimate !== undefined">
                  {{ Number(advisorResults[pid].q_estimate).toFixed(2) }}
                </span>
                <span v-else>—</span>
              </td>
              <td class="advisor-stat-cell">
                <span v-if="advisorResults?.[pid]?.visits">Visits: {{ advisorResults[pid].visits?.[advisorResults[pid].action] || 0 }}</span>
                <span v-if="advisorResults?.[pid]?.nodes_expanded">Nodes: {{ advisorResults[pid].nodes_expanded }}</span>
                <span v-if="advisorResults?.[pid]?.max_depth_reached">Depth: {{ advisorResults[pid].max_depth_reached }}</span>
              </td>
            </tr>
          </tbody>
        </table>
      </div>
      <div class="advisor-grid">
        <label>
          Max depth (plies)
          <input type="number" min="1" v-model.number="advisorMaxDepth" />
        </label>
        <label>
          Time budget (ms)
          <input type="number" min="10" step="10" v-model.number="advisorTimeBudget" />
        </label>
        <label>
          Exploration C
          <input type="number" step="0.1" v-model.number="advisorExplorationC" />
        </label>
        <label class="checkbox">
          <input type="checkbox" v-model="advisorUsePriors" /> Use policy priors
        </label>
        <label class="checkbox">
          <input type="checkbox" :checked="useMctsForStep" @change="toggleUseMcts($event.target.checked)" /> Use MCTS on next step
        </label>
        <div class="advisor-actions">
          <button @click="runAdvisor" :disabled="advisorLoading || !props.gameState || props.gameState.done">
            {{ advisorLoading ? 'Running...' : 'Get Advice for Selected' }}
          </button>
          <button @click="applyAdvisorAction" :disabled="!Object.keys(advisorResults || {}).length" title="Apply recommended actions to selection">
            Apply Actions
          </button>
        </div>
      </div>
      <div class="advisor-progress" v-if="advisorLoading">
        <div class="advisor-progress-bar">
          <div 
            class="advisor-progress-fill" 
            :class="{ indeterminate: advisorProgress < 1 }"
            :style="advisorProgress >= 1 ? { width: '100%' } : {}"
          ></div>
        </div>
        <span class="advisor-progress-text">Running MCTS…</span>
      </div>
      <div class="advisor-note" v-if="props.mctsResults && useMctsForStep">
        Showing MCTS results returned by the last step for selected players.
      </div>
      <div class="advisor-progress" v-if="useMctsForStep && props.mctsStepRunning">
        <div class="advisor-progress-bar">
          <div class="advisor-progress-fill indeterminate"></div>
        </div>
        <span class="advisor-progress-text">Running MCTS for turn…</span>
      </div>
      <div v-if="advisorLoading && !Object.keys(advisorResults || {}).length" class="advisor-results">Running advisor…</div>
      <div v-if="advisorError" class="advisor-error">{{ advisorError }}</div>
    </div>

    <!-- Rewards Tab -->
    <div v-if="activeTab === 'rewards'" class="tab-content">
      <div class="rewards-section">
        <h4>Reward Parameters</h4>
        <div class="parameters-grid" v-if="rewardParams">
          <div class="param-category">
            <h5>Shot Rewards</h5>
            <div class="param-item">
              <span class="param-name">Shot reward:</span>
              <span class="param-value">
                {{ rewardParams.shot_reward_description || 'Configured shot reward term. With rebounding this may be actual points or terminal-shot EP, depending on reward mode.' }}
              </span>
            </div>
            <div class="param-item">
              <span class="param-name">Turnover reward:</span>
              <span class="param-value">{{ rewardParams.turnover_reward !== undefined ? rewardParams.turnover_reward : 0 }}</span>
            </div>
          </div>
          <div class="param-category">
            <h5>Assist Shaping</h5>
            <div class="param-item"><span class="param-name">Potential assist % of shot:</span><span class="param-value">{{ (rewardParams.potential_assist_pct * 100).toFixed(1) }}%</span></div>
            <div class="param-item"><span class="param-name">Full assist bonus % of shot:</span><span class="param-value">{{ (rewardParams.full_assist_bonus_pct * 100).toFixed(1) }}%</span></div>
            <div class="param-item"><span class="param-name">Assist window (steps):</span><span class="param-value">{{ rewardParams.assist_window }}</span></div>
          </div>
          <div class="param-category">
            <h5>Other</h5>
            <div class="param-item"><span class="param-name">Pass reward:</span><span class="param-value">{{ rewardParams.pass_reward }}</span></div>
            <div class="param-item"><span class="param-name">Violation reward:</span><span class="param-value">{{ rewardParams.violation_reward }}</span></div>
          </div>
          <div class="param-category">
            <h5>Phi Shaping</h5>
            <div class="param-item"><span class="param-name">Status:</span><span class="param-value">{{ phiStatusLabel }}</span></div>
            <div class="param-item"><span class="param-name">Source:</span><span class="param-value">{{ phiSourceLabel }}</span></div>
            <template v-if="mlflowPhiParams">
              <div class="param-item"><span class="param-name">Beta (β):</span><span class="param-value">{{ mlflowPhiParams.phi_beta }}</span></div>
              <div class="param-item"><span class="param-name">Gamma (γ):</span><span class="param-value">{{ mlflowPhiParams.reward_shaping_gamma }}</span></div>
              <div class="param-item"><span class="param-name">Aggregation mode:</span><span class="param-value">{{ mlflowPhiParams.phi_aggregation_mode }}</span></div>
              <div class="param-item"><span class="param-name">Blend weight:</span><span class="param-value">{{ Number(mlflowPhiParams.phi_blend_weight || 0).toFixed(2) }}</span></div>
            </template>
          </div>
        </div>
        <div v-else class="no-rewards">No reward parameters available.</div>

        <h4>Episode Totals</h4>
        <div class="episode-totals">
          <div class="total-item">
            <span class="team-label offense">Offense:</span>
            <span class="reward-value">{{ episodeRewards.offense.toFixed(2) }}</span>
          </div>
          <div class="total-item">
            <span class="team-label defense">Defense:</span>
            <span class="reward-value">{{ episodeRewards.defense.toFixed(2) }}</span>
          </div>
        </div>

        <h4>Turn History</h4>
        <div class="reward-history">
          <div v-if="rewardHistory.length === 0" class="no-rewards">
            No rewards recorded yet.
          </div>
          <div v-else class="reward-table" :class="{ 'with-phi': phiColumnsVisible }">
            <div class="reward-header">
              <span>Turn</span>
              <span>Shot Clock</span>
              <span>Offense</span>
              <span>Off. Reason</span>
              <span>Defense</span>
              <span>Def. Reason</span>
              <span v-if="phiColumnsVisible">Φ Reward</span>
              <span v-if="phiColumnsVisible">Φ Potential</span>
            </div>
            <div 
              v-for="reward in rewardHistory" 
              :key="reward.step"
              class="reward-row"
              :class="{ 'current-reward-row': reward.shot_clock === props.currentShotClock }"
            >
              <span>{{ reward.step }}</span>
              <span class="shot-clock-cell">{{ reward.shot_clock !== undefined ? reward.shot_clock : '-' }}</span>
              <span :class="{ positive: reward.offense > 0, negative: reward.offense < 0 }">
                {{ reward.offense.toFixed(3) }}
              </span>
              <span class="reason-text">{{ reward.offense_reason }}</span>
              <span :class="{ positive: reward.defense > 0, negative: reward.defense < 0 }">
                {{ reward.defense.toFixed(3) }}
              </span>
              <span class="reason-text">{{ reward.defense_reason }}</span>
              <span
                v-if="phiColumnsVisible"
                :class="{ positive: phiRewardForRow(reward) > 0, negative: phiRewardForRow(reward) < 0 }"
              >
                {{ phiRewardForRow(reward).toFixed(3) }}
              </span>
              <span v-if="phiColumnsVisible">
                {{ (reward.mlflow_phi_potential || 0).toFixed(3) }}
              </span>
            </div>
          </div>
        </div>
      </div>
    </div>

    <!-- Stats Tab -->
    <div v-if="activeTab === 'stats'" class="tab-content">
      <div v-if="allPlayerStatsTable.length" class="per-player-stats eval-box-score">
        <h4>All-Player Box Score &amp; Skills (Eval)</h4>
        <div class="status-note">
          Box-score totals cover the full evaluation. Skills are each player's mean sampled value across {{ allPlayerStatsTable[0]?.sampledSkillCount || 0 }} episode rosters; fixed-skill evaluations therefore show the exact configured values.
        </div>
        <div class="per-player-table-scroll">
          <table class="per-player-table eval-box-score-table">
            <thead>
              <tr class="column-groups">
                <th rowspan="2">Player</th>
                <th rowspan="2">Team</th>
                <th colspan="11">Box score</th>
                <th colspan="5">Offensive skills</th>
                <th colspan="4">Defensive / shared skills</th>
              </tr>
              <tr>
                <th>PTS</th>
                <th>FG</th>
                <th>Dunk</th>
                <th>2PT</th>
                <th>3PT</th>
                <th>AST</th>
                <th title="Potential assists">Pot AST</th>
                <th>TOV</th>
                <th>STL</th>
                <th>BLK</th>
                <th>ORB</th>
                <th>DRB</th>
                <th title="Mean sampled layup make probability">Layup</th>
                <th title="Mean sampled three-point make probability">3PT</th>
                <th title="Mean sampled dunk make probability">Dunk</th>
                <th title="Mean sampled ball-handling skill; higher values resist pressure turnovers">Handle</th>
                <th title="Mean sampled passing skill; higher values resist interceptions">Pass</th>
                <th title="Mean sampled turnover-pressure skill">Pressure</th>
                <th title="Mean sampled shot-contest skill">Contest</th>
                <th title="Mean sampled steal skill">Steal</th>
                <th title="Mean sampled rebounding skill">Rebound</th>
                <th title="Mean sampled rim-protection skill">Rim</th>
                <th title="Mean sampled contested-shooting skill">Contested shooting</th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="row in allPlayerStatsTable" :key="`eval-box-${row.playerId}`">
                <td class="player-identity-cell">{{ row.playerLabel }}</td>
                <td :class="['team-cell', row.team.className]">{{ row.team.label }}</td>
                <td>{{ row.points.toFixed(0) }}</td>
                <td>{{ row.makes }}/{{ row.attempts }}</td>
                <td>{{ row.dunk.mk }}/{{ row.dunk.att }}</td>
                <td>{{ row.two.mk }}/{{ row.two.att }}</td>
                <td>{{ row.three.mk }}/{{ row.three.att }}</td>
                <td>{{ row.assists }}</td>
                <td>{{ row.potentialAssists }}</td>
                <td>{{ row.turnovers }}</td>
                <td>{{ row.steals }}</td>
                <td>{{ row.blocks }}</td>
                <td>{{ row.offensiveRebounds }}</td>
                <td>{{ row.defensiveRebounds }}</td>
                <td class="skill-cell offense-skill">{{ formatEvalProbabilitySkill(row.sampledSkills.layup) }}</td>
                <td class="skill-cell offense-skill">{{ formatEvalProbabilitySkill(row.sampledSkills.three_pt) }}</td>
                <td class="skill-cell offense-skill">{{ formatEvalProbabilitySkill(row.sampledSkills.dunk) }}</td>
                <td class="skill-cell offense-skill">{{ formatEvalLatentSkill(row.sampledSkills.ball_handling) }}</td>
                <td class="skill-cell offense-skill">{{ formatEvalLatentSkill(row.sampledSkills.passing) }}</td>
                <td class="skill-cell defense-skill">{{ formatEvalLatentSkill(row.sampledSkills.pressure) }}</td>
                <td class="skill-cell defense-skill">{{ formatEvalLatentSkill(row.sampledSkills.shot_contest) }}</td>
                <td class="skill-cell defense-skill">{{ formatEvalLatentSkill(row.sampledSkills.steal) }}</td>
                <td class="skill-cell shared-skill">{{ formatEvalLatentSkill(row.sampledSkills.rebound) }}</td>
                <td class="skill-cell defense-skill">{{ formatEvalLatentSkill(row.sampledSkills.rim_protection) }}</td>
                <td class="skill-cell offense-skill">{{ formatEvalLatentSkill(row.sampledSkills.contested_shooting) }}</td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>
      <div v-if="perIntentEvalStatsTable.length" class="per-player-stats">
        <h4>Per-Intent Offense Stats (Eval)</h4>
        <div class="status-note">
          The board shot-chart dropdown above the court now includes these intent labels.
        </div>
        <table class="per-player-table">
          <thead>
            <tr>
              <th>Play</th>
              <th>Episodes</th>
              <th>FG</th>
              <th>Dunk</th>
              <th>2PT</th>
              <th>3PT</th>
              <th>Assists</th>
              <th>Pot. Ast</th>
              <th>TOV</th>
              <th>Points</th>
              <th>Pts/Ep</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="row in perIntentEvalStatsTable" :key="`intent-stat-${row.intentKey}`">
              <td>{{ row.label }}</td>
              <td>{{ row.episodes }}</td>
              <td>{{ row.makes }}/{{ row.attempts }} ({{ row.fg.toFixed(1) }}%)</td>
              <td>{{ row.dunk.mk }}/{{ row.dunk.att }} ({{ row.unassisted.dunk }})</td>
              <td>{{ row.two.mk }}/{{ row.two.att }} ({{ row.unassisted.two }})</td>
              <td>{{ row.three.mk }}/{{ row.three.att }} ({{ row.unassisted.three }})</td>
              <td>{{ row.assists }}</td>
              <td>{{ row.potentialAssists }}</td>
              <td>{{ row.turnovers }}</td>
              <td>{{ row.points.toFixed(1) }}</td>
              <td>{{ row.pointsPerEpisode.toFixed(2) }}</td>
            </tr>
          </tbody>
        </table>
      </div>
      <div class="rewards-section">
        <h4>Episode Stats</h4>
        <div class="parameters-grid">
          <div class="param-category">
            <h5>
              Totals
              <span
                class="category-help"
                title="Aggregate metrics across all evaluated episodes for the user-controlled team."
                aria-label="Totals help"
                tabindex="0"
              >?</span>
            </h5>
            <div class="param-item" data-tooltip="Number of evaluated episodes included in these stats."><span class="param-name">Episodes played:</span><span class="param-value">{{ statsState.episodes }}</span></div>
            <div class="param-item" data-tooltip="Completed possessions by both teams across the evaluated games. Incomplete final possessions are excluded."><span class="param-name">Completed possessions:</span><span class="param-value">{{ totalCompletedPossessions }}</span></div>
            <div class="param-item" :data-tooltip="`Completed possessions in which the ${teamNames.player} team was on offense. PPP uses this denominator.`"><span class="param-name">{{ teamNames.player }} offensive possessions:</span><span class="param-value">{{ offensivePossessions }}</span></div>
            <div class="param-item" :data-tooltip="`Completed possessions in which the ${teamNames.ai} team was on offense. The ${teamNames.player} and ${teamNames.ai} offensive-possession counts add up to completed possessions.`"><span class="param-name">{{ teamNames.ai }} offensive possessions:</span><span class="param-value">{{ opponentOffensivePossessions }}</span></div>
            <div class="param-item" :data-tooltip="`Points scored by the fixed blue ${teamNames.player} team. In multi-possession evaluation, this comes from the stable team-A scoreboard rather than the changing offensive role.`"><span class="param-name">{{ teamNames.player }} points:</span><span class="param-value">{{ statsState.points }}</span></div>
            <div class="param-item" :data-tooltip="`Points scored by the fixed red ${teamNames.ai} team. In multi-possession evaluation, this comes from the stable team-B scoreboard rather than the changing defensive role.`"><span class="param-name">{{ teamNames.ai }} points:</span><span class="param-value">{{ statsState.opponentPoints }}</span></div>
            <div class="param-item" :data-tooltip="`Completed ${teamNames.player}-team pickups divided by every check opportunity for the ${teamNames.player} team. An opportunity begins when that team enters a check phase, whether it later picks up or violates.`"><span class="param-name">{{ teamNames.player }} check pickups:</span><span class="param-value">{{ playerCheckPickups.pickups }} / {{ playerCheckPickups.opportunities }} ({{ playerCheckPickupRate.toFixed(1) }}%)</span></div>
            <div class="param-item" :data-tooltip="`Completed ${teamNames.ai}-team pickups divided by every check opportunity for the ${teamNames.ai} team. An opportunity begins when that team enters a check phase, whether it later picks up or violates.`"><span class="param-name">{{ teamNames.ai }} check pickups:</span><span class="param-value">{{ aiCheckPickups.pickups }} / {{ aiCheckPickups.opportunities }} ({{ aiCheckPickupRate.toFixed(1) }}%)</span></div>
            <div class="param-item" data-tooltip="Total credited assists on made shots by the user team."><span class="param-name">Total assists:</span><span class="param-value">{{ totalAssists }}</span></div>
            <div class="param-item" data-tooltip="Missed shots that still qualified as potential assists."><span class="param-name">Total potential assists (missed):</span><span class="param-value">{{ totalPotentialAssists }}</span></div>
            <div class="param-item" data-tooltip="Total turnovers committed by the user team."><span class="param-name">Total turnovers:</span><span class="param-value">{{ statsState.turnovers }}</span></div>
            <div class="param-item" data-tooltip="Missed shots recovered by the offense, extending the possession."><span class="param-name">Offensive rebounds:</span><span class="param-value">{{ statsState.rebounds?.offensive || 0 }}</span></div>
            <div class="param-item" data-tooltip="Missed shots recovered by the defense, ending the possession."><span class="param-name">Defensive rebounds:</span><span class="param-value">{{ statsState.rebounds?.defensive || 0 }}</span></div>
            <div class="param-item" data-tooltip="Offensive rebound percentage: offensive rebounds divided by all resolved rebound chances."><span class="param-name">ORB%:</span><span class="param-value">{{ overallOrbPct.toFixed(1) }}%</span></div>
            <div class="param-item" data-tooltip="Defensive rebound percentage: defensive rebounds divided by all resolved rebound chances."><span class="param-name">DRB%:</span><span class="param-value">{{ overallDrbPct.toFixed(1) }}%</span></div>
            <div class="param-item" data-tooltip="Empirical continuation value after offensive rebounds: future points scored later in the same possession, averaged across offensive rebound continuation states. Multiple offensive rebounds in one possession each count as a separate continuation sample."><span class="param-name">Post-ORB points/sample:</span><span class="param-value">{{ postOrbSampleCount > 0 ? `${avgPostOrbPoints.toFixed(2)} (${postOrbPoints.toFixed(0)}/${postOrbSampleCount})` : 'N/A' }}</span></div>
            <div class="param-item" data-tooltip="Realized discounted continuation return from the first decision state after an offensive rebound. It uses the shaped environment reward stream and current task-reward scale, including rebound settlement and phi shaping; training-only intent bonuses are excluded."><span class="param-name">Post-ORB shaped return/sample:</span><span class="param-value">{{ postOrbShapedReturnSampleCount > 0 ? `${avgPostOrbConsensusShapedReturn.toFixed(2)} (${postOrbConsensusShapedReturn.toFixed(1)}/${postOrbShapedReturnSampleCount})` : 'N/A' }}</span></div>
            <div class="param-item" data-tooltip="Critic-implied shaped continuation value at the first decision state after offensive rebounds, averaged as 0.5 * (Vo - Vd). Compare this with post-ORB shaped return, not raw points."><span class="param-name">Post-ORB critic value/sample:</span><span class="param-value">{{ postOrbValueSampleCount > 0 ? `${avgPostOrbConsensusValue.toFixed(2)} (${postOrbConsensusValue.toFixed(1)}/${postOrbValueSampleCount})` : 'N/A' }}</span></div>
            <div class="param-item" data-tooltip="Critic consensus value minus realized shaped environment return. Values near zero indicate calibration to the environment reward stream; training-only intent bonuses can create a residual."><span class="param-name">Post-ORB critic-return gap:</span><span class="param-value">{{ postOrbValueSampleCount > 0 && postOrbShapedReturnSampleCount > 0 ? postOrbCriticReturnGap.toFixed(2) : 'N/A' }}</span></div>
            <div class="param-item" data-tooltip="Resolved rebound attempts with valid target-cell distance diagnostics."><span class="param-name">Rebound target dist samples:</span><span class="param-value">{{ reboundTargetDistanceCount }}</span></div>
            <div class="param-item" data-tooltip="Average hex distance from offensive players to the sampled rebound target cell, averaged over rebound attempts. This uses the target cell, not the winning rebounder's cell."><span class="param-name">Avg OFF dist to rebound target:</span><span class="param-value">{{ reboundTargetDistanceCount > 0 ? avgOffenseReboundTargetDistance.toFixed(2) : 'N/A' }}</span></div>
            <div class="param-item" data-tooltip="Average hex distance from defensive players to the sampled rebound target cell, averaged over rebound attempts. This uses the target cell, not the winning rebounder's cell."><span class="param-name">Avg DEF dist to rebound target:</span><span class="param-value">{{ reboundTargetDistanceCount > 0 ? avgDefenseReboundTargetDistance.toFixed(2) : 'N/A' }}</span></div>
            <div class="param-item" data-tooltip="Shot clock expirations. These count as team turnovers but are not assigned to an individual offensive player."><span class="param-name">Shot clock violations:</span><span class="param-value">{{ shotClockViolationCount }}</span></div>
            <div class="param-item" data-tooltip="Total lane-rule violations (illegal defense + offensive 3-second)."><span class="param-name">Total violations:</span><span class="param-value">{{ totalViolations }}</span></div>
            <div class="param-item" data-tooltip="Defenders stayed in the lane too long without guarding; counts technical-style lane violations."><span class="param-name">Illegal defense violations:</span><span class="param-value">{{ statsState.violations?.defensiveLane || 0 }}</span></div>
            <div class="param-item" data-tooltip="Offense kept a player in the lane beyond the 3-second limit, causing turnovers."><span class="param-name">Offensive 3-second violations:</span><span class="param-value">{{ statsState.violations?.offensiveThreeSeconds || 0 }}</span></div>
            <div class="param-item" :data-tooltip="`${teamNames.player}-team points divided only by the ${teamNames.player} team's completed offensive possessions. This remains valid when a game contains many alternating possessions.`"><span class="param-name">{{ teamNames.player }} PPP:</span><span class="param-value">{{ ppp.toFixed(2) }}</span></div>
            <div class="param-item" :data-tooltip="`${teamNames.ai}-team points divided only by the ${teamNames.ai} team's completed offensive possessions.`"><span class="param-name">{{ teamNames.ai }} PPP:</span><span class="param-value">{{ opponentPpp.toFixed(2) }}</span></div>
            <div class="param-item" data-tooltip="Average total environment reward for the user team, including scoring reward plus any assist, violation, phi-shaping, or other configured reward terms. This is only expected to match PPP when those auxiliary terms are disabled and the terminal reward mode is PPP-compatible."><span class="param-name">Avg total reward/ep:</span><span class="param-value">{{ avgRewardPerEp.toFixed(2) }}</span></div>
            <div class="param-item" data-tooltip="Average number of steps per episode."><span class="param-name">Avg ep length (steps):</span><span class="param-value">{{ avgEpisodeLen.toFixed(1) }}</span></div>
          </div>
          <div class="param-category">
            <h5>
              Value Diagnostics
              <span
                class="category-help"
                title="Native JAX eval critic calibration. Returns are discounted with checkpoint gamma and computed only for episodes completed within the eval horizon. Bias is predicted value minus realized discounted return."
                aria-label="Value diagnostics help"
                tabindex="0"
              >?</span>
            </h5>
            <div
              v-for="row in valueDiagRows"
              :key="`value-diagnostic-${row.key}`"
              class="param-item"
              data-tooltip="Critic value diagnostic from native JAX eval. OFF/DEF return are realized discounted returns; value bias is prediction minus return."
            >
              <span class="param-name">{{ row.label }}:</span>
              <span class="param-value">{{ row.value }}</span>
            </div>
          </div>
          <div class="param-category">
            <h5>
              Spatial Diagnostics
              <span
                class="category-help"
                title="Live-play geometry from native JAX evaluation. Distances are hex steps and exclude inbound ticks. Boundary and corner-zone occupancy are the fraction of all players on those cells."
                aria-label="Spatial diagnostics help"
                tabindex="0"
              >?</span>
            </h5>
            <div
              v-if="spatialLiveStepCount === 0"
              class="param-item"
              data-tooltip="The latest evaluation did not return any live-play spatial samples. Native JAX evaluation is required; inbound ticks are intentionally excluded."
            >
              <span class="param-name">Status:</span>
              <span class="param-value">No live-play samples returned</span>
            </div>
            <template v-else>
              <div
                v-for="row in spatialDiagRows"
                :key="`spatial-diagnostic-${row.key}`"
                class="param-item"
                :data-tooltip="spatialDiagTooltip(row.key)"
              >
                <span class="param-name">{{ row.label }}:</span>
                <span class="param-value">{{ row.value }}</span>
              </div>
            </template>
          </div>
          <div v-if="actionModeMatrixRows.length" class="param-category">
            <h5>
              Action-Mode Matrix
              <span
                class="category-help"
                :title="`Same policies, paired starts, environment configuration, and evaluation seed; only ${teamNames.player}/${teamNames.ai} argmax versus sampled action selection changes. Record is ${teamNames.player} wins-ties-losses.`"
                aria-label="Action-mode matrix help"
                tabindex="0"
              >?</span>
            </h5>
            <div
              v-for="row in actionModeMatrixRows"
              :key="`action-mode-${row.key}`"
              class="param-item"
              :data-tooltip="`Record ${row.record}; mean ${teamNames.player} margin ${row.margin}; PPP ${teamNames.player} ${row.playerPpp}, ${teamNames.ai} ${row.aiPpp}; ball-handler pressure ${row.pressure}; centroid distance ${row.centroid} hex.`"
            >
              <span class="param-name">{{ row.label }}:</span>
              <span class="param-value">{{ row.record }} · Δ {{ row.margin }}</span>
            </div>
          </div>
          <div class="param-category">
            <h5>
              Rebound Eval Diagnostics
              <span
                class="category-help"
                title="Native JAX eval diagnostics for rebound winner sampling. These values verify whether runtime UI rebound overrides reached compiled eval."
                aria-label="Rebound eval diagnostics help"
                tabindex="0"
              >?</span>
            </h5>
            <div class="param-item" data-tooltip="Percentage of rebound attempts that used global contest winner sampling."><span class="param-name">Global contest rate:</span><span class="param-value">{{ reboundGlobalContestRate.toFixed(1) }}%</span></div>
            <div class="param-item" data-tooltip="Contest mode resolved by the compiled JAX static config."><span class="param-name">Contest mode:</span><span class="param-value">{{ reboundResolvedParams.rebound_contest_mode || 'N/A' }}</span></div>
            <div class="param-item" data-tooltip="Rebound winner softmax temperature resolved by the compiled JAX static config."><span class="param-name">Winner temp:</span><span class="param-value">{{ Number(reboundResolvedParams.rebound_winner_temperature ?? 0).toFixed(3) }}</span></div>
            <div class="param-item" data-tooltip="Basket-position penalty weight resolved by the compiled JAX static config."><span class="param-name">Basket pos weight:</span><span class="param-value">{{ Number(reboundResolvedParams.rebound_basket_position_weight ?? 0).toFixed(3) }}</span></div>
            <div class="param-item" data-tooltip="Rebound skill weight resolved by the compiled JAX static config."><span class="param-name">Skill weight:</span><span class="param-value">{{ Number(reboundResolvedParams.rebound_skill_weight ?? 0).toFixed(3) }}</span></div>
            <div class="param-item" data-tooltip="Whether native eval received explicit custom rebound_skills. If this is No, eval is using reset-time sampled skills."><span class="param-name">Custom skills applied:</span><span class="param-value">{{ reboundResolvedParams.custom_rebound_skills_applied ? 'Yes' : 'No' }}</span></div>
            <div class="param-item" data-tooltip="Positive custom rebound skills received by native eval, plus total custom skill sum."><span class="param-name">Custom skill +count/sum:</span><span class="param-value">{{ reboundResolvedParams.custom_rebound_skill_positive_count ?? 0 }}/{{ Number(reboundResolvedParams.custom_rebound_skill_sum ?? 0).toFixed(2) }}</span></div>
            <div class="param-item" data-tooltip="Offense/defense player counts in the compiled JAX static config."><span class="param-name">Role counts:</span><span class="param-value">{{ reboundResolvedParams.offense_player_count ?? 'N/A' }}/{{ reboundResolvedParams.defense_player_count ?? 'N/A' }}</span></div>
            <div class="param-item" data-tooltip="Average number of players eligible for the rebound winner softmax. In global contest this should match total players; in local contest it should be smaller unless falling back."><span class="param-name">Avg eligible players:</span><span class="param-value">{{ reboundAvgEligiblePlayers.toFixed(2) }} (O {{ reboundAvgEligibleOffense.toFixed(2) }} / D {{ reboundAvgEligibleDefense.toFixed(2) }})</span></div>
            <div class="param-item" data-tooltip="Average rebound skill among players eligible for the rebound winner softmax, split by team. This indicates whether better rebounders are being positioned near sampled target cells."><span class="param-name">Avg eligible skill:</span><span class="param-value">{{ reboundAvgEligibleSkill.toFixed(2) }} (O {{ reboundAvgEligibleOffenseSkill.toFixed(2) }} / D {{ reboundAvgEligibleDefenseSkill.toFixed(2) }})</span></div>
            <div
              v-for="row in reboundEligibleLogitRows"
              :key="`rebound-logit-${row.key}`"
              class="param-item"
              data-tooltip="Average eligible-player contribution to rebound winner logits. More positive is better for winning the softmax; target and basket terms are usually negative while skill is positive or negative depending on sampled skill."
            >
              <span class="param-name">{{ row.label }}:</span>
              <span class="param-value">O {{ row.offense.toFixed(3) }} / D {{ row.defense.toFixed(3) }}</span>
            </div>
            <div class="param-item" data-tooltip="Average team-level softmax mass over rebound attempts. This is the model-implied expected ORB/DRB split before sampling."><span class="param-name">Softmax win mass:</span><span class="param-value">O {{ reboundAvgOffenseWinnerProb.toFixed(1) }}% / D {{ reboundAvgDefenseWinnerProb.toFixed(1) }}%</span></div>
            <div class="param-item" data-tooltip="Empirical continuation value after offensive rebounds: future points scored later in the same possession, averaged across offensive rebound continuation states. Multiple offensive rebounds in one possession each count as a separate continuation sample."><span class="param-name">Post-ORB points/sample:</span><span class="param-value">{{ postOrbSampleCount > 0 ? `${avgPostOrbPoints.toFixed(2)} (${postOrbPoints.toFixed(0)}/${postOrbSampleCount})` : 'N/A' }}</span></div>
            <div class="param-item" data-tooltip="Realized discounted continuation return from the first decision state after an offensive rebound. It uses the shaped environment reward stream and current task-reward scale, including rebound settlement and phi shaping; training-only intent bonuses are excluded."><span class="param-name">Post-ORB shaped return/sample:</span><span class="param-value">{{ postOrbShapedReturnSampleCount > 0 ? `${avgPostOrbConsensusShapedReturn.toFixed(2)} (${postOrbConsensusShapedReturn.toFixed(1)}/${postOrbShapedReturnSampleCount})` : 'N/A' }}</span></div>
            <div class="param-item" data-tooltip="Critic-implied shaped continuation value at the first decision state after offensive rebounds, averaged as 0.5 * (Vo - Vd). Compare this with post-ORB shaped return, not raw points."><span class="param-name">Post-ORB critic value/sample:</span><span class="param-value">{{ postOrbValueSampleCount > 0 ? `${avgPostOrbConsensusValue.toFixed(2)} (${postOrbConsensusValue.toFixed(1)}/${postOrbValueSampleCount})` : 'N/A' }}</span></div>
            <div class="param-item" data-tooltip="Critic consensus value minus realized shaped environment return. Values near zero indicate calibration to the environment reward stream; training-only intent bonuses can create a residual."><span class="param-name">Post-ORB critic-return gap:</span><span class="param-value">{{ postOrbValueSampleCount > 0 && postOrbShapedReturnSampleCount > 0 ? postOrbCriticReturnGap.toFixed(2) : 'N/A' }}</span></div>
            <div class="param-item" data-tooltip="Post-ORB realized offense and defense shaped environment returns from the same continuation states. These should be approximately zero-sum."><span class="param-name">Post-ORB Ro/Rd:</span><span class="param-value">{{ postOrbShapedReturnSampleCount > 0 ? `${avgPostOrbOffenseShapedReturn.toFixed(2)} / ${avgPostOrbDefenseShapedReturn.toFixed(2)}` : 'N/A' }}</span></div>
            <div class="param-item" data-tooltip="Post-ORB raw critic values at the first decision state after offensive rebounds. Compare Vo with Ro and Vd with Rd; the offense critic may additionally reflect its training-only intent bonus."><span class="param-name">Post-ORB Vo/Vd:</span><span class="param-value">{{ postOrbValueSampleCount > 0 ? `${avgPostOrbOffenseValue.toFixed(2)} / ${avgPostOrbDefenseValue.toFixed(2)}` : 'N/A' }}</span></div>
            <div class="param-item" data-tooltip="Local-contest rebound attempts where both teams had at least one eligible player, divided by rebound attempts."><span class="param-name">Local mixed rate:</span><span class="param-value">{{ reboundLocalMixedRate.toFixed(1) }}%</span></div>
            <div class="param-item" data-tooltip="Local-contest rebound attempts where only offensive players were eligible, divided by rebound attempts."><span class="param-name">Local offense-only:</span><span class="param-value">{{ reboundLocalOffenseOnlyRate.toFixed(1) }}%</span></div>
            <div class="param-item" data-tooltip="Local-contest rebound attempts where only defensive players were eligible, divided by rebound attempts."><span class="param-name">Local defense-only:</span><span class="param-value">{{ reboundLocalDefenseOnlyRate.toFixed(1) }}%</span></div>
          </div>
          <div class="param-category">
            <h5>
              Turnovers by Reason
              <span
                class="category-help"
                title="Counts user-team turnovers grouped by turnover reason from action resolution."
                aria-label="Turnovers by reason help"
                tabindex="0"
              >?</span>
            </h5>
            <div
              v-for="row in turnoverReasonRows"
              :key="`turnover-reason-${row.reason}`"
              class="param-item"
              :data-tooltip="getTurnoverReasonTooltip(row.reason)"
            >
              <span class="param-name">{{ row.label }}:</span>
              <span class="param-value">{{ row.count }}</span>
            </div>
            <div v-if="turnoverReasonRows.length === 0" class="param-item" data-tooltip="No turnovers recorded for the user team in this evaluation window.">
              <span class="param-name">(none)</span>
              <span class="param-value">0</span>
            </div>
          </div>
          <div class="param-category">
            <h5>
              Action Mix
              <span
                class="category-help"
                title="Distribution of selected actions for the user team across all evaluated timesteps."
                aria-label="Action mix help"
                tabindex="0"
              >?</span>
            </h5>
            <div class="param-item" data-tooltip="Total number of user-team action selections counted in this evaluation."><span class="param-name">Total decisions:</span><span class="param-value">{{ actionMixRows.total }}</span></div>
            <div
              v-for="row in actionMixRows.rows"
              :key="`action-mix-${row.key}`"
              class="param-item"
              :data-tooltip="getActionMixTooltip(row.key)"
            >
              <span class="param-name">{{ row.label }}:</span>
              <span class="param-value">{{ row.count }} ({{ row.rate.toFixed(1) }}%)</span>
            </div>
          </div>
          <div class="param-category">
            <h5>
              Offense Intent Starts
              <span
                class="category-help"
                title="Count of offense intent index at episode start during evaluation. This reflects the active offense intent sampled/applied when each eval episode began."
                aria-label="Offense intent starts help"
                tabindex="0"
              >?</span>
            </h5>
            <div class="param-item" data-tooltip="Total number of evaluated episode starts counted for offense intent.">
              <span class="param-name">Total starts:</span>
              <span class="param-value">{{ intentSelectionRows.total }}</span>
            </div>
            <div
              v-for="row in intentSelectionRows.rows"
              :key="`intent-start-${row.intent}`"
              class="param-item"
              data-tooltip="Number of evaluation episodes that started with this offense intent index active."
            >
              <span class="param-name">{{ row.label }}:</span>
              <span class="param-value">{{ row.count }}</span>
            </div>
            <div
              v-if="intentSelectionRows.inactiveCount > 0"
              class="param-item"
              data-tooltip="Episodes where offense intent learning was enabled but no active intent was present at episode start."
            >
              <span class="param-name">No intent:</span>
              <span class="param-value">{{ intentSelectionRows.inactiveCount }}</span>
            </div>
            <div v-if="intentSelectionRows.total === 0" class="param-item" data-tooltip="No offense intent start counts were recorded in this evaluation window.">
              <span class="param-name">(none)</span>
              <span class="param-value">0</span>
            </div>
          </div>
          <div class="param-category">
            <h5>
              Selector Diagnostics
              <span
                class="category-help"
                title="Diagnostics for JAX learned selector sampling at eval episode starts. If source is intent_fallback, the table above is not using selector-applied starts."
                aria-label="Selector diagnostics help"
                tabindex="0"
              >?</span>
            </h5>
            <div class="param-item" data-tooltip="Whether native JAX eval considered the learned selector enabled for this run.">
              <span class="param-name">Selector enabled:</span>
              <span class="param-value">{{ selectorEvalDiagnostics.enabled ? "Yes" : "No" }}</span>
            </div>
            <div class="param-item" data-tooltip="Which source populated Offense Intent Starts: selector episode-start applications, or fallback reset intent counts.">
              <span class="param-name">Start count source:</span>
              <span class="param-value">{{ selectorEvalDiagnostics.source }}</span>
            </div>
            <div class="param-item" data-tooltip="Whether the loaded JAX checkpoint policy_spec contains a selector head.">
              <span class="param-name">Spec selector:</span>
              <span class="param-value">{{ selectorEvalDiagnostics.specEnabled ? "Yes" : "No" }}</span>
            </div>
            <div class="param-item" data-tooltip="Whether checkpoint/session config enables the selector after metadata resolution.">
              <span class="param-name">Config selector:</span>
              <span class="param-value">{{ selectorEvalDiagnostics.configEnabled ? "Yes" : "No" }}</span>
            </div>
            <div v-if="selectorEvalDiagnostics.disabledReason" class="param-item" data-tooltip="Why native JAX eval disabled selector application.">
              <span class="param-name">Disabled reason:</span>
              <span class="param-value">{{ selectorEvalDiagnostics.disabledReason }}</span>
            </div>
            <div class="param-item" data-tooltip="Requested eval intent selection mode. learned_sample should use raw learned selector probabilities.">
              <span class="param-name">Mode:</span>
              <span class="param-value">{{ selectorEvalDiagnostics.mode || "N/A" }}</span>
            </div>
            <div class="param-item" data-tooltip="Number of episode starts where the selector actually applied a play.">
              <span class="param-name">Applied starts:</span>
              <span class="param-value">{{ selectorEvalDiagnostics.appliedEpisodeStarts }}</span>
            </div>
            <div class="param-item" data-tooltip="How many episode-start raw probability vectors were averaged below.">
              <span class="param-name">Raw prob samples:</span>
              <span class="param-value">{{ selectorEvalDiagnostics.rawProbCount }}</span>
            </div>
            <div class="param-item" data-tooltip="Mean max raw selector probability at episode starts. About 12.5% for 8 intents means near-uniform.">
              <span class="param-name">Mean raw max prob:</span>
              <span class="param-value">{{ percentFromProb(selectorEvalDiagnostics.meanRawMaxProb).toFixed(1) }}%</span>
            </div>
            <div
              v-for="row in selectorEvalDiagnostics.rawRows"
              :key="`selector-raw-prob-${row.intent}`"
              class="param-item"
              data-tooltip="Mean raw selector probability at eval episode starts. Argmax/sample counts help distinguish a uniform model from a sampling/display issue."
            >
              <span class="param-name">{{ row.label }}:</span>
              <span class="param-value">{{ percentFromProb(row.prob).toFixed(1) }}% | argmax {{ row.argmaxCount }} | sampled {{ row.sampleCount }}</span>
            </div>
            <div v-if="selectorEvalDiagnostics.rawRows.length === 0" class="param-item" data-tooltip="No native selector probability diagnostics were returned. This usually means eval did not use the native JAX selector path.">
              <span class="param-name">Raw probs:</span>
              <span class="param-value">N/A</span>
            </div>
          </div>
          <div class="param-category">
            <h5>
              Reward Decomposition
              <span
                class="category-help"
                title="Breakdown of total user-team reward into environment reward components (expected points, pass, assist, violations, phi shaping)."
                aria-label="Reward decomposition help"
                tabindex="0"
              >?</span>
            </h5>
            <div
              v-for="row in rewardBreakdownRows"
              :key="`reward-breakdown-${row.key}`"
              class="param-item"
              :data-tooltip="getRewardBreakdownTooltip(row.key)"
            >
              <span class="param-name">{{ row.label }}:</span>
              <span class="param-value">{{ row.value.toFixed(2) }}</span>
            </div>
          </div>
          <div class="param-category">
            <h5>
              Dunks
              <span
                class="category-help"
                title="Dunk-only shot statistics for the user team."
                aria-label="Dunks help"
                tabindex="0"
              >?</span>
            </h5>
            <div class="param-item" data-tooltip="Total dunk attempts by the user team."><span class="param-name">Attempts:</span><span class="param-value">{{ statsState.dunk.attempts }}</span></div>
            <div class="param-item" data-tooltip="Made dunks by the user team."><span class="param-name">Made:</span><span class="param-value">{{ statsState.dunk.made }}</span></div>
            <div class="param-item" data-tooltip="Dunk field-goal percentage: made / attempts."><span class="param-name">FG%:</span><span class="param-value">{{ (safeDiv(statsState.dunk.made, Math.max(1, statsState.dunk.attempts)) * 100).toFixed(1) }}%</span></div>
            <div class="param-item" data-tooltip="Made dunks that were credited with a full assist."><span class="param-name">Assists:</span><span class="param-value">{{ statsState.dunk.assists }}</span></div>
            <div class="param-item" data-tooltip="Missed dunks that still qualified as potential assists."><span class="param-name">Potential assists (missed):</span><span class="param-value">{{ statsState.dunk.potentialAssists }}</span></div>
          </div>
          <div class="param-category">
            <h5>
              2PT
              <span
                class="category-help"
                title="Two-point, non-dunk shot statistics for the user team."
                aria-label="2PT help"
                tabindex="0"
              >?</span>
            </h5>
            <div class="param-item" data-tooltip="Total two-point (non-dunk) attempts by the user team."><span class="param-name">Attempts:</span><span class="param-value">{{ statsState.twoPt.attempts }}</span></div>
            <div class="param-item" data-tooltip="Made two-point (non-dunk) shots by the user team."><span class="param-name">Made:</span><span class="param-value">{{ statsState.twoPt.made }}</span></div>
            <div class="param-item" data-tooltip="2PT field-goal percentage: made / attempts."><span class="param-name">FG%:</span><span class="param-value">{{ (safeDiv(statsState.twoPt.made, Math.max(1, statsState.twoPt.attempts)) * 100).toFixed(1) }}%</span></div>
            <div class="param-item" data-tooltip="Made 2PT shots that were credited with a full assist."><span class="param-name">Assists:</span><span class="param-value">{{ statsState.twoPt.assists }}</span></div>
            <div class="param-item" data-tooltip="Missed 2PT shots that still qualified as potential assists."><span class="param-name">Potential assists (missed):</span><span class="param-value">{{ statsState.twoPt.potentialAssists }}</span></div>
          </div>
          <div class="param-category">
            <h5>
              3PT
              <span
                class="category-help"
                title="Three-point shot statistics for the user team."
                aria-label="3PT help"
                tabindex="0"
              >?</span>
            </h5>
            <div class="param-item" data-tooltip="Total three-point attempts by the user team."><span class="param-name">Attempts:</span><span class="param-value">{{ statsState.threePt.attempts }}</span></div>
            <div class="param-item" data-tooltip="Made three-point shots by the user team."><span class="param-name">Made:</span><span class="param-value">{{ statsState.threePt.made }}</span></div>
            <div class="param-item" data-tooltip="3PT field-goal percentage: made / attempts."><span class="param-name">FG%:</span><span class="param-value">{{ (safeDiv(statsState.threePt.made, Math.max(1, statsState.threePt.attempts)) * 100).toFixed(1) }}%</span></div>
            <div class="param-item" data-tooltip="Made 3PT shots that were credited with a full assist."><span class="param-name">Assists:</span><span class="param-value">{{ statsState.threePt.assists }}</span></div>
            <div class="param-item" data-tooltip="Missed 3PT shots that still qualified as potential assists."><span class="param-name">Potential assists (missed):</span><span class="param-value">{{ statsState.threePt.potentialAssists }}</span></div>
          </div>
        </div>
        <div style="display:flex; gap: 0.5rem;">
          <button type="button" class="new-game-button" @click="resetStats">Reset Stats</button>
          <button type="button" class="submit-button" @click="copyStatsMarkdown">Copy</button>
        </div>
      </div>
    </div>

    <!-- Entropy Tab -->
    <div v-if="activeTab === 'entropy'" class="tab-content">
      <div class="entropy-section">
        <h4>Action Entropy</h4>
        <p class="entropy-note">Computed as -∑ p ln p from current policy probabilities.</p>

        <div v-if="!policyProbabilities || !hasEntropyData" class="no-data">
          No policy probabilities available yet.
        </div>
        <div v-else>
          <div class="episode-totals">
            <div class="total-item">
              <span class="team-label offense">{{ teamNames.player }} policy</span>
              <span class="reward-value">
                {{ entropyTotals.playerPolicy !== null ? entropyTotals.playerPolicy.toFixed(3) : '—' }}
              </span>
            </div>
            <div class="total-item">
              <span class="team-label defense">{{ teamNames.opponent }} policy</span>
              <span class="reward-value">
                {{ entropyTotals.opponentPolicy !== null ? entropyTotals.opponentPolicy.toFixed(3) : '—' }}
              </span>
            </div>
          </div>

          <div class="entropy-table-wrapper">
            <table class="entropy-table">
              <thead>
                <tr>
                  <th>Player</th>
                  <th>Team</th>
                  <th>Policy Owner</th>
                  <th>Entropy</th>
                </tr>
              </thead>
              <tbody>
                <tr v-for="row in entropyRows" :key="row.playerId">
                  <td>Player {{ row.playerId }}</td>
                  <td>{{ row.teamLabel }}</td>
                  <td>{{ row.policyOwner }}</td>
                  <td>{{ row.entropy !== null && row.entropy !== undefined ? row.entropy.toFixed(3) : '—' }}</td>
                </tr>
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </div>

    <!-- Policy Tab -->
    <div v-if="activeTab === 'policy'" class="tab-content">
      <div class="entropy-section">
        <h4>Policy Probabilities ({{ policyTeamLabel }})</h4>
        <p class="entropy-note">Legal-action probabilities for the current state, filtered to the selected team.</p>

        <div v-if="isJaxModel" class="param-category selector-intent-card">
          <h5>JAX Checkpoint</h5>
          <p class="entropy-note">
            Load a different checkpoint artifact from the current MLflow run without resetting the board. Opponent can mirror the player checkpoint or use its own selected checkpoint.
          </p>
          <div class="eval-row">
            <label>Player</label>
            <select
              :value="userPolicySelection || ''"
              :disabled="policiesLoading || props.isPolicySwapping || props.isEvaluating || props.isReplaying"
              @change="handlePolicySelection('user', $event)"
            >
              <option v-if="availablePolicies.length === 0 && !userPolicySelection" disabled value="">
                No checkpoints available
              </option>
              <option
                v-for="policy in availablePolicies"
                :key="`jax-player-checkpoint-${policy}`"
                :value="policy"
              >
                {{ formatCheckpointLabel(policy) }}
              </option>
              <option
                v-if="userPolicySelection && !availablePolicies.includes(userPolicySelection)"
                :value="userPolicySelection"
              >
                {{ formatCheckpointLabel(userPolicySelection) }} (current)
              </option>
            </select>

            <label>Opponent</label>
            <select
              :value="opponentPolicySelection || ''"
              :disabled="policiesLoading || props.isPolicySwapping || props.isEvaluating || props.isReplaying"
              @change="handlePolicySelection('opponent', $event)"
            >
              <option value="">Mirror player checkpoint</option>
              <option
                v-for="policy in availablePolicies"
                :key="`jax-opponent-checkpoint-${policy}`"
                :value="policy"
              >
                {{ formatCheckpointLabel(policy) }}
              </option>
              <option
                v-if="opponentPolicySelection && opponentPolicySelection !== '' && !availablePolicies.includes(opponentPolicySelection)"
                :value="opponentPolicySelection"
              >
                {{ formatCheckpointLabel(opponentPolicySelection) }} (current)
              </option>
            </select>

            <button
              type="button"
              class="ghost-btn"
              @click.stop="$emit('refresh-policies')"
              :disabled="policiesLoading || props.isPolicySwapping || !props.gameState?.run_id"
              title="Refresh checkpoint list from MLflow"
            >
              <span v-if="policiesLoading">Loading...</span>
              <span v-else>Refresh checkpoints</span>
            </button>
          </div>
          <div class="status-note">
            Current player: {{ formatCheckpointLabel(userPolicySelection) }}
            <span v-if="opponentPolicySelection">
              · opponent: {{ formatCheckpointLabel(opponentPolicySelection) }}
            </span>
            <span v-else>
              · opponent mirrors player
            </span>
          </div>
          <div v-if="policyLoadError" class="policy-status error">
            {{ policyLoadError }}
          </div>
        </div>

        <div v-if="playDiagnosticsEnabled" class="param-category selector-intent-card">
          <h5>Live Play State</h5>
          <div class="parameters-grid">
            <div class="param-item" data-tooltip="Current offense play conditioning applied to the low-level policy.">
              <span class="param-name">Offense play:</span>
              <span class="param-value">{{ livePlaySummary.playLabel }}</span>
            </div>
            <div class="param-item" data-tooltip="Whether an offense play is currently active.">
              <span class="param-name">Active:</span>
              <span class="param-value">{{ livePlaySummary.active ? 'Yes' : 'No' }}</span>
            </div>
            <div class="param-item" data-tooltip="Number of environment steps elapsed under the current offense play.">
              <span class="param-name">Age:</span>
              <span class="param-value">{{ livePlaySummary.age }}</span>
            </div>
            <div class="param-item" data-tooltip="Remaining commitment steps before selector reselection is eligible.">
              <span class="param-name">Commitment remaining:</span>
              <span class="param-value">{{ livePlaySummary.commitmentRemaining }}</span>
            </div>
            <div class="param-item" data-tooltip="App-side selector segment counter for this possession.">
              <span class="param-name">Selector segment:</span>
              <span class="param-value">{{ livePlaySummary.selectorSegmentIndex }}</span>
            </div>
            <div class="param-item" data-tooltip="Most recent selector boundary that advanced the segment.">
              <span class="param-name">Last boundary:</span>
              <span class="param-value">{{ livePlaySummary.boundaryReason }}</span>
            </div>
            <div class="param-item" data-tooltip="Boundary that would trigger if the next model-driven step started from the currently displayed state.">
              <span class="param-name">Eligible boundary:</span>
              <span class="param-value">{{ liveSelectorDebugSummary.eligibleBoundary }}</span>
            </div>
            <div class="param-item" data-tooltip="Whether JAX runtime selector logic is active for this loaded checkpoint and current team.">
              <span class="param-name">Selector runtime:</span>
              <span class="param-value">{{ liveSelectorDebugSummary.runtimeEnabled }}</span>
            </div>
            <div class="param-item" data-tooltip="Whether the loaded model exposes an intent selector head.">
              <span class="param-name">Model selector:</span>
              <span class="param-value">{{ liveSelectorDebugSummary.modelSelectorEnabled }}</span>
            </div>
            <div class="param-item" data-tooltip="Whether selector training/runtime was enabled in the MLflow training params for this run.">
              <span class="param-name">Training selector:</span>
              <span class="param-value">{{ liveSelectorDebugSummary.trainingSelectorEnabled }}</span>
            </div>
            <div class="param-item" data-tooltip="Whether the selector can reselect after timeout or completed-pass boundaries.">
              <span class="param-name">Multiselect:</span>
              <span class="param-value">{{ liveSelectorDebugSummary.multiselectEnabled }}</span>
            </div>
            <div class="param-item" data-tooltip="Whether interactive JAX runtime bypasses training alpha fallback and samples from the learned selector distribution whenever possible.">
              <span class="param-name">Force learned runtime:</span>
              <span class="param-value">{{ liveSelectorDebugSummary.forceLearnedRuntime }}</span>
            </div>
            <div class="param-item" data-tooltip="Effective runtime selector alpha. In dev UI this should normally be 1.0 so selection uses the learned selector instead of training-time uniform fallback.">
              <span class="param-name">Runtime alpha:</span>
              <span class="param-value">{{ liveSelectorDebugSummary.alpha }}</span>
            </div>
            <div class="param-item" data-tooltip="Current selector epsilon floor mixed into learned probabilities before alpha fallback.">
              <span class="param-name">Runtime eps:</span>
              <span class="param-value">{{ liveSelectorDebugSummary.eps }}</span>
            </div>
            <div class="param-item" data-tooltip="Training alpha loaded from MLflow/checkpoint metadata before the dev-runtime override.">
              <span class="param-name">Training alpha:</span>
              <span class="param-value">{{ liveSelectorDebugSummary.trainingAlpha }}</span>
            </div>
            <div class="param-item" data-tooltip="Training epsilon loaded from MLflow/checkpoint metadata before the dev-runtime override.">
              <span class="param-name">Training eps:</span>
              <span class="param-value">{{ liveSelectorDebugSummary.trainingEps }}</span>
            </div>
            <div class="param-item" data-tooltip="Minimum current-play age before a completed pass can trigger reselection.">
              <span class="param-name">Min play steps:</span>
              <span class="param-value">{{ liveSelectorDebugSummary.minPlaySteps }}</span>
            </div>
            <div class="param-item" data-tooltip="Commitment length used when a new selector play is applied.">
              <span class="param-name">Commitment steps:</span>
              <span class="param-value">{{ liveSelectorDebugSummary.commitmentSteps }}</span>
            </div>
            <div class="param-item" data-tooltip="Source of the last selector transition: learned_selector means sampled from learned selector distribution; uniform_fallback means alpha fallback chose uniformly.">
              <span class="param-name">Last source:</span>
              <span class="param-value">{{ liveSelectorDebugSummary.lastTransitionSource }}</span>
            </div>
            <div class="param-item" data-tooltip="Intent index selected by the last selector transition.">
              <span class="param-name">Last selected z:</span>
              <span class="param-value">{{ liveSelectorDebugSummary.lastTransitionIntent }}</span>
            </div>
            <div class="param-item" data-tooltip="Intent index that was active immediately before the last selector transition.">
              <span class="param-name">Previous z:</span>
              <span class="param-value">{{ liveSelectorDebugSummary.lastTransitionPreviousIntent }}</span>
            </div>
            <div class="param-item" data-tooltip="Whether the last selector transition changed the active play index. No means the selector resampled the same play.">
              <span class="param-name">Changed play:</span>
              <span class="param-value">{{ liveSelectorDebugSummary.lastTransitionChanged }}</span>
            </div>
            <div class="param-item" data-tooltip="Whether the last transition used the learned selector rather than uniform fallback.">
              <span class="param-name">Used selector:</span>
              <span class="param-value">{{ liveSelectorDebugSummary.lastTransitionUsedSelector }}</span>
            </div>
            <div class="param-item" data-tooltip="Deployed probability assigned to the current play by the selector distribution.">
              <span class="param-name">Current deployed prob:</span>
              <span class="param-value">{{ liveSelectorDebugSummary.currentDeployedProb }}</span>
            </div>
            <div class="param-item" data-tooltip="Raw learned selector probability for the current play before epsilon and alpha mixing.">
              <span class="param-name">Current raw prob:</span>
              <span class="param-value">{{ liveSelectorDebugSummary.currentRawProb }}</span>
            </div>
            <div class="param-item" data-tooltip="Mixed selector probability for the current play after epsilon but before alpha fallback.">
              <span class="param-name">Current mixed prob:</span>
              <span class="param-value">{{ liveSelectorDebugSummary.currentMixedProb }}</span>
            </div>
            <div class="param-item" data-tooltip="Rank of the current play by deployed selector probability; 1 is most likely.">
              <span class="param-name">Current deployed rank:</span>
              <span class="param-value">{{ liveSelectorDebugSummary.currentDeployedRank }}</span>
            </div>
            <div class="param-item" data-tooltip="Whether the previous executed step completed a pass and can be considered for pass-boundary reselection.">
              <span class="param-name">Completed-pass boundary:</span>
              <span class="param-value">{{ liveSelectorDebugSummary.lastCompletedPassBoundary }}</span>
            </div>
            <div class="param-item" data-tooltip="Whether the previous executed step produced an offensive rebound and can trigger play reselection after the minimum play age.">
              <span class="param-name">Offensive-rebound boundary:</span>
              <span class="param-value">{{ liveSelectorDebugSummary.lastOffensiveReboundBoundary }}</span>
            </div>
            <div class="param-item" data-tooltip="Whether that completed-pass boundary has reached the configured minimum play age and can trigger selector reselection now.">
              <span class="param-name">Pass min met:</span>
              <span class="param-value">{{ liveSelectorDebugSummary.completedPassMinStepsMet }}</span>
            </div>
            <div class="param-item" data-tooltip="Additional current-play steps needed before a completed-pass boundary can trigger selector reselection.">
              <span class="param-name">Pass min remaining:</span>
              <span class="param-value">{{ liveSelectorDebugSummary.completedPassMinStepsRemaining }}</span>
            </div>
            <div class="param-item" data-tooltip="Whether the current offense play is visible to the defensive policy view.">
              <span class="param-name">Defense-visible:</span>
              <span class="param-value">{{ livePlaySummary.visibleToDefense ? 'Yes' : 'No' }}</span>
            </div>
            <div class="param-item" data-tooltip="Current defense intent state, if defense intent learning is enabled.">
              <span class="param-name">Defense play:</span>
              <span class="param-value">{{ livePlaySummary.defensePlayLabel }}</span>
            </div>
          </div>
        </div>

        <div class="param-category selector-intent-card">
          <h5>Start Template</h5>
          <p class="entropy-note">
            Use the loaded template library as a playable setup. Loading a library alone does not change the board until you apply or start from a template.
          </p>
          <div v-if="hasLoadedStartTemplates" class="start-template-thumbnail-grid">
            <button
              v-for="thumb in startTemplateThumbnailModels"
              :key="`policy-template-thumb-${thumb.id}`"
              type="button"
              class="start-template-thumbnail-btn"
              :class="{ active: selectedStartTemplateId === thumb.id }"
              :title="`Select ${thumb.label}${thumb.model.mirrored ? ' (mirrored)' : ''}`"
              @click="selectStartTemplate(thumb.id)"
            >
              <svg
                class="start-template-thumbnail-svg"
                :viewBox="`0 0 ${thumb.model.viewBox.width} ${thumb.model.viewBox.height}`"
                aria-hidden="true"
              >
                <rect
                  class="start-template-preview-board"
                  :x="thumb.model.court.x"
                  :y="thumb.model.court.y"
                  :width="thumb.model.court.width"
                  :height="thumb.model.court.height"
                  rx="4"
                />
                <line
                  class="start-template-preview-line"
                  :x1="thumb.model.court.backboardX"
                  :y1="thumb.model.court.laneY"
                  :x2="thumb.model.court.backboardX"
                  :y2="thumb.model.court.laneY + thumb.model.court.laneHeight"
                />
                <circle
                  class="start-template-preview-line"
                  :cx="thumb.model.court.hoopX"
                  :cy="thumb.model.court.hoopY"
                  :r="thumb.model.court.hoopRadius"
                />
                <rect
                  class="start-template-preview-line"
                  :x="thumb.model.court.laneX"
                  :y="thumb.model.court.laneY"
                  :width="thumb.model.court.laneWidth"
                  :height="thumb.model.court.laneHeight"
                />
                <path
                  class="start-template-preview-line"
                  :d="`M ${thumb.model.court.arcLineX} ${thumb.model.court.arcTopY}
                       A ${thumb.model.court.arcRadius} ${thumb.model.court.arcRadius} 0 0 1 ${thumb.model.court.arcLineX} ${thumb.model.court.arcBottomY}`"
                />
                <text
                  v-for="entry in thumb.model.entries"
                  :key="`policy-thumb-${thumb.id}-${entry.key}`"
                  :x="entry.x"
                  :y="entry.y"
                  text-anchor="middle"
                  dominant-baseline="middle"
                  :class="['start-template-preview-marker', 'thumbnail-marker', `team-${entry.team}`]"
                >
                  {{ entry.marker }}
                </text>
              </svg>
              <span class="start-template-thumbnail-label">{{ thumb.label }}</span>
            </button>
          </div>
          <div v-if="hasLoadedStartTemplates" class="eval-row">
            <label>Template</label>
            <select v-model="selectedStartTemplateId" :disabled="props.isEvaluating || props.isReplaying">
              <option v-for="opt in startTemplateOptions" :key="`policy-template-${opt.value}`" :value="opt.value">
                {{ opt.label }}
              </option>
            </select>
            <label class="inline-label">
              <input type="checkbox" v-model="selectedStartTemplateMirrored" :disabled="props.isEvaluating || props.isReplaying" />
              Mirror
            </label>
            <button
              class="ghost-btn"
              @click="handleApplyStartTemplateToBoard"
              :disabled="props.isEvaluating || props.isReplaying || !selectedStartTemplateId"
            >
              Apply to board
            </button>
            <button
              class="ghost-btn"
              @click="handleStartSelfPlayFromTemplate"
              :disabled="props.isEvaluating || props.isReplaying || !props.aiMode || props.gameState?.done || !selectedStartTemplateId"
            >
              Start self-play from template
            </button>
          </div>
          <div v-else class="policy-status">
            No start-template library is loaded. Load one in the Template tab first.
          </div>
          <div v-if="startTemplateActionStatus" class="status-note">
            {{ startTemplateActionStatus }}
          </div>
          <div v-if="startTemplateActionError" class="policy-status error">
            {{ startTemplateActionError }}
          </div>
        </div>

        <div v-if="hasSelectorIntentPreferences" class="param-category selector-intent-card">
          <h5>Intent Preferences</h5>
          <div class="eval-row selector-plot-row">
            <label>Plot</label>
            <select v-model="selectedSelectorIntentPlotMode">
              <option
                v-for="opt in selectorIntentPlotModeOptions"
                :key="`selector-plot-${opt.value}`"
                :value="opt.value"
              >
                {{ opt.label }}
              </option>
            </select>
            <span class="status-note">Bar widths and entropy summary use {{ selectorIntentPlotLabel.toLowerCase() }} probabilities.</span>
          </div>
          <p class="entropy-note">
            Selector preferences for the current offense state in fixed intent order.
            <span v-if="selectorIntentPreferences.selectionMode">
              Mode {{ String(selectorIntentPreferences.selectionMode) }}
            </span>
            <span v-if="selectorIntentPreferences.alphaCurrent !== null">
              Alpha {{ Number(selectorIntentPreferences.alphaCurrent).toFixed(3) }}
            </span>
            <span v-if="selectorIntentPreferences.epsCurrent !== null">
              · Eps {{ Number(selectorIntentPreferences.epsCurrent).toFixed(3) }}
            </span>
            <span v-if="selectorIntentPreferences.valueEstimate !== null">
              · Value {{ Number(selectorIntentPreferences.valueEstimate).toFixed(3) }}
            </span>
            <span v-if="selectorIntentEntropy.entropy !== null">
              · {{ selectorIntentPlotLabel }} Entropy {{ Number(selectorIntentEntropy.entropy).toFixed(3) }}
            </span>
            <span v-if="selectorIntentEntropy.normalizedEntropy !== null">
              (norm {{ Number(selectorIntentEntropy.normalizedEntropy).toFixed(3) }})
            </span>
            <span v-if="selectorIntentEntropy.klToUniform !== null">
              · {{ selectorIntentPlotLabel }} KL-U {{ Number(selectorIntentEntropy.klToUniform).toFixed(3) }}
            </span>
            <span v-if="selectorIntentEntropy.normalizedKlToUniform !== null">
              (norm {{ Number(selectorIntentEntropy.normalizedKlToUniform).toFixed(3) }})
            </span>
          </p>
          <p class="entropy-note">
            Raw = selector softmax. Mixed = selector-branch probabilities after epsilon floor. Deployed = final runtime distribution after alpha mixes the selector branch with uniform fallback.
            Click a play row to make it the active play for the current possession.
          </p>
          <div class="entropy-table-wrapper">
            <table class="entropy-table">
              <thead>
                <tr>
                  <th>#</th>
                  <th>Play</th>
                  <th>Raw</th>
                  <th>Mixed</th>
                  <th>Deployed</th>
                  <th>Logit</th>
                </tr>
              </thead>
              <tbody>
                <tr
                  v-for="(item, idx) in selectorIntentPreferences.items"
                  :key="`selector-intent-${item.intent_index}`"
                  class="selector-intent-row"
                  :class="{
                    'current-intent-row': Number(item.intent_index) === Number(selectorIntentPreferences.currentIntentIndex),
                    'selector-intent-row-disabled': intentControlsDisabled,
                  }"
                  :style="{ '--selector-prob-width': `${Math.max(0, Math.min(100, getSelectorIntentPlotProb(item) * 100)).toFixed(2)}%` }"
                  :tabindex="intentControlsDisabled ? -1 : 0"
                  role="button"
                  :aria-disabled="intentControlsDisabled ? 'true' : 'false'"
                  :aria-label="`Activate ${formatPlayLabel(item.intent_index, props.gameState?.play_name_map, item.play_name)}`"
                  @click="activateIntentPreference(item)"
                  @keydown.enter.prevent="activateIntentPreference(item)"
                  @keydown.space.prevent="activateIntentPreference(item)"
                >
                  <td>{{ idx + 1 }}</td>
                  <td>{{ formatPlayLabel(item.intent_index, props.gameState?.play_name_map, item.play_name) }}</td>
                  <td>{{ (Number(item.raw_prob ?? item.prob ?? 0) * 100).toFixed(2) }}%</td>
                  <td>{{ (Number(item.mixed_prob ?? item.raw_prob ?? item.prob ?? 0) * 100).toFixed(2) }}%</td>
                  <td>{{ (Number(item.deployed_prob ?? item.prob ?? 0) * 100).toFixed(2) }}%</td>
                  <td>{{ Number(item.logit).toFixed(3) }}</td>
                </tr>
              </tbody>
            </table>
          </div>
          <div class="policy-status error" v-if="intentStateError">
            {{ intentStateError }}
          </div>
        </div>
        <div
          v-else-if="selectorEnabled"
          class="policy-status"
        >
          {{ selectorIntentUnavailableReason }}
        </div>

        <div v-if="!policyProbabilities || !hasPolicyData" class="no-data">
          No policy probabilities available yet.
        </div>
        <div v-else class="parameters-grid">
          <div
            v-for="row in policyRowsByPlayer"
            :key="`policy-${row.playerId}`"
            class="param-category"
          >
            <h5>Player {{ row.playerId }}</h5>
            <div v-if="!row.actions.length" class="no-data">
              No legal actions available.
            </div>
            <div v-else class="entropy-table-wrapper">
              <table class="entropy-table">
                <thead>
                  <tr>
                    <th>#</th>
                    <th>Action</th>
                    <th>Prob</th>
                  </tr>
                </thead>
                <tbody>
                  <tr
                    v-for="(action, idx) in row.actions"
                    :key="`${row.playerId}-${action.action}`"
                    :class="[
                      'probability-bar-row',
                      { 'current-intent-row': isSelectedPolicyAction(row.playerId, action.action) }
                    ]"
                    :style="{ '--selector-prob-width': `${Math.max(0, Math.min(100, Number(action.prob) * 100)).toFixed(2)}%` }"
                  >
                    <td>{{ idx + 1 }}</td>
                    <td>{{ action.action }}</td>
                    <td>{{ (action.prob * 100).toFixed(2) }}%</td>
                  </tr>
                </tbody>
              </table>
            </div>
          </div>
        </div>
      </div>
    </div>

    <!-- Playbook Tab -->
    <div v-if="activeTab === 'playbook'" class="tab-content">
      <div class="entropy-section">
        <h4>Playbook</h4>
        <p class="entropy-note">
          Aggregate intent-conditioned rollout patterns from the current state or a captured snapshot. The main board renders trajectory overlays after generation.
        </p>

        <div class="playbook-controls">
          <div class="eval-row">
            <label>Intent indices</label>
            <input
              type="text"
              v-model="playbookIntentInput"
              placeholder="0, 1, 2, 3"
              :disabled="playbookControlsDisabled"
            />
            <span class="status-note">Parsed: {{ playbookSelectedIntentLabels.join(', ') || 'none' }}</span>
          </div>

          <div class="eval-row">
            <label>Rollouts / play</label>
            <input
              type="number"
              min="1"
              :max="playbookMaxRolloutsPerIntent"
              v-model.number="playbookNumRollouts"
              :disabled="playbookControlsDisabled"
            />
            <span class="status-note">
              Total: {{ playbookTotalRollouts.toLocaleString() }} rollouts
              ({{ playbookRolloutsPerIntent.toLocaleString() }} per play × {{ playbookSelectedIntentIndices.length }} plays)
            </span>
            <span class="status-note" v-if="isJaxModel">
              JAX Playbook uses a batched compiled path for checkpoint-backed models.
            </span>
            <label>Horizon</label>
            <input
              type="number"
              min="1"
              max="256"
              v-model.number="playbookMaxSteps"
              :disabled="playbookControlsDisabled || playbookRunToEnd"
            />
            <label class="inline-label">
              <input
                type="checkbox"
                v-model="playbookRunToEnd"
                :disabled="playbookControlsDisabled"
              />
              Run to end
            </label>
            <button
              class="eval-run-btn"
              @click="handleRunPlaybookAnalysis"
              :disabled="playbookControlsDisabled"
            >
              {{ playbookRunning ? 'Generating…' : 'Generate' }}
            </button>
            <button
              v-if="playbookRunning"
              class="eval-run-btn secondary"
              @click="handleCancelPlaybookAnalysis"
              type="button"
            >
              Cancel
            </button>
          </div>

          <div v-if="playbookRunning" class="eval-progress-wrap">
            <div
              class="eval-progress-bar"
              :aria-valuenow="playbookProgressSafe.completed"
              :aria-valuemin="0"
              :aria-valuemax="Math.max(1, playbookProgressSafe.total)"
              role="progressbar"
            >
              <div
                class="eval-progress-fill"
                :class="{ indeterminate: playbookProgressSafe.total <= 0 }"
                :style="playbookProgressSafe.total > 0 ? { width: playbookProgressPercent } : null"
              />
            </div>
            <span class="eval-status">
              {{ playbookProgressSafe.completed }}/{{ playbookProgressSafe.total || playbookTotalRollouts }}
            </span>
            <span class="eval-status" v-if="playbookProgressSafe.total > 0">({{ playbookProgressPercent }})</span>
          </div>

          <div class="eval-row">
            <label class="inline-label">
              <input
                type="radio"
                :checked="playbookUseSnapshot"
                @change="playbookUseSnapshot = true"
                :disabled="playbookControlsDisabled"
              />
              Snapshot source
            </label>
            <label class="inline-label">
              <input
                type="radio"
                :checked="!playbookUseSnapshot"
                @change="playbookUseSnapshot = false"
                :disabled="playbookControlsDisabled"
              />
              Current state source
            </label>
            <span class="status-note" v-if="playbookUseSnapshot">
              {{ counterfactualSnapshotAvailable ? 'Using captured snapshot as pinned start state.' : 'No snapshot available yet.' }}
            </span>
          </div>

          <div class="eval-row">
            <label class="inline-label">
              <input
                type="checkbox"
                v-model="playbookPlayerDeterministic"
                :disabled="playbookControlsDisabled"
              />
              {{ teamNames.player }} deterministic
            </label>
            <label class="inline-label">
              <input
                type="checkbox"
                v-model="playbookOpponentDeterministic"
                :disabled="playbookControlsDisabled"
              />
              {{ teamNames.opponent }} deterministic
            </label>
            <span class="status-note">
              {{ playbookRunToEnd
                ? 'Rollouts continue until the possession ends; Horizon is ignored.'
                : 'Fully deterministic rollouts from the same source state collapse to a single trajectory.' }}
            </span>
          </div>
        </div>

        <div class="policy-status error" v-if="playbookError">
          {{ playbookError }}
        </div>

        <div v-if="!playbookResult?.panels?.length" class="no-data">
          No playbook preview generated yet.
        </div>
        <div v-else class="status-note">
          Generated {{ playbookResult.panels.length }} intent trajectories using
          {{ playbookResult.run_to_end ? 'full-possession rollouts' : `a ${playbookResult.max_steps}-step horizon` }}.
          Use the Playbook dropdown above the main board to inspect them.
        </div>
        <div v-if="playbookResult?.panels?.length" class="playbook-summary-table-wrap">
          <table class="playbook-summary-table">
            <thead>
              <tr>
                <th>Play</th>
                <th>Rollouts</th>
                <th>Total Shots</th>
                <th>Shot Rollout Rate</th>
                <th>Avg First Shot Step</th>
                <th>Avg Terminated Steps</th>
                <th>Primary Shooter</th>
                <th>Next Selected Plays</th>
                <th
                  v-for="playerId in playbookOffenseColumnIds"
                  :key="`playbook-summary-head-p${playerId}`"
                >
                  P{{ playerId }} Shots
                </th>
                <th>Terminal Outcomes</th>
                <th>Turnover Reasons</th>
              </tr>
            </thead>
            <tbody>
              <tr
                v-for="panel in playbookResult.panels"
                :key="`playbook-debug-${panel.intent_index}`"
              >
                <td class="playbook-summary-play-cell">
                  {{ formatPlayLabel(panel.intent_index, playbookResult?.play_name_map || props.gameState?.play_name_map, panel.play_name) }}
                </td>
                <td>{{ Number(panel?.num_rollouts || 0) }}</td>
                <td>{{ formatPlaybookTotalShots(panel) }}</td>
                <td>{{ ((Number(panel?.shot_rollout_rate || 0)) * 100).toFixed(0) }}%</td>
                <td>{{ panel?.avg_first_shot_step == null ? 'none' : Number(panel.avg_first_shot_step).toFixed(2) }}</td>
                <td>{{ panel?.avg_terminated_steps == null ? 'n/a' : Number(panel.avg_terminated_steps).toFixed(2) }}</td>
                <td>{{ getPlaybookPrimaryShooterSummary(panel) }}</td>
                <td>{{ formatPlaybookNextIntentSummary(panel) }}</td>
                <td
                  v-for="playerId in playbookOffenseColumnIds"
                  :key="`playbook-summary-${panel.intent_index}-p${playerId}`"
                >
                  {{ formatPlaybookPlayerShotCell(panel, playerId) }}
                </td>
                <td>{{ formatPlaybookOutcomeSummary(panel) }}</td>
                <td>{{ formatPlaybookTurnoverSummary(panel) }}</td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>
    </div>

    <!-- Moves Tab -->
    <div v-if="activeTab === 'moves'" class="tab-content">
      <div class="moves-section">
        <h4>Team Moves History ({{ props.gameState?.user_team_name || 'Unknown' }})</h4>
        <div class="moves-summary">
          <span class="summary-label">Pressure exposure:</span>
          <span class="summary-value">{{ pressureExposureDisplay }}</span>
        </div>
        <div v-if="props.moveHistory.length === 0" class="no-moves">
          No moves recorded yet.
        </div>
        <table v-else class="moves-table">
          <thead>
            <tr>
              <th>Turn</th>
              <th>Shot Clock</th>
              <th v-for="playerId in allPlayerIds" :key="playerId">
                Player {{ playerId }}
              </th>
              <th>Off Value</th>
              <th>Def Value</th>
            </tr>
          </thead>
          <tbody>
            <tr v-for="move in props.moveHistory" :key="move.id || move.turn" :class="{ 'current-shot-clock-row': !move.isNoteRow && (move.shotClock === props.currentShotClock || (move.isEndRow && props.gameState?.done)) }">
              <template v-if="move.isNoteRow">
                <td class="moves-note-cell" :colspan="movesColumnCount">
                  {{ move.noteText || 'Note' }}
                </td>
              </template>
              <template v-else>
              <td>{{ move.turn }}</td>
              <td class="shot-clock-cell">{{ move.shotClock !== undefined ? move.shotClock : '-' }}</td>
              <td v-for="playerId in allPlayerIds" :key="playerId" class="move-cell">
                <div class="move-action">
                  <span v-if="move.ballHolder === playerId" class="ball-holder-icon">🏀 </span>
                  <span v-if="move.mctsPlayers && move.mctsPlayers.includes(playerId)" class="mcts-icon" title="Selected via MCTS">🔍 </span>
                  {{ move.moves[`Player ${playerId}`] || 'NOOP' }}
                </div>
                <div v-if="getShotResultInfo(move, playerId)" class="shot-result-info">
                  ({{ getShotResultInfo(move, playerId).label }} FG {{ (getShotResultInfo(move, playerId).probability * 100).toFixed(1) }}%)
                </div>
                <div v-if="getPassStealProbability(move, playerId) !== null" class="pass-steal-info">
                  ({{ (getPassStealProbability(move, playerId) * 100).toFixed(1) }}% steal risk)
                </div>
                <div v-if="getDefenderPressureProbability(move, playerId) !== null" class="defender-pressure-info">
                  ({{ (getDefenderPressureProbability(move, playerId) * 100).toFixed(1) }}% turnover risk)
                </div>
                <div
                  v-if="getReboundContestProbability(move, playerId)"
                  class="rebound-contest-prob-info"
                  :title="`Rebound winner probability among qualified contesters${getReboundContestProbability(move, playerId).fallbackGlobal ? ' (global fallback)' : ''}`"
                >
                  ({{ (getReboundContestProbability(move, playerId).prob * 100).toFixed(1) }}% rebound)
                </div>
              </td>
              <td class="value-cell">
                {{ move.offensiveValue !== null && move.offensiveValue !== undefined ? move.offensiveValue.toFixed(3) : '-' }}
              </td>
              <td class="value-cell">
                {{ move.defensiveValue !== null && move.defensiveValue !== undefined ? move.defensiveValue.toFixed(3) : '-' }}
              </td>
              </template>
            </tr>
          </tbody>
        </table>
      </div>
    </div>

    <!-- Pass Lab Tab -->
    <div v-if="activeTab === 'pass_lab'" class="tab-content pass-lab-tab">
      <div class="param-category pass-lab-shell">
        <div class="pass-lab-header">
          <div>
            <h5>Pass Turnover Playground</h5>
            <p class="status-note">
              Drag players on the board and tune parameters locally. The board labels show pass completion; the table shows turnover risk.
            </p>
          </div>
          <div class="pass-lab-actions">
            <button class="refresh-policies-btn" type="button" @click="resetPassLabFromGameState(true)">
              Reset from board
            </button>
            <button class="refresh-policies-btn" type="button" @click="copyPassLabParamsFromRuntime">
              Copy runtime params
            </button>
            <button
              class="refresh-policies-btn"
              type="button"
              @click="applyPassLabParamsToRuntime"
              :disabled="isPressureSectionUpdating('pass') || !passLabRuntimeApplyEnabled"
              :title="passLabRuntimeApplyEnabled ? 'Apply these local pass parameters to the live environment runtime' : 'Speed/reaction Pass Lab is local-only until it is ported to the backend runtime'"
            >
              {{ isPressureSectionUpdating('pass') ? 'Saving...' : 'Apply to live env' }}
            </button>
          </div>
        </div>

        <div v-if="!props.gameState || !passLabPositions.length" class="no-data">
          Load a game state to use the pass playground.
        </div>
        <div v-else class="pass-lab-layout pass-lab-main-board-mode">
          <div class="pass-lab-board-note">
            <h5>Main Board Active</h5>
            <p>
              Use the main game board to drag players. Pass Lab supplies the placement positions and pass-risk overlay while this tab is open.
            </p>
          </div>

          <div class="pass-lab-side-panel">
            <div class="pass-lab-control-card">
              <h5>Setup</h5>
              <div class="pass-lab-form-row">
                <label>Passer</label>
                <select v-model.number="passLabBallHolder">
                  <option v-for="pid in passLabPlayerOptions" :key="`pass-lab-passer-${pid}`" :value="pid">
                    {{ passLabPlayerLabel(pid) }}
                  </option>
                </select>
              </div>
              <div class="pass-lab-summary-grid">
                <div>
                  <span>Targets</span>
                  <strong>{{ passLabRows.length }}</strong>
                </div>
                <div>
                  <span>Defenders</span>
                  <strong>{{ passLabOpponentIds.length }}</strong>
                </div>
                <div>
                  <span>Model</span>
                  <strong>{{ passLabParams.pass_interception_model || 'reaction' }}</strong>
                </div>
              </div>
            </div>

            <div class="pass-lab-control-card">
              <h5>Local Parameters</h5>
              <div class="pass-lab-form-row">
                <label>Model</label>
                <select v-model="passLabParams.pass_interception_model">
                  <option value="reaction">Speed / reaction (primary)</option>
                  <option value="line">Production line</option>
                  <option value="lob_aware">Production lob-aware</option>
                </select>
              </div>
              <div v-if="passLabUsesReactionModel" class="pass-lab-param-section">
                <div class="pass-lab-section-title">Speed Model</div>
                <div class="pass-lab-param-grid">
                  <label>
                    <span class="pass-lab-param-label">
                      <span>Pass speed <code>{{ passLabParamMeta('pass_speed').symbol }}</code></span>
                      <span
                        class="template-help pass-lab-param-help"
                        :data-tooltip="passLabParamMeta('pass_speed').tooltip"
                        :title="passLabParamMeta('pass_speed').tooltip"
                        aria-label="Pass speed parameter help"
                        tabindex="0"
                      >?</span>
                    </span>
                    <input type="number" min="0.1" step="0.1" v-model.number="passLabParams.pass_speed" />
                  </label>
                  <label>
                    <span class="pass-lab-param-label">
                      <span>Reaction time <code>{{ passLabParamMeta('defender_reaction_time').symbol }}</code></span>
                      <span
                        class="template-help pass-lab-param-help"
                        :data-tooltip="passLabParamMeta('defender_reaction_time').tooltip"
                        :title="passLabParamMeta('defender_reaction_time').tooltip"
                        aria-label="Reaction time parameter help"
                        tabindex="0"
                      >?</span>
                    </span>
                    <input type="number" min="0" step="0.05" v-model.number="passLabParams.defender_reaction_time" />
                  </label>
                  <label>
                    <span class="pass-lab-param-label">
                      <span>Defender speed <code>{{ passLabParamMeta('defender_speed').symbol }}</code></span>
                      <span
                        class="template-help pass-lab-param-help"
                        :data-tooltip="passLabParamMeta('defender_speed').tooltip"
                        :title="passLabParamMeta('defender_speed').tooltip"
                        aria-label="Defender speed parameter help"
                        tabindex="0"
                      >?</span>
                    </span>
                    <input type="number" min="0" step="0.05" v-model.number="passLabParams.defender_speed" />
                  </label>
                  <label>
                    <span class="pass-lab-param-label">
                      <span>Reach radius <code>{{ passLabParamMeta('defender_reach_radius').symbol }}</code></span>
                      <span
                        class="template-help pass-lab-param-help"
                        :data-tooltip="passLabParamMeta('defender_reach_radius').tooltip"
                        :title="passLabParamMeta('defender_reach_radius').tooltip"
                        aria-label="Reach radius parameter help"
                        tabindex="0"
                      >?</span>
                    </span>
                    <input type="number" min="0" step="0.05" v-model.number="passLabParams.defender_reach_radius" />
                  </label>
                  <label>
                    <span class="pass-lab-param-label">
                      <span>Reaction softness <code>{{ passLabParamMeta('reaction_softness').symbol }}</code></span>
                      <span
                        class="template-help pass-lab-param-help"
                        :data-tooltip="passLabParamMeta('reaction_softness').tooltip"
                        :title="passLabParamMeta('reaction_softness').tooltip"
                        aria-label="Reaction softness parameter help"
                        tabindex="0"
                      >?</span>
                    </span>
                    <input type="number" min="0.05" step="0.05" v-model.number="passLabParams.reaction_softness" />
                  </label>
                  <label>
                    <span class="pass-lab-param-label">
                      <span>Base passer risk <code>{{ passLabParamMeta('base_passer_risk').symbol }}</code></span>
                      <span
                        class="template-help pass-lab-param-help"
                        :data-tooltip="passLabParamMeta('base_passer_risk').tooltip"
                        :title="passLabParamMeta('base_passer_risk').tooltip"
                        aria-label="Base passer risk parameter help"
                        tabindex="0"
                      >?</span>
                    </span>
                    <input type="number" min="0" max="1" step="0.01" v-model.number="passLabParams.base_passer_risk" />
                  </label>
                  <label>
                    <span class="pass-lab-param-label">
                      <span>Passer decay <code>{{ passLabParamMeta('passer_pressure_decay').symbol }}</code></span>
                      <span
                        class="template-help pass-lab-param-help"
                        :data-tooltip="passLabParamMeta('passer_pressure_decay').tooltip"
                        :title="passLabParamMeta('passer_pressure_decay').tooltip"
                        aria-label="Passer decay parameter help"
                        tabindex="0"
                      >?</span>
                    </span>
                    <input type="number" min="0" step="0.05" v-model.number="passLabParams.passer_pressure_decay" />
                  </label>
                  <label>
                    <span class="pass-lab-param-label">
                      <span>Base receiver risk <code>{{ passLabParamMeta('base_receiver_risk').symbol }}</code></span>
                      <span
                        class="template-help pass-lab-param-help"
                        :data-tooltip="passLabParamMeta('base_receiver_risk').tooltip"
                        :title="passLabParamMeta('base_receiver_risk').tooltip"
                        aria-label="Base receiver risk parameter help"
                        tabindex="0"
                      >?</span>
                    </span>
                    <input type="number" min="0" max="1" step="0.01" v-model.number="passLabParams.base_receiver_risk" />
                  </label>
                  <label>
                    <span class="pass-lab-param-label">
                      <span>Alignment floor <code>{{ passLabParamMeta('receiver_alignment_min').symbol }}</code></span>
                      <span
                        class="template-help pass-lab-param-help"
                        :data-tooltip="passLabParamMeta('receiver_alignment_min').tooltip"
                        :title="passLabParamMeta('receiver_alignment_min').tooltip"
                        aria-label="Alignment floor parameter help"
                        tabindex="0"
                      >?</span>
                    </span>
                    <input type="number" min="0" max="1" step="0.05" v-model.number="passLabParams.receiver_alignment_min" />
                  </label>
                  <label>
                    <span class="pass-lab-param-label">
                      <span>Alignment width <code>{{ passLabParamMeta('receiver_alignment_width').symbol }}</code></span>
                      <span
                        class="template-help pass-lab-param-help"
                        :data-tooltip="passLabParamMeta('receiver_alignment_width').tooltip"
                        :title="passLabParamMeta('receiver_alignment_width').tooltip"
                        aria-label="Alignment width parameter help"
                        tabindex="0"
                      >?</span>
                    </span>
                    <input type="number" min="0.1" step="0.1" v-model.number="passLabParams.receiver_alignment_width" />
                  </label>
                  <label>
                    <span class="pass-lab-param-label">
                      <span>Max receiver hazard <code>{{ passLabParamMeta('max_receiver_hazard').symbol }}</code></span>
                      <span
                        class="template-help pass-lab-param-help"
                        :data-tooltip="passLabParamMeta('max_receiver_hazard').tooltip"
                        :title="passLabParamMeta('max_receiver_hazard').tooltip"
                        aria-label="Max receiver hazard parameter help"
                        tabindex="0"
                      >?</span>
                    </span>
                    <input type="number" min="0" max="1" step="0.05" v-model.number="passLabParams.max_receiver_hazard" />
                  </label>
                  <label>
                    <span class="pass-lab-param-label">
                      <span>Legacy lane weight <code>{{ passLabParamMeta('lane_weight').symbol }}</code></span>
                      <span
                        class="template-help pass-lab-param-help"
                        :data-tooltip="passLabParamMeta('lane_weight').tooltip"
                        :title="passLabParamMeta('lane_weight').tooltip"
                        aria-label="Legacy lane weight parameter help"
                        tabindex="0"
                      >?</span>
                    </span>
                    <input type="number" min="0" max="1" step="0.05" v-model.number="passLabParams.lane_weight" />
                  </label>
                </div>
              </div>
              <div class="pass-lab-param-section">
                <div class="pass-lab-section-title">
                  {{ passLabUsesReactionModel ? 'Legacy Line Term' : 'Legacy Line Model' }}
                </div>
                <p v-if="passLabUsesReactionModel" class="pass-lab-help-text">
                  These line-model parameters only matter when Legacy lane weight is above zero.
                </p>
                <div class="pass-lab-param-grid">
                  <label>
                    <span class="pass-lab-param-label">
                      <span>Base steal rate <code>{{ passLabParamMeta('base_steal_rate').symbol }}</code></span>
                      <span
                        class="template-help pass-lab-param-help"
                        :data-tooltip="passLabParamMeta('base_steal_rate').tooltip"
                        :title="passLabParamMeta('base_steal_rate').tooltip"
                        aria-label="Base steal rate parameter help"
                        tabindex="0"
                      >?</span>
                    </span>
                    <input type="number" min="0" max="1" step="0.01" v-model.number="passLabParams.base_steal_rate" />
                  </label>
                  <label>
                    <span class="pass-lab-param-label">
                      <span>Perp decay <code>{{ passLabParamMeta('steal_perp_decay').symbol }}</code></span>
                      <span
                        class="template-help pass-lab-param-help"
                        :data-tooltip="passLabParamMeta('steal_perp_decay').tooltip"
                        :title="passLabParamMeta('steal_perp_decay').tooltip"
                        aria-label="Perp decay parameter help"
                        tabindex="0"
                      >?</span>
                    </span>
                    <input type="number" min="0" step="0.01" v-model.number="passLabParams.steal_perp_decay" />
                  </label>
                  <label>
                    <span class="pass-lab-param-label">
                      <span>Distance factor <code>{{ passLabParamMeta('steal_distance_factor').symbol }}</code></span>
                      <span
                        class="template-help pass-lab-param-help"
                        :data-tooltip="passLabParamMeta('steal_distance_factor').tooltip"
                        :title="passLabParamMeta('steal_distance_factor').tooltip"
                        aria-label="Distance factor parameter help"
                        tabindex="0"
                      >?</span>
                    </span>
                    <input type="number" min="0" step="0.01" v-model.number="passLabParams.steal_distance_factor" />
                  </label>
                  <label>
                    <span class="pass-lab-param-label">
                      <span>Position min <code>{{ passLabParamMeta('steal_position_weight_min').symbol }}</code></span>
                      <span
                        class="template-help pass-lab-param-help"
                        :data-tooltip="passLabParamMeta('steal_position_weight_min').tooltip"
                        :title="passLabParamMeta('steal_position_weight_min').tooltip"
                        aria-label="Position min parameter help"
                        tabindex="0"
                      >?</span>
                    </span>
                    <input type="number" min="0" max="1" step="0.01" v-model.number="passLabParams.steal_position_weight_min" />
                  </label>
                  <label v-if="!passLabUsesReactionModel">
                    <span class="pass-lab-param-label">
                      <span>Passer pressure <code>{{ passLabParamMeta('pass_passer_pressure_weight').symbol }}</code></span>
                      <span
                        class="template-help pass-lab-param-help"
                        :data-tooltip="passLabParamMeta('pass_passer_pressure_weight').tooltip"
                        :title="passLabParamMeta('pass_passer_pressure_weight').tooltip"
                        aria-label="Passer pressure parameter help"
                        tabindex="0"
                      >?</span>
                    </span>
                    <input type="number" min="0" step="0.05" v-model.number="passLabParams.pass_passer_pressure_weight" />
                  </label>
                  <label v-if="!passLabUsesReactionModel">
                    <span class="pass-lab-param-label">
                      <span>Receiver pressure <code>{{ passLabParamMeta('pass_receiver_pressure_weight').symbol }}</code></span>
                      <span
                        class="template-help pass-lab-param-help"
                        :data-tooltip="passLabParamMeta('pass_receiver_pressure_weight').tooltip"
                        :title="passLabParamMeta('pass_receiver_pressure_weight').tooltip"
                        aria-label="Receiver pressure parameter help"
                        tabindex="0"
                      >?</span>
                    </span>
                    <input type="number" min="0" step="0.05" v-model.number="passLabParams.pass_receiver_pressure_weight" />
                  </label>
                  <label v-if="!passLabUsesReactionModel">
                    <span class="pass-lab-param-label">
                      <span>Lob lane mult <code>{{ passLabParamMeta('pass_lob_lane_multiplier').symbol }}</code></span>
                      <span
                        class="template-help pass-lab-param-help"
                        :data-tooltip="passLabParamMeta('pass_lob_lane_multiplier').tooltip"
                        :title="passLabParamMeta('pass_lob_lane_multiplier').tooltip"
                        aria-label="Lob lane mult parameter help"
                        tabindex="0"
                      >?</span>
                    </span>
                    <input type="number" min="0" max="1" step="0.05" v-model.number="passLabParams.pass_lob_lane_multiplier" />
                  </label>
                  <label v-if="!passLabUsesReactionModel">
                    <span class="pass-lab-param-label">
                      <span>Lob distance <code>{{ passLabParamMeta('pass_lob_receiver_distance').symbol }}</code></span>
                      <span
                        class="template-help pass-lab-param-help"
                        :data-tooltip="passLabParamMeta('pass_lob_receiver_distance').tooltip"
                        :title="passLabParamMeta('pass_lob_receiver_distance').tooltip"
                        aria-label="Lob distance parameter help"
                        tabindex="0"
                      >?</span>
                    </span>
                    <input type="number" min="0" step="0.5" v-model.number="passLabParams.pass_lob_receiver_distance" />
                  </label>
                </div>
              </div>
            </div>

            <div class="pass-lab-control-card pass-lab-results-card">
              <h5>Receiver Outcomes</h5>
              <div class="pass-lab-table-wrap">
                <table class="pass-lab-table">
                  <thead>
                    <tr>
                      <th>Receiver</th>
                      <th>Dist</th>
                      <th>Time</th>
                      <th>Turnover</th>
                      <th>Complete</th>
                      <th>Components</th>
                      <th>Top defender pressure</th>
                    </tr>
                  </thead>
                  <tbody>
                    <tr v-if="!passLabRows.length">
                      <td colspan="7" class="no-data">No legal pass targets for the selected passer.</td>
                    </tr>
                    <tr v-for="row in passLabRows" :key="`pass-lab-row-${row.receiverId}`">
                      <td>
                        {{ passLabPlayerLabel(row.receiverId) }}
                        <span v-if="row.lobCandidate" class="pass-lab-chip">lob</span>
                      </td>
                      <td>{{ row.distance.toFixed(1) }}</td>
                      <td>{{ row.passTime === null ? '—' : row.passTime.toFixed(2) }}</td>
                      <td class="risk-cell">{{ passLabPercent(row.turnover) }}</td>
                      <td class="safe-cell">{{ passLabPercent(row.completion) }}</td>
                      <td class="notes pass-lab-components">
                        P {{ passLabPercent(row.passerRisk) }} · R {{ passLabPercent(row.receiverRisk) }} · L {{ passLabPercent(row.laneRisk) }}
                      </td>
                      <td class="notes">{{ row.topDefenders }}</td>
                    </tr>
                  </tbody>
                </table>
              </div>
            </div>

            <div class="pass-lab-control-card pass-lab-equations-card">
              <h5>Speed Model Equations</h5>
              <p class="pass-lab-help-text">
                Units are board hexes and decision-step time. The production environment still uses the runtime-backed line model until this local model is ported.
              </p>
              <div class="pass-lab-equation-list">
                <div class="math-line"><MathEquation tex="d_{pass}=dist(A,B),\quad t_{pass}=\frac{d_{pass}}{v_{pass}}" /></div>
                <div class="math-line"><MathEquation tex="p_{passer}=1-\prod_i\left(1-b_p e^{-\lambda_p\max(0,dist(D_i,A)-1)}\right)" /></div>
                <div class="math-line"><MathEquation tex="t_i=\max(0,t_{pass}-t_{react}),\quad reach_i=v_d t_i+r_d" /></div>
                <div class="math-line"><MathEquation tex="p^{react}_i=\sigma\left(\frac{reach_i-dist(D_i,B)}{s_{react}}\right)" /></div>
                <div class="math-line"><MathEquation tex="a_i=a_{min}+(1-a_{min})\left(1-clip\left(\frac{perp_i}{w_a},0,1\right)\right)" /></div>
                <div class="math-line"><MathEquation tex="h_i=clip\left(b_r\,p^{react}_i\,a_i,0,h_{max}\right)" /></div>
                <div class="math-line"><MathEquation tex="p_{receiver}=1-\prod_i(1-h_i)" /></div>
                <div class="math-line"><MathEquation tex="p_{lane}=w_{lane}\,p_{\mathrm{legacy\ lane}}" /></div>
                <div class="math-line"><MathEquation tex="p_{turnover}=1-(1-p_{passer})(1-p_{receiver})(1-p_{lane})" /></div>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>

    <!-- Template Tab -->
    <div v-if="activeTab === 'template'" class="tab-content eval-tab template-tab">
      <div class="template-library-shell">
        <div class="template-library-toolbar">
          <input
            ref="templateLibraryFileInput"
            type="file"
            accept=".json,.yaml,.yml,application/json,text/yaml,text/x-yaml"
            class="template-file-input-hidden"
            @change="handleTemplateLibraryFileChosen"
          />
          <div class="eval-row template-library-path-row">
            <label>
              Save path
              <span
                class="template-help"
                data-tooltip="Optional repo/backend file path used by 'Load from path' and 'Save file'. Use 'Choose file' when you just want to import a local YAML or JSON file through the browser."
              >?</span>
            </label>
            <input
              v-model="templateLibraryPathInput"
              class="template-path-input"
              type="text"
              placeholder="configs/start_templates_v1.yaml"
              title="Repo/backend file path used for direct load/save."
            />
            <button
              class="ghost-btn"
              @click="triggerTemplateLibraryChooser"
              :disabled="templateLibraryRequestPending"
              title="Import a local YAML or JSON template file through the browser. This does not save back to that original file."
            >
              {{ templateLibraryRequestPending ? 'Loading…' : 'Import file' }}
            </button>
            <button
              class="ghost-btn"
              @click="handleLoadTemplateLibraryFile"
              :disabled="templateLibraryRequestPending || !templateLibraryPathInput"
              title="Load the library from the repo/backend file path shown in Save path."
            >
              {{ templateLibraryRequestPending ? 'Loading…' : 'Load from path' }}
            </button>
            <button
              class="ghost-btn"
              @click="handleSaveTemplateLibraryChooser"
              :disabled="templateLibraryRequestPending"
              title="Open a save dialog and write the current draft to a location you choose. In browsers without save-dialog support, this falls back to a normal download."
            >
              Save file
            </button>
            <button
              class="ghost-btn"
              @click="handleSaveTemplateLibraryFile"
              :disabled="templateLibraryRequestPending"
              title="Write the current draft to the repo/backend file path shown in Save path."
            >
              {{ templateLibraryRequestPending ? 'Saving…' : 'Save to path' }}
            </button>
            <button
              class="ghost-btn"
              @click="handlePushTemplateLibraryDraft"
              :disabled="templateLibraryRequestPending || !templateLibraryDirty"
              title="Replace the active in-session template library used by the current UI session with this draft."
            >
              Push to session
            </button>
            <button
              class="ghost-btn"
              @click="handleReloadTemplateLibraryDraft"
              :disabled="templateLibraryRequestPending"
              title="Discard local draft changes and reload the current in-session template library."
            >
              Reload session
            </button>
          </div>
          <div class="template-library-meta">
            <span class="status-note">
              Source:
              <strong>{{ templateLibrarySourceLabel }}</strong>
            </span>
            <span class="status-note">
              Templates:
              <strong>{{ templateLibraryDraft.templates?.length || 0 }}</strong>
            </span>
            <span v-if="templateLibrarySessionPath && templateLibrarySource !== 'file_upload'" class="status-note">
              Active path:
              <strong>{{ templateLibrarySessionPath }}</strong>
            </span>
            <span v-if="templateLibraryImportedFilename" class="status-note">
              Imported file:
              <strong>{{ templateLibraryImportedFilename }}</strong>
            </span>
            <span v-if="templateLibraryDirty" class="status-note template-library-dirty">
              Local draft has unsaved changes.
            </span>
          </div>
          <div class="status-note">
            `Import file` loads a browser-selected file into the session only. `Save file` opens a browser save dialog. `Save to path` writes to the backend path shown in `Save path`.
          </div>
          <div v-if="templateLibraryStatus" class="status-note">
            {{ templateLibraryStatus }}
          </div>
          <div v-if="templateLibraryError" class="policy-status error">
            {{ templateLibraryError }}
          </div>
        </div>

        <div class="template-library-picker-card">
          <div class="eval-row">
            <label>
              Selected template
              <span
                class="template-help"
                data-tooltip="The template currently being edited. Selecting a different template loads its anchors, ball handler, jitter, and roles into the board authoring view."
              >?</span>
            </label>
            <select
              v-model="selectedEditableTemplateId"
              :disabled="!editableTemplateOptions.length"
              title="Select which template in the library you want to edit."
            >
              <option v-if="!editableTemplateOptions.length" disabled value="">
                No templates loaded
              </option>
              <option
                v-for="opt in editableTemplateOptions"
                :key="`editable-template-${opt.value}`"
                :value="opt.value"
              >
                {{ opt.label }}
              </option>
            </select>
            <button
              class="ghost-btn"
              @click="addTemplateFromCurrentBoard"
              title="Create a new template using the current board positions and current template editor settings."
            >
              Add from board
            </button>
            <button
              class="ghost-btn"
              @click="duplicateSelectedTemplate"
              :disabled="!selectedEditableTemplate"
              title="Copy the selected template to a new template id."
            >
              Duplicate
            </button>
            <button
              class="ghost-btn template-danger-btn"
              @click="deleteSelectedTemplate"
              :disabled="!selectedEditableTemplate"
              title="Delete the selected template from the draft library."
            >
              Delete
            </button>
            <button
              class="ghost-btn"
              @click="copyTemplateLibraryJson"
              title="Copy the entire current draft library as JSON."
            >
              Copy library JSON
            </button>
            <span v-if="templateCopyStatus" class="status-note">{{ templateCopyStatus }}</span>
          </div>
          <div
            v-if="editableTemplateThumbnailModels.length"
            class="start-template-thumbnail-grid template-editor-thumbnail-grid"
          >
            <button
              v-for="thumb in editableTemplateThumbnailModels"
              :key="`editable-template-thumb-${thumb.id}`"
              type="button"
              class="start-template-thumbnail-btn"
              :class="{ active: selectedEditableTemplateId === thumb.id }"
              :title="`Edit ${thumb.label}`"
              @click="selectedEditableTemplateId = thumb.id"
            >
              <svg
                class="start-template-thumbnail-svg"
                :viewBox="`0 0 ${thumb.model.viewBox.width} ${thumb.model.viewBox.height}`"
                aria-hidden="true"
              >
                <rect
                  class="start-template-preview-board"
                  :x="thumb.model.court.x"
                  :y="thumb.model.court.y"
                  :width="thumb.model.court.width"
                  :height="thumb.model.court.height"
                  rx="4"
                />
                <line
                  class="start-template-preview-line"
                  :x1="thumb.model.court.backboardX"
                  :y1="thumb.model.court.laneY"
                  :x2="thumb.model.court.backboardX"
                  :y2="thumb.model.court.laneY + thumb.model.court.laneHeight"
                />
                <circle
                  class="start-template-preview-line"
                  :cx="thumb.model.court.hoopX"
                  :cy="thumb.model.court.hoopY"
                  :r="thumb.model.court.hoopRadius"
                />
                <rect
                  class="start-template-preview-line"
                  :x="thumb.model.court.laneX"
                  :y="thumb.model.court.laneY"
                  :width="thumb.model.court.laneWidth"
                  :height="thumb.model.court.laneHeight"
                />
                <path
                  class="start-template-preview-line"
                  :d="`M ${thumb.model.court.arcLineX} ${thumb.model.court.arcTopY}
                       A ${thumb.model.court.arcRadius} ${thumb.model.court.arcRadius} 0 0 1 ${thumb.model.court.arcLineX} ${thumb.model.court.arcBottomY}`"
                />
                <text
                  v-for="entry in thumb.model.entries"
                  :key="`editable-thumb-${thumb.id}-${entry.key}`"
                  :x="entry.x"
                  :y="entry.y"
                  text-anchor="middle"
                  dominant-baseline="middle"
                  :class="['start-template-preview-marker', 'thumbnail-marker', `team-${entry.team}`]"
                >
                  {{ entry.marker }}
                </text>
              </svg>
              <span class="start-template-thumbnail-label">{{ thumb.label }}</span>
            </button>
          </div>
        </div>

        <div v-if="selectedEditableTemplate" class="template-editor-shell">
          <div class="eval-row">
            <label>
              Template id
              <span
                class="template-help"
                data-tooltip="Stable identifier for this template. This is what training, eval, UI controls, and MLflow artifacts use to reference the template."
              >?</span>
            </label>
            <input
              type="text"
              :value="templateConfigSafe.templateId"
              @input="setTemplateId($event.target.value)"
              placeholder="wing_entry_help"
              title="Stable template identifier used everywhere else in the app."
            />
            <span class="status-note">Board drags update the selected draft template directly in this tab.</span>
          </div>

          <div class="eval-row">
            <label>
              Weight
              <span
                class="template-help"
                data-tooltip="Relative sampling weight when this library is used during training resets. Higher weight means this template is sampled more often."
              >?</span>
            </label>
            <input
              type="number"
              min="0.01"
              step="0.01"
              :value="templateConfigSafe.weight"
              @input="emitTemplateConfigUpdate({ weight: Math.max(0.01, Number($event.target.value) || 1.0) })"
              title="Relative reset sampling weight for this template."
            />
            <label class="inline-label">
              <input
                type="checkbox"
                :checked="templateConfigSafe.mirrorable"
                @change="emitTemplateConfigUpdate({ mirrorable: $event.target.checked })"
                title="Allow training/UI to mirror this template left-right."
              />
              Mirrorable
              <span
                class="template-help"
                data-tooltip="If enabled, the template can be mirrored left-right. This only permits mirroring; it does not force it."
              >?</span>
            </label>
            <label>
              Shot clock
              <span
                class="template-help"
                data-tooltip="Optional shot clock value applied when the template resolves. Useful when a template is supposed to represent a later-clock situation."
              >?</span>
            </label>
            <input
              type="number"
              min="1"
              step="1"
              :value="templateConfigSafe.shotClock"
              @input="emitTemplateConfigUpdate({ shotClock: Math.max(1, Number($event.target.value) || 24) })"
              title="Shot clock assigned when this template resolves."
            />
          </div>

          <div class="eval-row">
            <label>
              Ball starts with
              <span
                class="template-help"
                data-tooltip="Which offense player row gets the has_ball marker in this concrete authoring view. Training still randomizes same-team assignment when the template resolves."
              >?</span>
            </label>
            <select
              :value="templateConfigSafe.ballHolder ?? ''"
              @change="setTemplateBallHolder($event.target.value ? Number($event.target.value) : null)"
              title="Concrete authoring-time ball holder for this template."
            >
              <option v-if="!templateBallStartOptions.length" disabled value="">No offense players</option>
              <option v-for="pid in templateBallStartOptions" :key="`template-ball-${pid}`" :value="pid">Player {{ pid }}</option>
            </select>
            <button
              class="ghost-btn"
              @click="seedTemplateConfigFromGameState()"
              title="Overwrite the selected template’s anchors with the current board state."
            >
              Use current board positions
            </button>
          </div>

          <div class="eval-skills template-player-grid">
            <div class="skills-header template-grid-header">
              <span title="Concrete board player row used in the editor.">Player</span>
              <span title="Whether this row belongs to offense or defense.">Team</span>
              <span title="Template entry index within that team.">Entry</span>
              <span title="Anchor hex [q, r] for this entry. You can drag on the board or edit the numbers directly.">Anchor</span>
              <span title="Per-entry jitter radius before the library-wide jitter scale is applied.">Jitter</span>
              <span title="Optional semantic tag for later analysis or UI display.">Role</span>
            </div>
            <div class="skills-row template-grid-row" v-for="row in templatePlayerRows" :key="`template-player-${row.playerId}`">
              <span class="skills-player">P{{ row.playerId }}</span>
              <span>{{ row.teamLabel }}</span>
              <span>{{ row.entryIndex }}</span>
              <div class="template-anchor-inputs">
                <input
                  type="number"
                  step="1"
                  :value="row.q"
                  @input="updateTemplatePlayerAnchor(row.playerId, 0, $event.target.value)"
                  title="Anchor q coordinate."
                />
                <input
                  type="number"
                  step="1"
                  :value="row.r"
                  @input="updateTemplatePlayerAnchor(row.playerId, 1, $event.target.value)"
                  title="Anchor r coordinate."
                />
              </div>
              <input
                type="number"
                min="0"
                step="1"
                :value="row.jitter"
                @input="updateTemplatePlayerJitter(row.playerId, $event.target.value)"
                title="Per-entry jitter radius."
              />
              <input
                type="text"
                :value="row.role"
                @input="updateTemplatePlayerRole(row.playerId, $event.target.value)"
                :placeholder="row.teamLabel === 'Offense' && row.playerId === templateConfigSafe.ballHolder ? 'ball_handler' : 'role'"
                title="Optional semantic role label."
              />
            </div>
          </div>

          <div class="eval-row template-export-actions">
            <button
              class="ghost-btn"
              @click="copyTemplateExport('yaml')"
              title="Copy only the selected template entry as YAML."
            >
              Copy YAML
            </button>
            <button
              class="ghost-btn"
              @click="copyTemplateExport('json')"
              title="Copy only the selected template entry as JSON."
            >
              Copy JSON
            </button>
          </div>

          <div class="eval-custom template-export-grid">
            <div class="template-export-card">
              <h5 title="Selected template only, formatted as YAML.">YAML Template Entry</h5>
              <textarea class="template-export-textarea" readonly :value="templateYamlExport"></textarea>
            </div>
            <div class="template-export-card">
              <h5 title="Selected template only, formatted as JSON.">JSON Template Entry</h5>
              <textarea class="template-export-textarea" readonly :value="templateJsonExport"></textarea>
            </div>
            <div class="template-export-card">
              <h5 title="Entire current draft library, formatted as JSON.">JSON Library Draft</h5>
              <textarea class="template-export-textarea" readonly :value="templateLibraryJsonExport"></textarea>
            </div>
          </div>
        </div>

        <div v-else class="no-data">
          Load a template library or add a new template from the current board.
        </div>
      </div>
    </div>

    <!-- Eval Tab -->
    <div v-if="activeTab === 'eval'" class="tab-content eval-tab">
      <div
        v-if="props.isEvaluating"
        class="eval-running-notice"
        role="status"
        aria-live="assertive"
      >
        <span class="eval-running-spinner" aria-hidden="true"></span>
        <div>
          <strong>Evaluation started</strong>
          <span>
            Running {{ evalProgressSafe.completed }}/{{ evalProgressSafe.total || evalEpisodesInput }} episodes
            <template v-if="evalProgressSafe.total > 0"> ({{ evalProgressPercent }})</template>
          </span>
        </div>
      </div>

      <div class="eval-row">
        <label class="inline-label">
          <input type="radio" value="default" :checked="!evalModeIsCustom" @change="handleEvalModeChange('default')" />
          Default (current behavior)
        </label>
        <label class="inline-label">
          <input type="radio" value="custom" :checked="evalModeIsCustom" @change="handleEvalModeChange('custom')" />
          Custom pinned setup
        </label>
      </div>

      <div class="eval-row">
        <label>Episodes</label>
        <input
          type="number"
          min="1"
          max="1000000"
          :value="evalEpisodesInput"
          @input="updateEvalEpisodes($event.target.value)"
          :disabled="props.isEvaluating"
        />
        <button
          class="eval-run-btn"
          @click="handleEvalRunClick"
          :disabled="props.isEvaluating || !props.gameState"
        >
          {{ props.isEvaluating ? 'Evaluating…' : 'Run Eval' }}
        </button>
        <div v-if="props.isEvaluating" class="eval-progress-wrap">
          <div class="eval-progress-bar" :aria-valuenow="evalProgressSafe.completed" :aria-valuemin="0" :aria-valuemax="Math.max(1, evalProgressSafe.total)" role="progressbar">
            <div
              class="eval-progress-fill"
              :class="{ indeterminate: evalProgressSafe.total <= 0 }"
              :style="evalProgressSafe.total > 0 ? { width: evalProgressPercent } : null"
            ></div>
          </div>
          <span class="eval-status">
            {{ evalProgressSafe.completed }}/{{ evalProgressSafe.total || evalEpisodesInput }}
            episodes
            <span v-if="evalProgressSafe.total > 0">({{ evalProgressPercent }})</span>
          </span>
        </div>
      </div>

      <div class="eval-row">
        <label class="inline-label">
          <input
            type="checkbox"
            :checked="evalConfigSafe.randomizeOffensePermutation"
            :disabled="props.isEvaluating || evalConfigSafe.playerSkillsPinned"
            @change="setEvalRandomizePermutation($event.target.checked)"
          />
          Randomize offense player slots each episode (shuffle positions)
        </label>
      </div>

      <div class="eval-row">
        <label class="inline-label">
          <input
            type="checkbox"
            :checked="evalConfigSafe.actionModeMatrix"
            :disabled="props.isEvaluating"
            @change="emitEvalConfigUpdate({ actionModeMatrix: $event.target.checked })"
          />
          Run four-way {{ teamNames.player }}/{{ teamNames.ai }} action-mode matrix
        </label>
        <span class="status-note">
          Runs the selected episode count in each of four same-seed argmax/sampled matchups.
        </span>
      </div>

      <div class="eval-row">
        <label>Rebound skill sampling</label>
        <select
          :value="evalConfigSafe.reboundSkillSampling?.mode || 'model'"
          :disabled="props.isEvaluating"
          @change="setEvalReboundSkillSamplingMode($event.target.value)"
        >
          <option value="model">Model/default per reset</option>
          <option value="constrained_gaussian">Constrained Gaussian per reset</option>
        </select>
        <span class="status-note">
          Pinned custom rebound skills override this setting.
        </span>
      </div>

      <div v-if="(evalConfigSafe.reboundSkillSampling?.mode || 'model') === 'constrained_gaussian'" class="eval-skills">
        <div class="rebound-sampler" data-tooltip="Native eval samples fresh iid Gaussian rebound skills on each reset until sum(offense)-sum(defense) lands in this edge bucket.">
          <div class="rebound-sampler-title">Per-reset constrained Gaussian</div>
          <label>
            <span>Std</span>
            <input type="number" min="0" step="0.05" :value="reboundSkillSampler.std" @input="updateReboundSkillSampler('std', $event.target.value)" />
          </label>
          <label>
            <span>Target edge</span>
            <input type="number" step="0.1" :value="reboundSkillSampler.targetEdge" @input="updateReboundSkillSampler('targetEdge', $event.target.value)" />
          </label>
          <label>
            <span>Tolerance</span>
            <input type="number" min="0" step="0.05" :value="reboundSkillSampler.tolerance" @input="updateReboundSkillSampler('tolerance', $event.target.value)" />
          </label>
          <label>
            <span>Max tries</span>
            <input type="number" min="1" step="100" :value="reboundSkillSampler.maxAttempts" @input="updateReboundSkillSampler('maxAttempts', $event.target.value)" />
          </label>
        </div>
      </div>

      <div class="eval-row">
        <label>Intent selection</label>
        <select
          :value="evalConfigSafe.intentSelectionMode"
          :disabled="props.isEvaluating || !selectorEnabled"
          @change="setEvalIntentSelectionMode($event.target.value)"
        >
          <option value="learned_sample">Learned sample</option>
          <option value="best_intent">Best intent (argmax)</option>
          <option value="uniform_random">Uniform random</option>
        </select>
        <span v-if="!selectorEnabled" class="status-note">
          Selector is not enabled for this checkpoint.
        </span>
      </div>

      <div class="eval-row">
        <label>Start templates</label>
        <select
          :value="evalConfigSafe.startTemplateMode"
          :disabled="props.isEvaluating"
          @change="setEvalStartTemplateMode($event.target.value)"
        >
          <option value="checkpoint">Checkpoint/default behavior</option>
          <option value="enabled" :disabled="!hasLoadedStartTemplates">Use loaded template library</option>
          <option value="disabled">Disable templates for eval</option>
        </select>
        <span v-if="hasLoadedStartTemplates" class="status-note">
          {{ startTemplateOptions.length }} templates loaded from {{ templateLibrarySourceLabel }}.
        </span>
        <span v-else class="status-note">
          No template library loaded.
        </span>
      </div>

      <div v-if="evalConfigSafe.startTemplateMode === 'checkpoint'" class="eval-row">
        <label>Effective template settings</label>
        <span class="status-note">
          enabled: {{ evalCheckpointTemplateSettings.enabled ? 'Yes' : 'No' }}
          · prob: {{ formatEvalTemplateNumber(evalCheckpointTemplateSettings.prob, 2) }}
          · jitter: {{ formatEvalTemplateNumber(evalCheckpointTemplateSettings.jitter, 2) }}
          · mirror: {{ formatEvalTemplateNumber(evalCheckpointTemplateSettings.mirror, 2) }}
        </span>
      </div>
      <div v-if="evalConfigSafe.startTemplateMode === 'checkpoint' && evalCheckpointTemplateSettings.source !== 'N/A'" class="eval-row">
        <label>Template source</label>
        <span class="status-note path-note">{{ evalCheckpointTemplateSettings.source }}</span>
      </div>
      <div v-else-if="evalConfigSafe.startTemplateMode === 'disabled'" class="eval-row">
        <label>Effective template settings</label>
        <span class="status-note">Templates forced off for this eval run.</span>
      </div>

      <div v-if="evalConfigSafe.startTemplateMode === 'enabled'" class="eval-row">
        <label>Template eval params</label>
        <label class="inline-label compact-field">
          prob
          <span
            class="template-help"
            data-tooltip="Probability that each eval episode starts from a sampled template. 1.0 means every episode uses the loaded template library; 0.0 falls back to the normal spawn generator."
            title="Probability that each eval episode starts from a sampled template."
            aria-label="Template probability help"
            tabindex="0"
          >?</span>
          <input
            type="number"
            min="0"
            max="1"
            step="0.05"
            :value="evalConfigSafe.startTemplateProb"
            :disabled="props.isEvaluating"
            @input="setEvalStartTemplateNumber('startTemplateProb', $event.target.value, { min: 0, max: 1 })"
          />
        </label>
        <label class="inline-label compact-field">
          jitter
          <span
            class="template-help"
            data-tooltip="Global multiplier for each template anchor's jitter radius. 0 keeps exact template positions; higher values randomize positions around each anchor."
            title="Global multiplier for template position jitter."
            aria-label="Template jitter help"
            tabindex="0"
          >?</span>
          <input
            type="number"
            min="0"
            step="0.1"
            :value="evalConfigSafe.startTemplateJitterScale"
            :disabled="props.isEvaluating"
            @input="setEvalStartTemplateNumber('startTemplateJitterScale', $event.target.value, { min: 0, max: 10 })"
          />
        </label>
        <label class="inline-label compact-field">
          mirror
          <span
            class="template-help"
            data-tooltip="Probability of left-right mirroring for mirrorable templates. 0 never mirrors; 1 always mirrors when the selected template permits mirroring."
            title="Probability of mirroring mirrorable templates."
            aria-label="Template mirror help"
            tabindex="0"
          >?</span>
          <input
            type="number"
            min="0"
            max="1"
            step="0.05"
            :value="evalConfigSafe.startTemplateMirrorProb"
            :disabled="props.isEvaluating"
            @input="setEvalStartTemplateNumber('startTemplateMirrorProb', $event.target.value, { min: 0, max: 1 })"
          />
        </label>
      </div>

      <div v-if="evalModeIsCustom" class="eval-custom">
        <div class="eval-row">
          <label class="inline-label">
            <input type="checkbox" :checked="evalPlacementEditing" @change="toggleEvalPlacement($event.target.checked)" />
            Edit starting positions on board
          </label>
          <button class="ghost-btn" @click="seedEvalConfigFromGameState(false)" :disabled="!evalPlacementEditing">
            Use current board positions
          </button>
          <span v-if="!evalPlacementEditing" class="status-note">
            Spawn and ball handler randomize each episode
          </span>
        </div>

        <div class="eval-row">
          <label>Ball starts with</label>
          <select
            :value="evalConfigSafe.ballHolder ?? ''"
            :disabled="!evalPlacementEditing"
            @change="setEvalBallHolder($event.target.value ? Number($event.target.value) : null)"
          >
            <option v-if="!ballStartOptions.length" disabled value="">No offense players</option>
            <option v-for="pid in ballStartOptions" :key="`ball-${pid}`" :value="pid">Player {{ pid }}</option>
          </select>
        </div>

        <div class="eval-row eval-roster-actions">
          <label class="inline-label">
            <input
              type="checkbox"
              :checked="evalConfigSafe.playerSkillsPinned"
              :disabled="props.isEvaluating"
              @change="setEvalPlayerSkillsPinned($event.target.checked)"
            />
            Freeze all {{ evalRosterPlayerIds.length }} player profiles for the entire evaluation
          </label>
          <button class="ghost-btn" :disabled="props.isEvaluating" @click="copyCurrentEvalRoster">
            Use current roster
          </button>
          <button
            class="ghost-btn"
            :disabled="props.isEvaluating || evalRosterSampling"
            @click="generateEvalRoster"
          >
            {{ evalRosterSampling ? 'Sampling…' : 'Generate random roster' }}
          </button>
        </div>
        <div v-if="evalRosterStatus" class="rebound-sampler-status">{{ evalRosterStatus }}</div>
        <div v-if="evalRosterError" class="rebound-sampler-error">{{ evalRosterError }}</div>

        <div v-if="evalConfigSafe.playerSkillsPinned" class="eval-player-roster-wrap">
          <div class="status-note eval-roster-note">
            One profile per stable jersey. Editing any value makes this a manual roster; every episode reuses these exact values.
          </div>
          <div class="eval-player-roster-scroll">
            <table class="eval-player-roster-table">
              <thead>
                <tr>
                  <th>Team</th>
                  <th>Player</th>
                  <th title="Layup make probability">Layup %</th>
                  <th title="Three-point make probability">3PT %</th>
                  <th title="Dunk make probability">Dunk %</th>
                  <th title="Rebounding skill">Rebound</th>
                  <th title="Turnover-pressure skill">Pressure</th>
                  <th title="Shot-contest skill">Contest</th>
                  <th title="Steal/interception skill">Steal</th>
                  <th title="Ball-handling skill">Handle</th>
                  <th title="Passing accuracy skill">Pass</th>
                  <th>Rim protection</th>
                  <th>Contested shooting</th>
                </tr>
              </thead>
              <tbody>
                <tr v-for="row in evalPlayerSkillRows" :key="`eval-player-profile-${row.playerId}`">
                  <td>{{ row.team }}</td>
                  <td>#{{ row.playerId }}</td>
                  <td><input type="number" min="1" max="99" step="0.1" :value="row.layup" @input="updateEvalPlayerSkill(row.playerId, 'layup', $event.target.value)" /></td>
                  <td><input type="number" min="1" max="99" step="0.1" :value="row.threePt" @input="updateEvalPlayerSkill(row.playerId, 'three_pt', $event.target.value)" /></td>
                  <td><input type="number" min="1" max="99" step="0.1" :value="row.dunk" @input="updateEvalPlayerSkill(row.playerId, 'dunk', $event.target.value)" /></td>
                  <td><input type="number" step="0.05" :value="row.rebound" @input="updateEvalPlayerSkill(row.playerId, 'rebound', $event.target.value)" /></td>
                  <td><input type="number" step="0.05" :value="row.pressure" @input="updateEvalPlayerSkill(row.playerId, 'pressure', $event.target.value)" /></td>
                  <td><input type="number" step="0.05" :value="row.shotContest" @input="updateEvalPlayerSkill(row.playerId, 'shot_contest', $event.target.value)" /></td>
                  <td><input type="number" step="0.05" :value="row.steal" @input="updateEvalPlayerSkill(row.playerId, 'steal', $event.target.value)" /></td>
                  <td><input type="number" step="0.05" :value="row.ballHandling" @input="updateEvalPlayerSkill(row.playerId, 'ball_handling', $event.target.value)" /></td>
                  <td><input type="number" step="0.05" :value="row.passing" @input="updateEvalPlayerSkill(row.playerId, 'passing', $event.target.value)" /></td>
                  <td><input type="number" step="0.05" :value="row.rimProtection" @input="updateEvalPlayerSkill(row.playerId, 'rim_protection', $event.target.value)" /></td>
                  <td><input type="number" step="0.05" :value="row.contestedShooting" @input="updateEvalPlayerSkill(row.playerId, 'contested_shooting', $event.target.value)" /></td>
                </tr>
              </tbody>
            </table>
          </div>
        </div>

        <div v-if="!evalConfigSafe.playerSkillsPinned" class="eval-row">
          <label>Shooting skills</label>
          <div class="radio-row">
            <label class="inline-label">
              <input type="radio" value="random" :checked="evalConfigSafe.shootingMode === 'random'" @change="setEvalShootingMode('random')" />
              Random each episode
            </label>
            <label class="inline-label">
              <input type="radio" value="fixed" :checked="evalConfigSafe.shootingMode === 'fixed'" @change="setEvalShootingMode('fixed')" />
              Fixed overrides
            </label>
          </div>
        </div>

        <div v-if="!evalConfigSafe.playerSkillsPinned && evalConfigSafe.shootingMode === 'fixed'" class="eval-skills">
          <div class="skills-header">
            <span>Player</span>
            <span>Layup %</span>
            <span>3PT %</span>
            <span>Dunk %</span>
          </div>
          <div class="skills-row" v-for="(row, idx) in evalOffenseSkillRows" :key="`eval-skill-${row.playerId}`">
            <span class="skills-player">Player {{ row.playerId }}</span>
            <input type="number" min="1" max="99" step="0.1" :value="row.layup" @input="updateEvalSkill(idx, 'layup', $event.target.value)" />
            <input type="number" min="1" max="99" step="0.1" :value="row.threePt" @input="updateEvalSkill(idx, 'three_pt', $event.target.value)" />
            <input type="number" min="1" max="99" step="0.1" :value="row.dunk" @input="updateEvalSkill(idx, 'dunk', $event.target.value)" />
          </div>
          <div class="skills-actions">
            <button class="ghost-btn" @click="seedEvalConfigFromGameState(true)">
              Copy sampled skills
            </button>
          </div>
        </div>

        <div v-if="!evalConfigSafe.playerSkillsPinned" class="eval-row">
          <label class="inline-label">
            <input type="checkbox" :checked="evalConfigSafe.showReboundSkillsOnBoard" @change="setEvalShowReboundSkillsOnBoard($event.target.checked)" />
            Show rebound skill badges on board
          </label>
        </div>

        <div v-if="!evalConfigSafe.playerSkillsPinned" class="eval-skills">
          <div class="rebound-sampler" data-tooltip="Draw iid Gaussian rebound skills until the lineup skill edge sum(offense)-sum(defense) lands in the requested bucket. This pins eval rebound skills and does not change training/reset sampling.">
            <div class="rebound-sampler-title">Constrained Gaussian sampler</div>
            <label>
              <span>Std</span>
              <input type="number" min="0" step="0.05" :value="reboundSkillSampler.std" @input="updateReboundSkillSampler('std', $event.target.value)" />
            </label>
            <label>
              <span>Target edge</span>
              <input type="number" step="0.1" :value="reboundSkillSampler.targetEdge" @input="updateReboundSkillSampler('targetEdge', $event.target.value)" />
            </label>
            <label>
              <span>Tolerance</span>
              <input type="number" min="0" step="0.05" :value="reboundSkillSampler.tolerance" @input="updateReboundSkillSampler('tolerance', $event.target.value)" />
            </label>
            <label>
              <span>Max tries</span>
              <input type="number" min="1" step="100" :value="reboundSkillSampler.maxAttempts" @input="updateReboundSkillSampler('maxAttempts', $event.target.value)" />
            </label>
            <button class="ghost-btn" @click="sampleEvalReboundSkillsByTeamEdge">
              Sample bucket
            </button>
          </div>
          <div class="rebound-sampler-status" v-if="reboundSkillSamplerStatus">{{ reboundSkillSamplerStatus }}</div>
          <div class="rebound-sampler-error" v-if="reboundSkillSamplerError">{{ reboundSkillSamplerError }}</div>
          <div class="skills-header rebound-skills-header">
            <span>Player</span>
            <span>Team</span>
            <span>REB skill</span>
          </div>
          <div class="skills-row rebound-skills-row" v-for="(row, idx) in evalReboundSkillRows" :key="`eval-rebound-skill-${row.playerId}`">
            <span class="skills-player">Player {{ row.playerId }}</span>
            <span class="skills-player">{{ row.team }}</span>
            <input type="number" step="0.1" :value="row.skill" @input="updateEvalReboundSkill(idx, $event.target.value)" />
          </div>
          <div class="skills-actions">
            <button class="ghost-btn" @click="copySampledReboundSkillsFromGameState">
              Copy sampled rebound skills
            </button>
          </div>
        </div>
      </div>
    </div>

    <!-- Skill Ratings Tab -->
    <div v-if="activeTab === 'skill_ratings'" class="tab-content skill-ratings-tab">
      <SkillRatingsWorkbench
        :game-state="props.gameState"
        :player-display-names="props.playerDisplayNames"
        :player-deterministic="props.deterministic"
        :opponent-deterministic="props.opponentDeterministic"
        :checkpoint-path="jaxModelMetadata?.checkpoint_path || jaxModelMetadata?.unified_checkpoint_path || ''"
        :checkpoint-update="jaxModelMetadata?.update_index"
        :model-backend="props.gameState?.model_backend || ''"
      />
    </div>

    <!-- Environment Tab -->
    <div v-if="activeTab === 'environment'" class="tab-content">
      <div class="parameters-section">
        <h4>Environment Parameters</h4>
        <div v-if="!props.gameState" class="no-data">
          No game loaded
        </div>
        <div v-else>
        <div class="parameters-grid">
          <div v-if="isJaxModel" class="param-category">
            <h5>Model Runtime</h5>
            <div
              v-for="row in jaxRuntimeRows"
              :key="`jax-runtime-${row.label}`"
              class="param-item"
              :data-tooltip="row.tooltip"
            >
              <span class="param-name">{{ row.label }}:</span>
              <span class="param-value">{{ row.value }}</span>
            </div>
          </div>
          <div v-if="isJaxModel && reboundingRows.length" class="param-category">
            <h5>Rebounding</h5>
            <div
              v-for="row in reboundingRows"
              :key="`rebounding-${row.label}`"
              class="param-item"
              :data-tooltip="row.tooltip"
            >
              <span class="param-name">{{ row.label }}:</span>
              <select
                v-if="row.inputType === 'select'"
                class="env-param-input"
                :value="pressureParamsInput[row.inputKey]"
                :disabled="pressureParamsUpdating"
                @change="pressureParamsInput[row.inputKey] = $event.target.value"
              >
                <option
                  v-for="option in row.options || []"
                  :key="`${row.inputKey}-${option.value}`"
                  :value="option.value"
                >
                  {{ option.label }}
                </option>
              </select>
              <input
                v-else-if="row.inputKey"
                class="env-param-input"
                type="number"
                :min="row.inputMin"
                :step="row.inputStep"
                :value="pressureParamsInput[row.inputKey]"
                :disabled="pressureParamsUpdating"
                @input="pressureParamsInput[row.inputKey] = Number($event.target.value)"
              />
              <span v-else class="param-value">{{ row.value }}</span>
            </div>
            <div class="offense-skill-actions">
              <button
                class="refresh-policies-btn"
                @click="resetReboundParametersToMlflowDefaults"
                :disabled="isPressureSectionUpdating('rebound')"
                title="Reset rebound winner parameters to MLflow defaults for this run"
              >
                Reset
              </button>
              <button
                class="refresh-policies-btn"
                @click="applyReboundParameterOverrides"
                :disabled="isPressureSectionUpdating('rebound')"
              >
                {{ isPressureSectionUpdating('rebound') ? 'Saving...' : 'Apply' }}
              </button>
            </div>
          </div>
          <div v-if="hasLoadedStartTemplates" class="param-category">
            <h5>Start Templates</h5>
            <div class="eval-row">
              <label>Template</label>
              <select v-model="selectedStartTemplateId">
                <option v-for="opt in startTemplateOptions" :key="`env-template-${opt.value}`" :value="opt.value">
                  {{ opt.label }}
                </option>
              </select>
            </div>
            <div class="eval-row">
              <label class="inline-label">
                <input type="checkbox" v-model="selectedStartTemplateMirrored" />
                Mirror L|R
              </label>
              <button
                class="ghost-btn"
                @click="handleApplyStartTemplateToBoard"
                :disabled="!selectedStartTemplateId"
              >
                Apply to board
              </button>
            </div>
            <div class="status-note">
              Apply a template here, then use Playbook with current state. For Eval custom setup, use the existing current-board copy flow in the Eval tab.
            </div>
            <div v-if="startTemplatePreviewModel" class="start-template-preview">
              <svg
                class="start-template-preview-svg"
                :viewBox="`0 0 ${startTemplatePreviewModel.viewBox.width} ${startTemplatePreviewModel.viewBox.height}`"
                role="img"
                :aria-label="`Schematic preview for ${startTemplatePreviewModel.templateId}${startTemplatePreviewModel.mirrored ? ', mirrored left-right' : ''}`"
              >
                <rect
                  class="start-template-preview-board"
                  :x="startTemplatePreviewModel.court.x"
                  :y="startTemplatePreviewModel.court.y"
                  :width="startTemplatePreviewModel.court.width"
                  :height="startTemplatePreviewModel.court.height"
                  rx="8"
                />
                <line
                  class="start-template-preview-line"
                  :x1="startTemplatePreviewModel.court.backboardX"
                  :y1="startTemplatePreviewModel.court.laneY"
                  :x2="startTemplatePreviewModel.court.backboardX"
                  :y2="startTemplatePreviewModel.court.laneY + startTemplatePreviewModel.court.laneHeight"
                />
                <circle
                  class="start-template-preview-line"
                  :cx="startTemplatePreviewModel.court.hoopX"
                  :cy="startTemplatePreviewModel.court.hoopY"
                  :r="startTemplatePreviewModel.court.hoopRadius"
                />
                <rect
                  class="start-template-preview-line"
                  :x="startTemplatePreviewModel.court.laneX"
                  :y="startTemplatePreviewModel.court.laneY"
                  :width="startTemplatePreviewModel.court.laneWidth"
                  :height="startTemplatePreviewModel.court.laneHeight"
                />
                <line
                  class="start-template-preview-line"
                  :x1="startTemplatePreviewModel.court.x"
                  :y1="startTemplatePreviewModel.court.arcTopY"
                  :x2="startTemplatePreviewModel.court.arcLineX"
                  :y2="startTemplatePreviewModel.court.arcTopY"
                />
                <line
                  class="start-template-preview-line"
                  :x1="startTemplatePreviewModel.court.x"
                  :y1="startTemplatePreviewModel.court.arcBottomY"
                  :x2="startTemplatePreviewModel.court.arcLineX"
                  :y2="startTemplatePreviewModel.court.arcBottomY"
                />
                <path
                  class="start-template-preview-line"
                  :d="`M ${startTemplatePreviewModel.court.arcLineX} ${startTemplatePreviewModel.court.arcTopY}
                       A ${startTemplatePreviewModel.court.arcRadius} ${startTemplatePreviewModel.court.arcRadius} 0 0 1 ${startTemplatePreviewModel.court.arcLineX} ${startTemplatePreviewModel.court.arcBottomY}`"
                />
                <text
                  v-for="entry in startTemplatePreviewModel.entries"
                  :key="entry.key"
                  :x="entry.x"
                  :y="entry.y"
                  :class="['start-template-preview-marker', `team-${entry.team}`]"
                  text-anchor="middle"
                  dominant-baseline="middle"
                >
                  {{ entry.marker }}
                </text>
              </svg>
              <div class="status-note">
                Anchor schematic only. Jitter is not shown.
              </div>
            </div>
            <div v-if="startTemplateActionStatus" class="status-note">
              {{ startTemplateActionStatus }}
            </div>
            <div v-if="startTemplateActionError" class="policy-status error">
              {{ startTemplateActionError }}
            </div>
          </div>
          <div class="param-category">
            <h5>Environment Settings</h5>
            <div class="param-item" data-tooltip="Number of players on each team (offense and defense)">
              <span class="param-name">Players per side:</span>
              <span class="param-value">{{ Math.floor((props.gameState.offense_ids?.length || 0)) }}</span>
            </div>
            <div class="param-item" data-tooltip="Width × Height of the hexagonal court grid in hex cells">
              <span class="param-name">Court dimensions:</span>
              <span class="param-value">{{ props.gameState.court_width }}×{{ props.gameState.court_height }}</span>
            </div>
            <div class="param-item" data-tooltip="The player currently in possession of the ball">
              <span class="param-name">Ball holder:</span>
              <span class="param-value">{{ props.gameState.ball_holder == null ? 'None' : formatPlayerIdentity(props.gameState.ball_holder) }}</span>
            </div>
            <div class="param-item" data-tooltip="Remaining steps before shot clock violation (turnover). Decrements each turn.">
              <span class="param-name">Shot clock:</span>
              <span class="param-value">{{ props.gameState.shot_clock }}</span>
            </div>
            <div v-if="isGameClockGame" class="param-item" data-tooltip="Actual time remaining in the recorded regulation or overtime period.">
              <span class="param-name">Game clock:</span>
              <span class="param-value">{{ props.gameState.game_clock_remaining ?? 'N/A' }} seconds</span>
            </div>
            <div v-if="isGameClockGame" class="param-item">
              <span class="param-name">Period:</span>
              <span class="param-value">{{ props.gameState.overtime_round > 0 ? `Overtime ${props.gameState.overtime_round}` : 'Regulation' }}</span>
            </div>
            <div class="param-item" data-tooltip="Minimum shot clock value when the game resets for a new possession">
              <span class="param-name">Min shot clock at reset:</span>
              <span class="param-value">{{ props.gameState.min_shot_clock ?? 'N/A' }}</span>
            </div>
            <div class="param-item" data-tooltip="Hex distance from basket that marks the three-point line. Shots from this distance or further are worth 3 points.">
              <span class="param-name">Three point distance:</span>
              <span class="param-value">{{ props.gameState.three_point_distance || 'N/A' }}</span>
            </div>
            <div class="param-item" data-tooltip="Shorter three-point distance used for corner areas of the court">
              <span class="param-name">Three point short distance:</span>
              <span class="param-value">{{ props.gameState.three_point_short_distance || 'N/A' }}</span>
            </div>
          </div>

          <div v-if="isMultiPossessionGame" class="param-category">
            <h5>{{ isGameClockGame ? 'Game Clock' : 'Multi-Possession Game' }}</h5>
            <div
              v-if="!isGameClockGame"
              class="param-item"
              data-tooltip="Total completed possessions across both teams. Applying a new value starts a fresh game with the currently selected policies."
            >
              <span class="param-name">Total possessions:</span>
              <input
                v-model.number="multiPossessionLimitInput"
                class="env-param-input"
                type="number"
                min="1"
                step="1"
                :disabled="multiPossessionRestarting"
              />
            </div>
            <p class="policy-mode-note">
              <template v-if="isGameClockGame">Regulation and overtime durations are fixed by the new-game setup.</template>
              <template v-else>Possession limit is per team.</template>
              Applying a restart setting below starts a fresh game.
            </p>
            <div
              class="param-item"
              data-tooltip="How play restarts after a made basket. Legacy checkpoints default to a baseline inbound."
            >
              <span class="param-name">Made-basket restart:</span>
              <select
                v-model="madeBasketRestartModeInput"
                class="env-param-input"
                :disabled="multiPossessionRestarting"
              >
                <option value="baseline_inbound">Baseline inbound</option>
                <option value="check">Top-of-key check</option>
                <option value="direct_handoff">Direct handoff</option>
              </select>
            </div>
            <div
              class="param-item"
              data-tooltip="Steps available for an offensive player to enter the protected check cell and collect the ball."
            >
              <span class="param-name">Check deadline:</span>
              <input
                v-model.number="checkDeadlineStepsInput"
                class="env-param-input"
                type="number"
                min="1"
                step="1"
                :disabled="multiPossessionRestarting || madeBasketRestartModeInput !== 'check'"
              />
            </div>
            <div
              class="param-item"
              data-tooltip="Movement-only steps before the check pickup clock begins. Both teams may move, but nobody may enter or collect the protected ball cell. Set to zero to disable setup."
            >
              <span class="param-name">Pre-check setup:</span>
              <input
                v-model.number="checkSetupStepsInput"
                class="env-param-input"
                type="number"
                min="0"
                step="1"
                :disabled="multiPossessionRestarting || madeBasketRestartModeInput !== 'check'"
              />
            </div>
            <div class="offense-skill-actions">
              <button
                class="refresh-policies-btn"
                :disabled="multiPossessionRestarting || multiPossessionLimitIsCurrent"
                @click="requestMultiPossessionLimitRestart"
              >
                {{ multiPossessionRestarting ? 'Restarting...' : 'Apply and restart game' }}
              </button>
            </div>
          </div>

          <div class="param-category">
            <h5>Policies</h5>
            <p v-if="isMultiPossessionGame" class="policy-mode-note">
              Each team uses its selected policy on both offense and defense. Leave the opponent mirrored, or choose another checkpoint.
            </p>
            <div class="param-item" data-tooltip="MLflow run ID used for currently loaded policies/state.">
              <span class="param-name">Run ID:</span>
              <span class="param-value">{{ props.gameState.run_id || 'N/A' }}</span>
            </div>
            <div class="param-item" data-tooltip="Stable nominal codename for the currently loaded model/run.">
              <span class="param-name">Model codename:</span>
              <span class="param-value">{{ props.gameState.model_codename || 'N/A' }}</span>
            </div>
            <div class="param-item policy-select-item" :data-tooltip="playerPolicyTooltip">
              <div class="policy-label">
                {{ playerPolicyLabel }}
              </div>
              <div class="policy-select-wrapper">
                <select
                  :value="userPolicySelection || ''"
                  @change="handlePolicySelection('user', $event)"
                  :disabled="policiesLoading || props.isPolicySwapping"
                >
                  <option v-if="availablePolicies.length === 0 && !userPolicySelection" disabled value="">
                    No policies available
                  </option>
                  <option
                    v-for="policy in availablePolicies"
                    :key="`player-policy-${policy}`"
                    :value="policy"
                  >
                    {{ policy }}
                  </option>
                  <option
                    v-if="userPolicySelection && !availablePolicies.includes(userPolicySelection)"
                    :value="userPolicySelection"
                  >
                    {{ userPolicySelection }} (current)
                  </option>
                </select>
              </div>
            </div>
            <div class="param-item policy-select-item" :data-tooltip="opponentPolicyTooltip">
              <div class="policy-label">
                {{ opponentPolicyLabel }}
              </div>
              <div class="policy-select-wrapper">
                <select
                  :value="opponentPolicySelection || ''"
                  @change="handlePolicySelection('opponent', $event)"
                  :disabled="policiesLoading || props.isPolicySwapping"
                >
                  <option value="">Mirror player policy</option>
                  <option
                    v-for="policy in availablePolicies"
                    :key="`opponent-policy-${policy}`"
                    :value="policy"
                  >
                    {{ policy }}
                  </option>
                  <option
                    v-if="opponentPolicySelection && opponentPolicySelection !== '' && !availablePolicies.includes(opponentPolicySelection)"
                    :value="opponentPolicySelection"
                  >
                    {{ opponentPolicySelection }} (current)
                  </option>
                </select>
              </div>
            </div>
            <div class="policy-actions">
              <button 
                type="button"
                class="refresh-policies-btn"
                @click.stop="$emit('refresh-policies')"
                :disabled="policiesLoading || props.isPolicySwapping"
                title="Refresh policy list from MLflow"
              >
                <span v-if="policiesLoading">⟳ Loading...</span>
                <span v-else>⟳ Refresh </span>
              </button>
              <button
                v-if="!isMultiPossessionGame"
                class="refresh-policies-btn"
                @click="$emit('swap-teams-requested')"
                :disabled="policiesLoading || props.isPolicySwapping || !props.gameState?.run_id"
                title="Reinitialize the current run with the opposite user-controlled team"
              >
                ↔ Swap Teams
              </button>
            </div>
            <div class="policy-status" v-if="policiesLoading">
              Loading policies…
            </div>
            <div class="policy-status error" v-else-if="policyLoadError">
              {{ policyLoadError }}
            </div>
          </div>

          <div class="param-category">
            <h5>Shot Parameters</h5>
            <div v-if="props.gameState.shot_params" class="param-group">
              <div class="param-item" data-tooltip="Mean (average) base probability for layup shots (distance 1-2 hexes from basket)">
                <span class="param-name">Layup &mu;:</span>
                <span class="param-value">{{ (props.gameState.shot_params.layup_pct * 100).toFixed(1) }}%</span>
              </div>
              <div class="param-item" data-tooltip="Standard deviation for sampling individual player layup skill. Higher = more variance between players.">
                <span class="param-name">Layup &sigma;:</span>
                <span class="param-value">{{ (props.gameState.shot_params.layup_std * 100).toFixed(1) }}%</span>
              </div>
              <div class="param-item" data-tooltip="Mean (average) base probability for three-point shots">
                <span class="param-name">Three-point &mu;:</span>
                <span class="param-value">{{ (props.gameState.shot_params.three_pt_pct * 100).toFixed(1) }}%</span>
              </div>
              <div class="param-item" data-tooltip="Absolute FG% penalty per extra hex beyond (three_point_distance + 1). Example: 5% = -0.05 per extra hex.">
                <span class="param-name">3PT extra decay / hex:</span>
                <span class="param-value">{{ ((props.gameState.shot_params.three_pt_extra_hex_decay ?? 0) * 100).toFixed(1) }}%</span>
              </div>
              <div class="param-item" data-tooltip="Standard deviation for sampling individual player three-point skill. Higher = more variance between players.">
                <span class="param-name">Three-point &sigma;:</span>
                <span class="param-value">{{ (props.gameState.shot_params.three_pt_std * 100).toFixed(1) }}%</span>
              </div>
              <div class="param-item" data-tooltip="Mean (average) base probability for dunk shots (distance 0 from basket)">
                <span class="param-name">Dunk &mu;:</span>
                <span class="param-value">{{ (props.gameState.shot_params.dunk_pct * 100).toFixed(1) }}%</span>
              </div>
              <div class="param-item" data-tooltip="Standard deviation for sampling individual player dunk skill. Higher = more variance between players.">
                <span class="param-name">Dunk &sigma;</span>
                <span class="param-value">{{ (props.gameState.shot_params.dunk_std * 100).toFixed(1) }}%</span>
              </div>
              <div class="param-item" data-tooltip="Whether players can attempt dunks when standing on the basket hex">
                <span class="param-name">Dunks allowed:</span>
                <span class="param-value">{{ props.gameState.shot_params.allow_dunks ? '✓ Yes' : '✗ No' }}</span>
              </div>
              <div class="param-row">
                <span class="param-label">Prefer higher-percentage shot:</span>
                <span class="param-value">{{ props.gameState.shot_params.prefer_higher_percentage_shot ? '✓ Yes' : '✗ No' }}</span>
              </div>
            </div>
          </div>
          <div
            class="param-category"
            v-if="props.gameState.offense_shooting_pct_by_player && !isMultiPossessionGame"
          >
            <h5>Sampled Player Skills (Offense)</h5>
            <div class="offense-skills-editor">
              <div class="offense-skills-row header">
                <span>Player</span>
                <span>Layup %</span>
                <span>3PT %</span>
                <span>Dunk %</span>
              </div>
              <div
                class="offense-skills-row"
                v-for="(row, idx) in offenseSkillRows"
                :key="`skill-${row.playerId}`"
                data-tooltip="Individual shooting percentages sampled from μ±σ distributions. Editable to override per-player skills."
              >
                <span class="skills-player">{{ formatPlayerIdentity(row.playerId) }}</span>
                <div class="offense-skill-input">
                  <input type="number" min="1" max="99" step="0.1" v-model.number="offenseSkillInputs.layup[idx]" :disabled="skillsUpdating" />
                  <span class="offense-skill-default">Sampled {{ row.sampledLayup.toFixed(1) }}%</span>
                </div>
                <div class="offense-skill-input">
                  <input type="number" min="1" max="99" step="0.1" v-model.number="offenseSkillInputs.three_pt[idx]" :disabled="skillsUpdating" />
                  <span class="offense-skill-default">Sampled {{ row.sampledThree.toFixed(1) }}%</span>
                </div>
                <div class="offense-skill-input">
                  <input type="number" min="1" max="99" step="0.1" v-model.number="offenseSkillInputs.dunk[idx]" :disabled="skillsUpdating" />
                  <span class="offense-skill-default">Sampled {{ row.sampledDunk.toFixed(1) }}%</span>
                </div>
              </div>
              <div class="offense-skill-actions">
                <button 
                  class="refresh-policies-btn" 
                  @click="resetOffenseSkillsToSampled" 
                  :disabled="skillsUpdating || !offenseSkillRows.length"
                  title="Reset to the values sampled when this game was created"
                >
                  Reset 
                </button>
                <button 
                  class="refresh-policies-btn" 
                  @click="applyOffenseSkillOverrides" 
                  :disabled="skillsUpdating || !offenseSkillRows.length"
                >
                  {{ skillsUpdating ? 'Saving...' : 'Apply ' }}
                </button>
              </div>
              <div class="policy-status error" v-if="skillsError">
                {{ skillsError }}
              </div>
            </div>
          </div>
          <div class="param-category" v-if="sampledShootingSkillRows.length">
            <h5>Sampled Shooting Skills (Episode)</h5>
            <div class="offense-skills-editor">
              <div class="offense-skills-row header sampled-shooting-skills-row">
                <span>Player</span>
                <span>Layup</span>
                <span>3PT</span>
                <span>Dunk</span>
              </div>
              <template v-for="group in groupSkillRowsByTeam(sampledShootingSkillRows)" :key="group.key">
                <h6 class="skill-team-heading" :class="`skill-team-${group.key}`">{{ group.name }}</h6>
                <div
                  class="offense-skills-row sampled-shooting-skills-row"
                  v-for="row in group.rows"
                  :key="`sampled-shooting-skill-${row.playerId}`"
                  :data-tooltip="`Per-episode shooting skills sampled at game creation. These remain fixed while ${teamNames.player} and ${teamNames.ai} alternate between offense and defense.`"
                >
                  <span class="skills-player">{{ formatPlayerIdentity(row.playerId) }}</span>
                  <span class="param-value">{{ formatSampledShootingSkill(row.layup) }}</span>
                  <span class="param-value">{{ formatSampledShootingSkill(row.threePt) }}</span>
                  <span class="param-value">{{ formatSampledShootingSkill(row.dunk) }}</span>
                </div>
              </template>
            </div>
          </div>
          <div class="param-category" v-if="trainedShotDefenseRows.length">
            <h5>Shot Defense (Trained Rules)</h5>
            <p>These settings come from the loaded model. Disabled skills do not affect play.</p>
            <div class="param-row" v-for="row in trainedShotDefenseRows" :key="row.key">
              <span class="param-name">{{ row.label }}:</span>
              <span class="param-value">{{ row.value }}</span>
            </div>
          </div>
          <div class="param-category" v-if="sampledEpisodeSkillRows.length">
            <h5>Offensive Skills (Episode)</h5>
            <div class="offense-skills-editor">
              <div class="offense-skills-row header sampled-episode-skills-row">
                <span>Player</span>
                <span>Handle</span>
                <span>Passing</span>
                <span title="Resistance to jump-shot pressure; active only when trained with contested shooting">Contested shot</span>
              </div>
              <template v-for="group in groupSkillRowsByTeam(sampledEpisodeSkillRows)" :key="group.key">
                <h6 class="skill-team-heading" :class="`skill-team-${group.key}`">{{ group.name }}</h6>
                <div
                  class="offense-skills-row sampled-episode-skills-row"
                  v-for="row in group.rows"
                  :key="`sampled-offense-skill-${row.playerId}`"
                  data-tooltip="Episode-stable offensive attributes. Ball handling resists live-ball pressure turnovers; passing reduces interception risk."
                >
                  <span class="skills-player">{{ formatPlayerIdentity(row.playerId) }}</span>
                  <span class="param-value">{{ formatEpisodeSkill(row.ballHandling) }}</span>
                  <span class="param-value">{{ formatEpisodeSkill(row.passing) }}</span>
                  <span class="param-value">{{ formatEpisodeSkill(row.contestedShooting) }}</span>
                </div>
              </template>
            </div>
          </div>
          <div class="param-category" v-if="sampledEpisodeSkillRows.length">
            <h5>Defensive Skills (Episode)</h5>
            <div class="offense-skills-editor">
              <div class="offense-skills-row header sampled-episode-skills-row sampled-defense-skills-row">
                <span>Player</span>
                <span>Pressure</span>
                <span>Contest</span>
                <span>Steal</span>
                <span title="Adjacent finishing defense and blocks; active only when trained with rim protection">Rim</span>
              </div>
              <template v-for="group in groupSkillRowsByTeam(sampledEpisodeSkillRows)" :key="group.key">
                <h6 class="skill-team-heading" :class="`skill-team-${group.key}`">{{ group.name }}</h6>
                <div
                  class="offense-skills-row sampled-episode-skills-row sampled-defense-skills-row"
                  v-for="row in group.rows"
                  :key="`sampled-defense-skill-${row.playerId}`"
                  data-tooltip="Episode-stable defensive attributes. Pressure increases live-ball turnover contribution; contest strengthens geometric shot pressure; steal increases pass-interception contribution."
                >
                  <span class="skills-player">{{ formatPlayerIdentity(row.playerId) }}</span>
                  <span class="param-value">{{ formatEpisodeSkill(row.pressure) }}</span>
                  <span class="param-value">{{ formatEpisodeSkill(row.shotContest) }}</span>
                  <span class="param-value">{{ formatEpisodeSkill(row.steal) }}</span>
                  <span class="param-value">{{ formatEpisodeSkill(row.rimProtection) }}</span>
                </div>
              </template>
            </div>
          </div>
          <div class="param-category" v-if="sampledReboundSkillRows.length">
            <h5>Current Rebounding Skills</h5>
            <div class="offense-skills-editor">
              <div class="rebound-sampler" data-tooltip="Draw iid Gaussian rebound skills until the lineup skill edge sum(offense)-sum(defense) lands in the requested bucket. This fills the live skill inputs; click Apply to write them into the current JAX state.">
                <div class="rebound-sampler-title">Constrained Gaussian sampler</div>
                <label>
                  <span>Std</span>
                  <input type="number" min="0" step="0.05" :value="reboundSkillSampler.std" @input="updateReboundSkillSampler('std', $event.target.value)" />
                </label>
                <label>
                  <span>Target edge</span>
                  <input type="number" step="0.1" :value="reboundSkillSampler.targetEdge" @input="updateReboundSkillSampler('targetEdge', $event.target.value)" />
                </label>
                <label>
                  <span>Tolerance</span>
                  <input type="number" min="0" step="0.05" :value="reboundSkillSampler.tolerance" @input="updateReboundSkillSampler('tolerance', $event.target.value)" />
                </label>
                <label>
                  <span>Max tries</span>
                  <input type="number" min="1" step="100" :value="reboundSkillSampler.maxAttempts" @input="updateReboundSkillSampler('maxAttempts', $event.target.value)" />
                </label>
                <button class="ghost-btn" @click="sampleCurrentReboundSkillInputsByTeamEdge">
                  Sample inputs
                </button>
              </div>
              <div class="rebound-sampler-status" v-if="reboundSkillSamplerStatus">{{ reboundSkillSamplerStatus }}</div>
              <div class="rebound-sampler-error" v-if="reboundSkillSamplerError">{{ reboundSkillSamplerError }}</div>
              <div class="offense-skills-row header sampled-rebound-skills-row">
                <span>Player</span>
                <span>REB skill</span>
                <span>Specialist</span>
              </div>
              <template v-for="group in groupSkillRowsByTeam(sampledReboundSkillRows)" :key="group.key">
                <h6 class="skill-team-heading" :class="`skill-team-${group.key}`">{{ group.name }}</h6>
                <div
                  class="offense-skills-row sampled-rebound-skills-row"
                  v-for="row in group.rows"
                  :key="`sampled-rebound-skill-${row.playerId}`"
                  data-tooltip="Current per-episode rebound skill. Positive values reduce effective distance to the rebound target when rebound skill weight is above zero. Apply writes these values into the live JAX state without resetting."
                >
                  <span class="skills-player">{{ formatPlayerIdentity(row.playerId) }}</span>
                  <input
                    class="env-param-input"
                    type="number"
                    step="0.1"
                    v-model.number="reboundSkillInputs[row.inputIndex]"
                    :disabled="reboundSkillUpdating"
                  />
                  <span class="param-value">{{ row.specialist ? 'Yes' : 'No' }}</span>
                </div>
              </template>
              <div class="offense-skill-actions">
                <button
                  class="refresh-policies-btn"
                  @click="resetReboundSkillInputsToCurrent"
                  :disabled="reboundSkillUpdating || !sampledReboundSkillRows.length"
                  title="Copy the current live rebound skills back into the inputs"
                >
                  Reset
                </button>
                <button
                  class="refresh-policies-btn"
                  @click="applyReboundSkillOverrides"
                  :disabled="reboundSkillUpdating || !sampledReboundSkillRows.length"
                >
                  {{ reboundSkillUpdating ? 'Saving...' : 'Apply' }}
                </button>
              </div>
              <div class="policy-status error" v-if="reboundSkillError">
                {{ reboundSkillError }}
              </div>
            </div>
          </div>
          <div class="param-category">
            <h5>Defender Turnover Pressure</h5>
            <div class="param-item" data-tooltip="Maximum hex distance at which defenders can apply turnover pressure to the ball handler">
              <span class="param-name">Pressure distance:</span>
              <input
                class="env-param-input"
                type="number"
                min="0"
                step="1"
                v-model.number="pressureParamsInput.defender_pressure_distance"
                :disabled="pressureParamsUpdating"
              />
            </div>
            <div class="param-item" data-tooltip="Base probability of turnover when a defender is adjacent (distance=1) to ball handler">
              <span class="param-name">Turnover chance:</span>
              <input
                class="env-param-input"
                type="number"
                min="0"
                max="1"
                step="0.01"
                v-model.number="pressureParamsInput.defender_pressure_turnover_chance"
                :disabled="pressureParamsUpdating"
              />
            </div>
            <div class="param-item" data-tooltip="Exponential decay rate for pressure. Higher values = pressure drops off faster with distance.">
              <span class="param-name">Decay lambda:</span>
              <input
                class="env-param-input"
                type="number"
                min="0"
                step="0.01"
                v-model.number="pressureParamsInput.defender_pressure_decay_lambda"
                :disabled="pressureParamsUpdating"
              />
            </div>
            <div class="offense-skill-actions">
              <button
                class="refresh-policies-btn"
                @click="resetDefenderTurnoverPressureToMlflowDefaults"
                :disabled="isPressureSectionUpdating('defender')"
                title="Reset defender turnover pressure values to MLflow defaults for this run"
              >
                Reset
              </button>
              <button
                class="refresh-policies-btn"
                @click="applyDefenderTurnoverPressureOverrides"
                :disabled="isPressureSectionUpdating('defender')"
              >
                {{ isPressureSectionUpdating('defender') ? 'Saving...' : 'Apply' }}
              </button>
            </div>
          </div>
          <div class="param-category">
            <h5>Pass Interception</h5>
            <div class="param-item" data-tooltip="Select the production pass interception model used by the runtime environment.">
              <span class="param-name">Model:</span>
              <select
                class="env-param-input"
                v-model="pressureParamsInput.pass_interception_model"
                :disabled="pressureParamsUpdating"
              >
                <option value="line">Line / lane</option>
                <option value="lob_aware">Lob-aware line</option>
                <option value="reaction">Reaction / speed</option>
              </select>
            </div>
            <div v-if="envPassUsesReactionModel" class="param-section-label">Reaction model</div>
            <div v-if="envPassUsesReactionModel" class="param-item" data-tooltip="Pass speed in board hexes per decision step. Higher values reduce flight time and lower receiver-side reaction risk.">
              <span class="param-name">Pass speed:</span>
              <input class="env-param-input" type="number" min="0.1" step="0.1" v-model.number="pressureParamsInput.pass_speed" :disabled="pressureParamsUpdating" />
            </div>
            <div v-if="envPassUsesReactionModel" class="param-item" data-tooltip="Defender reaction delay before they can move toward the catch point.">
              <span class="param-name">Reaction time:</span>
              <input class="env-param-input" type="number" min="0" step="0.05" v-model.number="pressureParamsInput.defender_reaction_time" :disabled="pressureParamsUpdating" />
            </div>
            <div v-if="envPassUsesReactionModel" class="param-item" data-tooltip="Defender closing speed after reaction time elapses, in board hexes per decision step.">
              <span class="param-name">Defender speed:</span>
              <input class="env-param-input" type="number" min="0" step="0.05" v-model.number="pressureParamsInput.defender_speed" :disabled="pressureParamsUpdating" />
            </div>
            <div v-if="envPassUsesReactionModel" class="param-item" data-tooltip="Extra catch-point radius a defender can contest without reaching the exact receiver hex.">
              <span class="param-name">Reach radius:</span>
              <input class="env-param-input" type="number" min="0" step="0.05" v-model.number="pressureParamsInput.defender_reach_radius" :disabled="pressureParamsUpdating" />
            </div>
            <div v-if="envPassUsesReactionModel" class="param-item" data-tooltip="Sigmoid softness for converting defender reach surplus into receiver-side hazard.">
              <span class="param-name">Reaction softness:</span>
              <input class="env-param-input" type="number" min="0.05" step="0.05" v-model.number="pressureParamsInput.reaction_softness" :disabled="pressureParamsUpdating" />
            </div>
            <div v-if="envPassUsesReactionModel" class="param-item" data-tooltip="Base noisy-or hazard from close defender pressure on the passer.">
              <span class="param-name">Base passer risk:</span>
              <input class="env-param-input" type="number" min="0" max="1" step="0.01" v-model.number="pressureParamsInput.base_passer_risk" :disabled="pressureParamsUpdating" />
            </div>
            <div v-if="envPassUsesReactionModel" class="param-item" data-tooltip="Exponential decay rate for passer pressure as defenders move away from the passer.">
              <span class="param-name">Passer decay:</span>
              <input class="env-param-input" type="number" min="0" step="0.05" v-model.number="pressureParamsInput.passer_pressure_decay" :disabled="pressureParamsUpdating" />
            </div>
            <div v-if="envPassUsesReactionModel" class="param-item" data-tooltip="Base receiver-side hazard multiplier for each defender who can react into the catch window.">
              <span class="param-name">Base receiver risk:</span>
              <input class="env-param-input" type="number" min="0" max="1" step="0.01" v-model.number="pressureParamsInput.base_receiver_risk" :disabled="pressureParamsUpdating" />
            </div>
            <div v-if="envPassUsesReactionModel" class="param-item" data-tooltip="Minimum alignment multiplier for receiver pressure when a defender is not directly in the pass lane.">
              <span class="param-name">Alignment floor:</span>
              <input class="env-param-input" type="number" min="0" max="1" step="0.01" v-model.number="pressureParamsInput.receiver_alignment_min" :disabled="pressureParamsUpdating" />
            </div>
            <div v-if="envPassUsesReactionModel" class="param-item" data-tooltip="Perpendicular-distance width over which receiver alignment fades from direct-lane pressure toward the floor.">
              <span class="param-name">Alignment width:</span>
              <input class="env-param-input" type="number" min="0.1" step="0.1" v-model.number="pressureParamsInput.receiver_alignment_width" :disabled="pressureParamsUpdating" />
            </div>
            <div v-if="envPassUsesReactionModel" class="param-item" data-tooltip="Maximum per-defender receiver-side hazard before noisy-or aggregation.">
              <span class="param-name">Max receiver hazard:</span>
              <input class="env-param-input" type="number" min="0" max="1" step="0.01" v-model.number="pressureParamsInput.max_receiver_hazard" :disabled="pressureParamsUpdating" />
            </div>
            <div v-if="envPassUsesReactionModel" class="param-item" data-tooltip="Weight on the legacy line-interception term inside the reaction model. Zero disables the legacy lane blend.">
              <span class="param-name">Legacy lane weight:</span>
              <input class="env-param-input" type="number" min="0" max="1" step="0.01" v-model.number="pressureParamsInput.lane_weight" :disabled="pressureParamsUpdating" />
            </div>
            <div v-if="envPassUsesLineModel" class="param-section-label">Legacy line model</div>
            <div v-if="envPassUsesLineModel" class="param-item" data-tooltip="Base probability that a defender intercepts a pass when directly on the pass line.">
              <span class="param-name">Base steal rate:</span>
              <input class="env-param-input" type="number" min="0" max="1" step="0.01" v-model.number="pressureParamsInput.base_steal_rate" :disabled="pressureParamsUpdating" />
            </div>
            <div v-if="envPassUsesLineModel" class="param-item" data-tooltip="How quickly steal probability drops as defender is further from pass line. Higher = faster decay.">
              <span class="param-name">Perpendicular decay:</span>
              <input class="env-param-input" type="number" min="0" step="0.01" v-model.number="pressureParamsInput.steal_perp_decay" :disabled="pressureParamsUpdating" />
            </div>
            <div v-if="envPassUsesLineModel" class="param-item" data-tooltip="How pass distance affects interception chance. Longer passes are easier to intercept.">
              <span class="param-name">Distance factor:</span>
              <input class="env-param-input" type="number" min="0" step="0.01" v-model.number="pressureParamsInput.steal_distance_factor" :disabled="pressureParamsUpdating" />
            </div>
            <div v-if="envPassUsesLineModel" class="param-item" data-tooltip="Minimum weight for defender's position along pass line (0=near passer, 1=near receiver).">
              <span class="param-name">Position weight min:</span>
              <input class="env-param-input" type="number" min="0" max="1" step="0.01" v-model.number="pressureParamsInput.steal_position_weight_min" :disabled="pressureParamsUpdating" />
            </div>
            <div v-if="envPassUsesLobAwareModel" class="param-section-label">Lob-aware terms</div>
            <div v-if="envPassUsesLobAwareModel" class="param-item" data-tooltip="Lob-aware extra risk from defenders near the passer and aligned with the pass direction.">
              <span class="param-name">Passer pressure weight:</span>
              <input class="env-param-input" type="number" min="0" step="0.05" v-model.number="pressureParamsInput.pass_passer_pressure_weight" :disabled="pressureParamsUpdating" />
            </div>
            <div v-if="envPassUsesLobAwareModel" class="param-item" data-tooltip="Lob-aware extra risk from defenders near the receiver and aligned with the catch path.">
              <span class="param-name">Receiver pressure weight:</span>
              <input class="env-param-input" type="number" min="0" step="0.05" v-model.number="pressureParamsInput.pass_receiver_pressure_weight" :disabled="pressureParamsUpdating" />
            </div>
            <div v-if="envPassUsesLobAwareModel" class="param-item" data-tooltip="Multiplier applied to lane interception risk for lob-aware passes to near-rim receivers.">
              <span class="param-name">Lob lane multiplier:</span>
              <input class="env-param-input" type="number" min="0" max="1" step="0.05" v-model.number="pressureParamsInput.pass_lob_lane_multiplier" :disabled="pressureParamsUpdating" />
            </div>
            <div v-if="envPassUsesLobAwareModel" class="param-item" data-tooltip="Receiver distance from the basket, in hexes, at or below which lob-aware lane-risk reduction applies.">
              <span class="param-name">Lob receiver distance:</span>
              <input class="env-param-input" type="number" min="0" step="0.5" v-model.number="pressureParamsInput.pass_lob_receiver_distance" :disabled="pressureParamsUpdating" />
            </div>
            <div class="offense-skill-actions">
              <button
                class="refresh-policies-btn"
                @click="resetPassInterceptionToMlflowDefaults"
                :disabled="isPressureSectionUpdating('pass')"
                title="Reset pass interception values to MLflow defaults for this run"
              >
                Reset
              </button>
              <button
                class="refresh-policies-btn"
                @click="applyPassInterceptionOverrides"
                :disabled="isPressureSectionUpdating('pass')"
              >
                {{ isPressureSectionUpdating('pass') ? 'Saving...' : 'Apply' }}
              </button>
            </div>
          </div>
          <div class="param-category">
            <h5>Spawn Distance</h5>
            <div class="param-item" data-tooltip="Minimum hex distance from basket where players spawn at episode start">
              <span class="param-name">Min spawn distance:</span>
              <span class="param-value">{{ props.gameState.spawn_distance || 'N/A' }}</span>
            </div>
            <div class="param-item" data-tooltip="Maximum hex distance from basket where players spawn. 'Unlimited' means anywhere on court.">
              <span class="param-name">Max spawn distance:</span>
              <span class="param-value">{{ props.gameState.max_spawn_distance ?? 'Unlimited' }}</span>
            </div>
            <div class="param-item" data-tooltip="Randomize defender spawn distance from matched offense player (0 = spawn adjacent; N = spawn 1-N hexes away)">
              <span class="param-name">Defender spawn distance:</span>
              <span class="param-value">{{ props.gameState.defender_spawn_distance || 'N/A' }}</span>
            </div>
            <div class="param-item" data-tooltip="Keep offense spawns away from the court boundary by this many hex rings (0 = no restriction)">
              <span class="param-name">Offense boundary margin:</span>
              <span class="param-value">{{ props.gameState.offense_spawn_boundary_margin ?? 'N/A' }}</span>
            </div>
            <div class="param-item" data-tooltip="Hex distance (N) within which a defender reset their lane counter if guarding an offensive player while in the lane. 0 disables guarding resets.">
              <span class="param-name">Defender guard distance:</span>
              <span class="param-value">{{ props.gameState.defender_guard_distance || 'N/A' }}</span>
            </div>
          </div>
          <div class="param-category">
            <h5>Shot Pressure</h5>
            <div class="param-item" data-tooltip="Absolute FG% penalty applied per extra hex beyond (three_point_distance + 1). Example: 0.05 = minus 5 percentage points per extra hex.">
              <span class="param-name">3PT extra decay / hex:</span>
              <input
                class="env-param-input"
                type="number"
                min="0"
                max="1"
                step="0.01"
                v-model.number="pressureParamsInput.three_pt_extra_hex_decay"
                :disabled="pressureParamsUpdating"
              />
            </div>
            <div class="param-item" data-tooltip="Whether nearby defenders reduce shot accuracy">
              <span class="param-name">Pressure enabled:</span>
              <label class="inline-label env-checkbox">
                <input
                  type="checkbox"
                  v-model="pressureParamsInput.shot_pressure_enabled"
                  :disabled="pressureParamsUpdating"
                />
                {{ pressureParamsInput.shot_pressure_enabled ? 'Enabled' : 'Disabled' }}
              </label>
            </div>
            <div class="param-item" data-tooltip="Maximum percentage reduction in shot accuracy from defender pressure (e.g., 0.3 = up to 30% reduction)">
              <span class="param-name">Max pressure:</span>
              <input
                class="env-param-input"
                type="number"
                min="0"
                max="1"
                step="0.01"
                v-model.number="pressureParamsInput.shot_pressure_max"
                :disabled="pressureParamsUpdating"
              />
            </div>
            <div class="param-item" data-tooltip="Exponential decay rate for shot pressure over distance. Higher = pressure drops faster.">
              <span class="param-name">Pressure lambda:</span>
              <input
                class="env-param-input"
                type="number"
                min="0"
                step="0.01"
                v-model.number="pressureParamsInput.shot_pressure_lambda"
                :disabled="pressureParamsUpdating"
              />
            </div>
            <div class="param-item" data-tooltip="Angular width of the defensive pressure cone. Defenders outside this arc apply less pressure.">
              <span class="param-name">Pressure arc degrees:</span>
              <input
                class="env-param-input"
                type="number"
                min="0"
                max="360"
                step="1"
                v-model.number="pressureParamsInput.shot_pressure_arc_degrees"
                :disabled="pressureParamsUpdating"
              />
            </div>
            <div class="param-item" data-tooltip="Mean of the episode-stable per-player shot-contest skill distribution.">
              <span class="param-name">Contest skill mean:</span>
              <input class="env-param-input" type="number" step="0.05" v-model.number="pressureParamsInput.shot_contest_skill_mean" :disabled="pressureParamsUpdating" />
            </div>
            <div class="param-item" data-tooltip="Standard deviation of independently sampled per-player shot-contest skill.">
              <span class="param-name">Contest skill std:</span>
              <input class="env-param-input" type="number" min="0" step="0.05" v-model.number="pressureParamsInput.shot_contest_skill_std" :disabled="pressureParamsUpdating" />
            </div>
            <div class="param-item" data-tooltip="Logit-space weight applied to each eligible defender's geometric shot-pressure reduction. Zero preserves legacy behavior exactly.">
              <span class="param-name">Contest effect weight:</span>
              <input class="env-param-input" type="number" min="0" step="0.05" v-model.number="pressureParamsInput.shot_contest_skill_effect_weight" :disabled="pressureParamsUpdating" />
            </div>
            <div class="offense-skill-actions">
                <button
                  class="refresh-policies-btn"
                  @click="resetPressureParametersToMlflowDefaults"
                  :disabled="isPressureSectionUpdating('shot')"
                  title="Reset shot-distance decay and shot pressure values to MLflow defaults for this run"
                >
                  Reset
                </button>
              <button
                class="refresh-policies-btn"
                @click="applyPressureParameterOverrides"
                :disabled="isPressureSectionUpdating('shot')"
              >
                {{ isPressureSectionUpdating('shot') ? 'Saving...' : 'Apply ' }}
              </button>
            </div>
            <div class="policy-status error" v-if="pressureParamsError">
              {{ pressureParamsError }}
            </div>
          </div>

          <div class="param-category">
            <h5>Pass & Action Policy</h5>
            <div class="param-item" data-tooltip="Angular width of valid pass directions. Passes outside this arc from the intended direction fail.">
              <span class="param-name">Pass arc degrees:</span>
              <span class="param-value">{{ props.gameState.pass_arc_degrees || 'N/A' }}°</span>
            </div>
            <div class="param-item" data-tooltip="Receiver selection when multiple teammates are in the pass arc.">
              <span class="param-name">Pass target strategy:</span>
              <div class="param-select-wrapper">
                <select
                  :value="passTargetStrategyValue"
                  @change="handlePassTargetStrategyChange"
                  :disabled="passStrategyUpdating || !props.gameState || props.gameState.done"
                >
                  <option
                    v-for="opt in PASS_TARGET_STRATEGIES"
                    :key="opt.value"
                    :value="opt.value"
                  >
                    {{ opt.label }}
                  </option>
                </select>
              </div>
              <div v-if="passStrategyError" class="policy-status error">
                {{ passStrategyError }}
              </div>
            </div>
            <div class="param-item" data-tooltip="Probability of turnover when a pass goes out of bounds (no teammate in direction)">
              <span class="param-name">Pass OOB turnover prob:</span>
              <span class="param-value">{{ props.gameState.pass_oob_turnover_prob != null ? (props.gameState.pass_oob_turnover_prob * 100).toFixed(0) + '%' : 'N/A' }}</span>
            </div>
            <div class="param-item" data-tooltip="Bias added to pass action logits in the policy network. Positive = encourage passing.">
              <span class="param-name">Pass logit bias:</span>
              <input
                class="env-param-input"
                type="number"
                step="0.05"
                v-model.number="passLogitBiasInput"
                :disabled="passLogitBiasUpdating"
              />
            </div>
            <div class="param-item" data-tooltip="Default pass logit bias from the loaded policy/config.">
              <span class="param-name">Default bias:</span>
              <span class="param-value">{{ passLogitBiasDefault.toFixed(2) }}</span>
            </div>
            <div class="offense-skill-actions">
              <button
                class="refresh-policies-btn"
                @click="resetPassLogitBiasDefault"
                :disabled="passLogitBiasUpdating"
              >
                Reset
              </button>
              <button
                class="refresh-policies-btn"
                @click="applyPassLogitBiasOverride"
                :disabled="passLogitBiasUpdating"
              >
                {{ passLogitBiasUpdating ? 'Saving...' : 'Apply' }}
              </button>
            </div>
            <div class="policy-status error" v-if="passLogitBiasError">
              {{ passLogitBiasError }}
            </div>
          </div>

          <div class="param-category">
            <h5>Team Configuration</h5>
            <div class="param-item" data-tooltip="Which team the user/player controls (offense or defense)">
              <span class="param-name">User team:</span>
              <span class="param-value">{{ props.gameState.user_team_name }}</span>
            </div>
            <div class="param-item" data-tooltip="Player IDs assigned to the offensive team">
              <span class="param-name">Offense IDs:</span>
              <span class="param-value">{{ props.gameState.offense_ids?.join(', ') || 'N/A' }}</span>
            </div>
            <div class="param-item" data-tooltip="Player IDs assigned to the defensive team">
              <span class="param-name">Defense IDs:</span>
              <span class="param-value">{{ props.gameState.defense_ids?.join(', ') || 'N/A' }}</span>
            </div>
          </div>

          <div class="param-category">
            <h5>3-Second Violation Rules</h5>
            <div class="param-item" data-tooltip="Width of the paint/lane area in hex cells, centered on the basket">
              <span class="param-name">Lane width (hexes):</span>
              <span class="param-value">{{ props.gameState.three_second_lane_width ?? 'N/A' }}</span>
            </div>
            <div class="param-item" data-tooltip="Height/depth of the paint/lane area extending from the baseline">
              <span class="param-name">Lane height (hexes):</span>
              <span class="param-value">{{ props.gameState.three_second_lane_height ?? 'N/A' }}</span>
            </div>
            <div class="param-item" data-tooltip="Maximum consecutive steps a player can stay in the lane before a violation">
              <span class="param-name">Max steps in lane:</span>
              <span class="param-value">{{ props.gameState.three_second_max_steps ?? 'N/A' }}</span>
            </div>
            <div class="param-item" data-tooltip="Whether offensive players get violations for staying in the paint too long (turnover)">
              <span class="param-name">Offensive 3-sec enabled:</span>
              <span class="param-value">{{ props.gameState.offensive_three_seconds_enabled ? '✓ Yes' : '✗ No' }}</span>
            </div>
            <div class="param-item" data-tooltip="Whether defensive players get violations for camping in the paint without guarding (technical foul)">
              <span class="param-name">Illegal defense enabled:</span>
              <span class="param-value">{{ props.gameState.illegal_defense_enabled ? '✓ Yes' : '✗ No' }}</span>
            </div>
            <div class="param-item" v-if="props.gameState.offensive_lane_hexes" data-tooltip="Total number of hex cells that make up the painted lane area">
              <span class="param-name">Lane hexes count:</span>
              <span class="param-value">{{ props.gameState.offensive_lane_hexes?.length || 0 }} hexes</span>
            </div>
          </div>

          <div v-if="isJaxModel" class="param-category">
            <h5>Advanced JAX Metadata</h5>
            <details class="jax-metadata-details">
              <summary>Environment config</summary>
              <pre class="jax-config-pre">{{ prettyJson(jaxEnvConfig) }}</pre>
            </details>
            <details class="jax-metadata-details">
              <summary>Policy spec</summary>
              <pre class="jax-config-pre">{{ jaxPolicySpecText }}</pre>
            </details>
          </div>

          <div class="param-category">
            <h5>Counterfactual Snapshot</h5>
            <div class="param-item" data-tooltip="Whether a branch point snapshot is currently stored for restoring the exact current state later.">
              <span class="param-name">Snapshot stored:</span>
              <span class="param-value">{{ counterfactualSnapshotAvailable ? '✓ Yes' : '✗ No' }}</span>
            </div>
            <div class="param-item" data-tooltip="Step index captured when the snapshot was stored.">
              <span class="param-name">Captured step:</span>
              <span class="param-value">{{ counterfactualSnapshotStep ?? 'N/A' }}</span>
            </div>
            <div class="param-item" data-tooltip="Shot clock value in the stored snapshot.">
              <span class="param-name">Snapshot shot clock:</span>
              <span class="param-value">{{ counterfactualSnapshotShotClock ?? 'N/A' }}</span>
            </div>
            <div class="param-item" data-tooltip="Ball holder stored in the snapshot.">
              <span class="param-name">Snapshot ball holder:</span>
              <span class="param-value">{{ counterfactualSnapshotBallHolder ?? 'N/A' }}</span>
            </div>
            <div class="param-item" data-tooltip="Intent state stored in the snapshot.">
              <span class="param-name">Snapshot intent:</span>
              <span class="param-value">{{ counterfactualSnapshotIntentSummary }}</span>
            </div>
            <div class="offense-skill-actions">
              <button
                class="refresh-policies-btn"
                @click="handleCaptureCounterfactualSnapshot"
                :disabled="counterfactualSnapshotControlsDisabled"
              >
                <font-awesome-icon :icon="['fas', 'camera']" />
                <span>{{ counterfactualSnapshotUpdating ? 'Saving...' : 'Capture' }}</span>
              </button>
              <button
                class="refresh-policies-btn"
                @click="handleRestoreCounterfactualSnapshot"
                :disabled="counterfactualSnapshotControlsDisabled || !counterfactualSnapshotAvailable"
              >
                <font-awesome-icon :icon="['fas', 'redo']" />
                <span>{{ counterfactualSnapshotUpdating ? 'Restoring...' : 'Restore' }}</span>
              </button>
              <button
                class="refresh-policies-btn"
                @click="handleReplayCounterfactualSnapshot"
                :disabled="counterfactualSnapshotControlsDisabled || !counterfactualSnapshotAvailable || props.gameState?.done"
                data-tooltip="Autoplay deterministically from the current live state. Restore the snapshot first if you want to branch from the saved point."
              >
                <font-awesome-icon :icon="['fas', 'play']" />
                <span>{{ counterfactualSnapshotUpdating ? 'Playing...' : 'Play' }}</span>
              </button>
            </div>
            <div class="policy-status error" v-if="counterfactualSnapshotError">
              {{ counterfactualSnapshotError }}
            </div>
          </div>

          <div class="param-category">
            <h5>Intent Learning</h5>
            <div class="param-item" data-tooltip="Whether latent intent/play learning is enabled in this environment.">
              <span class="param-name">Enabled:</span>
              <span class="param-value">{{ props.gameState.enable_intent_learning ? '✓ Yes' : '✗ No' }}</span>
            </div>
            <div class="param-item" data-tooltip="Number of latent intent categories available to offense when intent is active.">
              <span class="param-name">Num intents:</span>
              <span class="param-value">{{ props.gameState.num_intents ?? 'N/A' }}</span>
            </div>
            <div class="param-item" data-tooltip="Intent observability mode (private_offense, public, hidden).">
              <span class="param-name">Observation mode:</span>
              <span class="param-value">{{ props.gameState.intent_obs_mode || 'N/A' }}</span>
            </div>
            <div class="param-item" data-tooltip="Configured commitment window for active intent state.">
              <span class="param-name">Commitment steps:</span>
              <span class="param-value">{{ props.gameState.intent_commitment_steps ?? 'N/A' }}</span>
            </div>
            <div class="param-item" data-tooltip="Configured probability of null/no-intent episodes.">
              <span class="param-name">Null intent prob:</span>
              <span class="param-value">{{ props.gameState.intent_null_prob != null ? (props.gameState.intent_null_prob * 100).toFixed(1) + '%' : 'N/A' }}</span>
            </div>
            <div class="param-item" data-tooltip="Configured probability of exposing intent to defense.">
              <span class="param-name">Visible-to-defense prob:</span>
              <span class="param-value">{{ props.gameState.intent_visible_to_defense_prob != null ? (props.gameState.intent_visible_to_defense_prob * 100).toFixed(1) + '%' : 'N/A' }}</span>
            </div>
            <div class="param-item" data-tooltip="Whether intent-diversity objective is enabled for the model run loaded in this session.">
              <span class="param-name">Diversity enabled:</span>
              <span class="param-value">{{ props.gameState.intent_diversity_enabled == null ? 'N/A' : (props.gameState.intent_diversity_enabled ? '✓ Yes' : '✗ No') }}</span>
            </div>
            <div class="param-item" data-tooltip="Whether current possession has an active latent intent.">
              <span class="param-name">Current active:</span>
              <template v-if="props.gameState.enable_intent_learning">
                <label class="param-value">
                  <input
                    type="checkbox"
                    v-model="intentStateInput.active"
                    :disabled="intentControlsDisabled"
                  />
                  <span>{{ intentStateInput.active ? ' Enabled' : ' Disabled' }}</span>
                </label>
              </template>
              <span v-else class="param-value">{{ props.gameState.intent_active_current ? '✓ Yes' : '✗ No' }}</span>
            </div>
            <div class="param-item" data-tooltip="Current latent play identity (masked elsewhere when hidden).">
              <span class="param-name">Current play:</span>
              <div v-if="props.gameState.enable_intent_learning" class="param-select-wrapper">
                <select
                  v-model.number="intentStateInput.intent_index"
                  :disabled="intentControlsDisabled"
                >
                  <option
                    v-for="opt in currentPlayOptions"
                    :key="opt.value"
                    :value="opt.value"
                  >
                    {{ opt.label }}
                  </option>
                </select>
              </div>
              <span v-else class="param-value">
                {{ formatPlayLabel(props.gameState.intent_index_current, props.gameState?.play_name_map, props.gameState?.current_play_name) }}
              </span>
            </div>
            <div class="param-item" data-tooltip="Current age of active intent (steps since sampled).">
              <span class="param-name">Current age:</span>
              <input
                v-if="props.gameState.enable_intent_learning"
                class="env-param-input"
                type="number"
                min="0"
                :max="intentAgeMax"
                step="1"
                v-model.number="intentStateInput.intent_age"
                :disabled="intentControlsDisabled"
              />
              <span v-else class="param-value">{{ props.gameState.intent_age ?? 'N/A' }}</span>
            </div>
            <div class="param-item" data-tooltip="Remaining commitment steps before intent can be reconsidered.">
              <span class="param-name">Commitment remaining:</span>
              <span class="param-value">{{ props.gameState.intent_commitment_remaining ?? 'N/A' }}</span>
            </div>
            <div class="param-item" data-tooltip="Whether this possession's intent is currently visible to the defense role.">
              <span class="param-name">Current defense-visible:</span>
              <span class="param-value">{{ props.gameState.intent_visible_to_defense_current ? '✓ Yes' : '✗ No' }}</span>
            </div>
            <div class="offense-skill-actions" v-if="props.gameState.enable_intent_learning">
              <button
                class="refresh-policies-btn"
                @click="resetIntentStateInputs"
                :disabled="intentStateUpdating"
              >
                Reset
              </button>
              <button
                class="refresh-policies-btn"
                @click="applyIntentStateOverride"
                :disabled="intentControlsDisabled"
              >
                {{ intentStateUpdating ? 'Saving...' : 'Apply' }}
              </button>
              <div class="policy-status error" v-if="intentStateError">
                {{ intentStateError }}
              </div>
            </div>
          </div>

          <div class="param-category">
            <h5>&mu; Selector</h5>
            <div class="param-item" data-tooltip="Whether the learned play selector mu(z|s) was enabled in the loaded training run.">
              <span class="param-name">Enabled:</span>
              <span class="param-value">{{ selectorEnabled ? '✓ Yes' : '✗ No' }}</span>
            </div>
            <div class="param-item" data-tooltip="Which selector implementation path trained this checkpoint.">
              <span class="param-name">Path:</span>
              <span class="param-value">{{ selectorImplementationLabel }}</span>
            </div>
            <div class="param-item" data-tooltip="Current implementation mixes uniform intent sampling with selector-driven play calling using alpha.">
              <span class="param-name">Alpha schedule:</span>
              <span class="param-value">{{ selectorAlphaSummary }}</span>
            </div>
            <div class="param-item" data-tooltip="Warmup and ramp window controlling when selector-driven play calling begins to replace uniform sampling.">
              <span class="param-name">Warmup / ramp:</span>
              <span class="param-value">{{ selectorScheduleSummary }}</span>
            </div>
            <div class="param-item" data-tooltip="Entropy regularization applied to the selector's categorical distribution over intents.">
              <span class="param-name">Entropy coef:</span>
              <span class="param-value">{{ selectorTrainingParams.intent_selector_entropy_coef ?? 'N/A' }}</span>
            </div>
            <div class="param-item" data-tooltip="Coverage regularizer that penalizes selector collapse by pushing average usage back toward uniform.">
              <span class="param-name">Usage reg coef:</span>
              <span class="param-value">{{ selectorTrainingParams.intent_selector_usage_reg_coef ?? 'N/A' }}</span>
            </div>
            <div class="param-item" data-tooltip="Integrated selector runs add a selector critic/value head on top of the shared selector context.">
              <span class="param-name">Selector critic:</span>
              <span class="param-value">{{ selectorCriticEnabled ? '✓ Enabled' : '✗ No / not logged' }}</span>
            </div>
            <div class="param-item" data-tooltip="Weight on the selector value loss when the integrated selector critic is enabled.">
              <span class="param-name">Value coef:</span>
              <span class="param-value">{{ selectorValueCoef ?? 'N/A' }}</span>
            </div>
            <div class="param-item" data-tooltip="The selector uses the shared set-attention state encoder and emits intent logits, plus a selector value estimate in the integrated critic path.">
              <span class="param-name">Architecture:</span>
              <span class="param-value">{{ selectorEnabled ? `${selectorHeadContextLabel}, ${selectorHeadSummary}` : 'N/A' }}</span>
            </div>
          </div>
        </div>
        </div>
      </div>
    </div>

    <!-- Training Tab -->
    <div v-if="activeTab === 'training'" class="tab-content">
      <div class="parameters-section">
        <h4>Training Hyperparameters</h4>
        <div v-if="!props.gameState || !props.gameState.training_params" class="no-data">
          No training parameters available
        </div>
        <div v-else class="parameters-grid">
          <div v-if="isJaxModel" class="param-category">
            <h5>JAX PPO Loop</h5>
            <div
              v-for="row in jaxTrainingLoopRows"
              :key="`jax-training-loop-${row.label}`"
              class="param-item"
              :data-tooltip="row.tooltip"
            >
              <span class="param-name">{{ row.label }}:</span>
              <span class="param-value">{{ row.value }}</span>
            </div>
            <details class="jax-metadata-details">
              <summary>Trainer config</summary>
              <pre class="jax-config-pre">{{ jaxTrainerConfigText }}</pre>
            </details>
          </div>
          <div class="param-category">
            <h5>PPO Core</h5>
            <div class="param-item" data-tooltip="Step size for gradient descent. Lower = slower but more stable training.">
              <span class="param-name">Learning rate:</span>
              <span class="param-value">{{ props.gameState.training_params.learning_rate?.toExponential(2) || 'N/A' }}</span>
            </div>
            <div class="param-item" data-tooltip="Number of environment steps collected per update. Higher = more stable gradients but slower iteration.">
              <span class="param-name">N steps:</span>
              <span class="param-value">{{ props.gameState.training_params.n_steps || 'N/A' }}</span>
            </div>
            <div class="param-item" data-tooltip="Number of samples per gradient update. Must divide n_steps × num_envs evenly.">
              <span class="param-name">Batch size:</span>
              <span class="param-value">{{ props.gameState.training_params.batch_size || 'N/A' }}</span>
            </div>
            <div class="param-item" data-tooltip="Number of passes through collected data per update. More epochs = better sample efficiency but risk of overfitting.">
              <span class="param-name">N epochs:</span>
              <span class="param-value">{{ props.gameState.training_params.n_epochs || 'N/A' }}</span>
            </div>
            <div class="param-item" data-tooltip="Discount factor for future rewards. Higher (closer to 1) = considers longer-term consequences.">
              <span class="param-name">Gamma (γ):</span>
              <span class="param-value">{{ props.gameState.training_params.gamma || 'N/A' }}</span>
            </div>
            <div class="param-item" data-tooltip="GAE lambda for advantage estimation. Higher = lower bias but higher variance.">
              <span class="param-name">GAE Lambda:</span>
              <span class="param-value">{{ props.gameState.training_params.gae_lambda || 'N/A' }}</span>
            </div>
            <div class="param-item" data-tooltip="PPO clipping parameter. Limits how much the policy can change per update.">
              <span class="param-name">Clip range:</span>
              <span class="param-value">{{ props.gameState.training_params.clip_range || 'N/A' }}</span>
            </div>
          </div>

          <div class="param-category">
            <h5>Loss Coefficients</h5>
            <div class="param-item" data-tooltip="Weight for value function loss in total loss. Higher = more emphasis on accurate value predictions.">
              <span class="param-name">VF coefficient:</span>
              <span class="param-value">{{ props.gameState.training_params.vf_coef || 'N/A' }}</span>
            </div>
            <div class="param-item" data-tooltip="Weight for entropy bonus. Higher = more exploration. Can be scheduled.">
              <span class="param-name">Entropy coefficient:</span>
              <span class="param-value">{{ props.gameState.training_params.ent_coef ?? 'N/A' }}</span>
            </div>
            <div class="param-item" v-if="props.gameState.training_params.ent_coef_start != null" data-tooltip="Starting value for entropy coefficient schedule.">
              <span class="param-name">Entropy start:</span>
              <span class="param-value">{{ props.gameState.training_params.ent_coef_start }}</span>
            </div>
            <div class="param-item" v-if="props.gameState.training_params.ent_coef_end != null" data-tooltip="Ending value for entropy coefficient schedule.">
              <span class="param-name">Entropy end:</span>
              <span class="param-value">{{ props.gameState.training_params.ent_coef_end }}</span>
            </div>
          </div>

          <div class="param-category">
            <h5>Network Architecture</h5>
            <div class="param-item" data-tooltip="Type of policy network. Dual critic has separate value heads for offense/defense.">
              <span class="param-name">Policy class:</span>
              <span class="param-value policy-class-value">{{ props.gameState.training_params.policy_class || 'N/A' }}</span>
            </div>
            <div class="param-item" data-tooltip="Whether using dual critic architecture (separate offense/defense value heads).">
              <span class="param-name">Dual critic:</span>
              <span class="param-value">{{ props.gameState.training_params.use_dual_critic ? '✓ Yes' : '✗ No' }}</span>
            </div>
            <div class="param-item" v-if="props.gameState.training_params.net_arch_used" data-tooltip="Actual network architecture used (logged after policy creation). Shows pi/vf layer sizes.">
              <span class="param-name">Net arch (actual):</span>
              <span class="param-value policy-class-value">{{ props.gameState.training_params.net_arch_used }}</span>
            </div>
            <div class="param-item" v-if="props.gameState.training_params.net_arch_pi" data-tooltip="Actor (policy) network hidden layer sizes from CLI args.">
              <span class="param-name">Net arch π:</span>
              <span class="param-value">{{ props.gameState.training_params.net_arch_pi }}</span>
            </div>
            <div class="param-item" v-if="props.gameState.training_params.net_arch_vf" data-tooltip="Critic (value) network hidden layer sizes from CLI args.">
              <span class="param-name">Net arch vf:</span>
              <span class="param-value">{{ props.gameState.training_params.net_arch_vf }}</span>
            </div>
            <div class="param-item" v-if="props.gameState.training_params.net_arch && !props.gameState.training_params.net_arch_used" data-tooltip="Shared network architecture (both actor and critic).">
              <span class="param-name">Net arch:</span>
              <span class="param-value">{{ props.gameState.training_params.net_arch }}</span>
            </div>
            <div class="param-item" v-if="paramCounts" data-tooltip="Total trainable parameters across trunk and heads.">
              <span class="param-name">Params (total):</span>
              <span class="param-value">{{ formatParamCount(paramCounts.total) }}</span>
            </div>
            <div class="param-item" v-if="paramCounts" data-tooltip="Shared trunk (features + MLP extractor) parameters.">
              <span class="param-name">Params (shared trunk):</span>
              <span class="param-value">{{ formatParamCount(paramCounts.shared_trunk) }}</span>
            </div>
            <div class="param-item" v-if="paramCounts" data-tooltip="Policy head parameters (including log_std).">
              <span class="param-name">Params (policy):</span>
              <span class="param-value">{{ formatParamCount(paramCounts.policy_heads) }}</span>
            </div>
            <div class="param-item" v-if="paramCounts" data-tooltip="Value head parameters (offense/defense critics).">
              <span class="param-name">Params (value):</span>
              <span class="param-value">{{ formatParamCount(paramCounts.value_heads) }}</span>
            </div>
          </div>

          <div class="param-category">
            <h5>Discriminator Architecture</h5>
            <div class="param-item" data-tooltip="Whether the DIAYN-style intent discriminator bonus was enabled during training.">
              <span class="param-name">Intent diversity:</span>
              <span class="param-value">{{ props.gameState.training_params.intent_diversity_enabled ? '✓ Enabled' : '✗ Disabled' }}</span>
            </div>
            <div class="param-item" data-tooltip="Encoder used to summarize the intent-conditioned trajectory before classification.">
              <span class="param-name">Encoder:</span>
              <span class="param-value">{{ props.gameState.training_params.intent_disc_encoder_type || 'N/A' }}</span>
            </div>
            <div class="param-item" data-tooltip="Hidden width of the discriminator MLP head.">
              <span class="param-name">Hidden dim:</span>
              <span class="param-value">{{ props.gameState.training_params.intent_disc_hidden_dim ?? 'N/A' }}</span>
            </div>
            <div
              class="param-item"
              v-if="props.gameState.training_params.intent_disc_encoder_type === 'gru'"
              data-tooltip="Per-step embedding width before the GRU consumes the trajectory."
            >
              <span class="param-name">Step dim:</span>
              <span class="param-value">{{ props.gameState.training_params.intent_disc_step_dim ?? 'N/A' }}</span>
            </div>
            <div class="param-item" data-tooltip="Dropout applied inside the discriminator network.">
              <span class="param-name">Dropout:</span>
              <span class="param-value">{{ props.gameState.training_params.intent_disc_dropout ?? 'N/A' }}</span>
            </div>
            <div class="param-item" data-tooltip="Maximum flattened observation features passed into the discriminator per step.">
              <span class="param-name">Max obs dim:</span>
              <span class="param-value">{{ props.gameState.training_params.intent_disc_max_obs_dim ?? 'N/A' }}</span>
            </div>
            <div class="param-item" data-tooltip="Maximum flattened action features passed into the discriminator per step.">
              <span class="param-name">Max action dim:</span>
              <span class="param-value">{{ props.gameState.training_params.intent_disc_max_action_dim ?? 'N/A' }}</span>
            </div>
            <div class="param-item" data-tooltip="Optimizer learning rate for the intent discriminator.">
              <span class="param-name">Disc LR:</span>
              <span class="param-value">{{ props.gameState.training_params.intent_disc_lr?.toExponential?.(2) || 'N/A' }}</span>
            </div>
            <div class="param-item" data-tooltip="Batch size for discriminator updates at rollout end.">
              <span class="param-name">Disc batch size:</span>
              <span class="param-value">{{ props.gameState.training_params.intent_disc_batch_size ?? 'N/A' }}</span>
            </div>
            <div class="param-item" data-tooltip="How many discriminator optimization passes run after each rollout.">
              <span class="param-name">Updates/rollout:</span>
              <span class="param-value">{{ props.gameState.training_params.intent_disc_updates_per_rollout ?? 'N/A' }}</span>
            </div>
            <div class="param-item" data-tooltip="Whether training exported the discriminator eval batch artifact after each alternation checkpoint.">
              <span class="param-name">Eval batch output:</span>
              <span class="param-value">{{ props.gameState.training_params.disc_eval_batch_output ? '✓ Enabled' : '✗ Disabled' }}</span>
            </div>
          </div>

          <div class="param-category">
            <h5>Intent Objective</h5>
            <div class="param-item" data-tooltip="Number of discrete latent plays available to the policy.">
              <span class="param-name">Num intents:</span>
              <span class="param-value">{{ props.gameState.training_params.num_intents ?? 'N/A' }}</span>
            </div>
            <div class="param-item" data-tooltip="How many steps an active intent stays in force before it deactivates.">
              <span class="param-name">Commitment steps:</span>
              <span class="param-value">{{ props.gameState.training_params.intent_commitment_steps ?? 'N/A' }}</span>
            </div>
            <div class="param-item" data-tooltip="Who can observe the latent intent in the model observation.">
              <span class="param-name">Obs mode:</span>
              <span class="param-value">{{ props.gameState.training_params.intent_obs_mode || 'N/A' }}</span>
            </div>
            <div class="param-item" data-tooltip="Probability of sampling no offense intent. If scheduled, this is the start value.">
              <span class="param-name">Null prob:</span>
              <span class="param-value" v-if="props.gameState.training_params.intent_null_prob_end != null">
                {{ props.gameState.training_params.intent_null_prob }} → {{ props.gameState.training_params.intent_null_prob_end }}
              </span>
              <span class="param-value" v-else>{{ props.gameState.training_params.intent_null_prob ?? 'N/A' }}</span>
            </div>
            <div class="param-item" data-tooltip="Probability that the offense intent is visible to defense. If scheduled, this is the start value.">
              <span class="param-name">Defense-visible prob:</span>
              <span class="param-value" v-if="props.gameState.training_params.intent_visible_to_defense_prob_end != null">
                {{ props.gameState.training_params.intent_visible_to_defense_prob }} → {{ props.gameState.training_params.intent_visible_to_defense_prob_end }}
              </span>
              <span class="param-value" v-else>{{ props.gameState.training_params.intent_visible_to_defense_prob ?? 'N/A' }}</span>
            </div>
            <div class="param-item" data-tooltip="Whether a separate latent intent is also trained for the defense.">
              <span class="param-name">Defense intent:</span>
              <span class="param-value">{{ props.gameState.training_params.enable_defense_intent_learning ? '✓ Enabled' : '✗ Disabled' }}</span>
            </div>
            <div class="param-item" v-if="props.gameState.training_params.enable_defense_intent_learning" data-tooltip="Probability of sampling no defense intent.">
              <span class="param-name">Defense null prob:</span>
              <span class="param-value">{{ props.gameState.training_params.defense_intent_null_prob ?? 'N/A' }}</span>
            </div>
            <div class="param-item" data-tooltip="Target scale for the DIAYN-style intrinsic bonus once fully ramped.">
              <span class="param-name">Beta target:</span>
              <span class="param-value">{{ props.gameState.training_params.intent_diversity_beta_target ?? 'N/A' }}</span>
            </div>
            <div class="param-item" data-tooltip="Number of timesteps before the intent diversity reward starts contributing.">
              <span class="param-name">Warmup steps:</span>
              <span class="param-value">{{ props.gameState.training_params.intent_diversity_warmup_steps?.toLocaleString?.() || 'N/A' }}</span>
            </div>
            <div class="param-item" data-tooltip="Number of timesteps used to ramp the diversity beta from zero to target.">
              <span class="param-name">Ramp steps:</span>
              <span class="param-value">{{ props.gameState.training_params.intent_diversity_ramp_steps?.toLocaleString?.() || 'N/A' }}</span>
            </div>
            <div class="param-item" data-tooltip="Clip range applied to the normalized discriminator bonus before reward shaping.">
              <span class="param-name">Bonus clip:</span>
              <span class="param-value">{{ props.gameState.training_params.intent_diversity_clip ?? 'N/A' }}</span>
            </div>
          </div>

          <div class="param-category">
            <h5>Task Reward Curriculum</h5>
            <div class="param-item" data-tooltip="Scale applied to the aggregated environment task reward returned to PPO. Values below 1.0 create a DIAYN-first curriculum by downweighting basketball reward early.">
              <span class="param-name">Task reward scale:</span>
              <span class="param-value">{{ taskRewardScaleSummary }}</span>
            </div>
            <div class="param-item" data-tooltip="Timesteps spent holding task reward at the start scale, then ramping it back to the end scale.">
              <span class="param-name">Task reward schedule:</span>
              <span class="param-value">{{ taskRewardScheduleSummary }}</span>
            </div>
          </div>

          <div class="param-category">
            <h5>Start Templates</h5>
            <div class="param-item" data-tooltip="Optional curriculum that resolves a sampled formation template into exact initial positions before reset. When disabled, the environment uses the default spawn generator only.">
              <span class="param-name">Template mode:</span>
              <span class="param-value">{{ props.gameState.training_params.start_template_enabled ? '✓ Enabled' : '✗ Disabled' }}</span>
            </div>
            <div class="param-item" data-tooltip="Probability that a reset uses a sampled start template instead of the default spawn logic.">
              <span class="param-name">Template prob:</span>
              <span class="param-value">{{ props.gameState.training_params.start_template_prob ?? 'N/A' }}</span>
            </div>
            <div class="param-item" data-tooltip="Global multiplier applied to per-player jitter radii inside the sampled start template.">
              <span class="param-name">Jitter scale:</span>
              <span class="param-value">{{ props.gameState.training_params.start_template_jitter_scale ?? 'N/A' }}</span>
            </div>
            <div class="param-item" data-tooltip="Probability of mirroring a mirrorable template left/right before resolving player anchors.">
              <span class="param-name">Mirror prob:</span>
              <span class="param-value">{{ props.gameState.training_params.start_template_mirror_prob ?? 'N/A' }}</span>
            </div>
            <div class="param-item" data-tooltip="If enabled, invalid or unreadable template libraries fail fast instead of silently disabling the start-template feature.">
              <span class="param-name">Strict mode:</span>
              <span class="param-value">{{ props.gameState.training_params.start_template_strict ? '✓ Enabled' : '✗ Disabled' }}</span>
            </div>
            <div class="param-item" data-tooltip="Path to the JSON/YAML template library used for the run.">
              <span class="param-name">Library:</span>
              <span class="param-value">{{ props.gameState.training_params.start_template_library || 'N/A' }}</span>
            </div>
            <div class="param-item" data-tooltip="MLflow artifact path for the canonical persisted start-template library logged with the run.">
              <span class="param-name">Artifact:</span>
              <span class="param-value">{{ props.gameState.training_params.start_template_library_artifact_path || 'N/A' }}</span>
            </div>
            <div class="param-item" data-tooltip="Number of templates available from the persisted library artifact currently loaded into the UI session.">
              <span class="param-name">Template count:</span>
              <span class="param-value">{{ props.gameState.start_template_library?.templates?.length ?? props.gameState.training_params.start_template_library_template_count ?? 'N/A' }}</span>
            </div>
          </div>

          <div class="param-category">
            <h5>&mu; Selector Architecture</h5>
            <div class="param-item" data-tooltip="Whether the learned high-level play selector head mu(z|s) was enabled for this run.">
              <span class="param-name">Selector enabled:</span>
              <span class="param-value">{{ selectorEnabled ? '✓ Enabled' : '✗ Disabled' }}</span>
            </div>
            <div class="param-item" data-tooltip="Current implementation uses the same shared set-attention encoder for low-level control and selector context.">
              <span class="param-name">Selector context:</span>
              <span class="param-value">{{ selectorHeadContextLabel }}</span>
            </div>
            <div class="param-item" data-tooltip="Hidden width of the selector head MLP before intent logits.">
              <span class="param-name">Head hidden dim:</span>
              <span class="param-value">{{ selectorTrainingParams.intent_selector_hidden_dim ?? 'N/A' }}</span>
            </div>
            <div class="param-item" data-tooltip="Whether the selector path includes a learned value baseline/critic in addition to intent logits.">
              <span class="param-name">Selector heads:</span>
              <span class="param-value">{{ selectorHeadSummary }}</span>
            </div>
            <div class="param-item" data-tooltip="Selector decision points. With multiselect off, mu chooses one play at offense possession start. With multiselect on, a completed pass can trigger reselection later in the same possession once the minimum play length is satisfied.">
              <span class="param-name">Decision boundary:</span>
              <span class="param-value">{{ selectorDecisionBoundaryLabel }}</span>
            </div>
            <div class="param-item" data-tooltip="Which selector implementation path trained this checkpoint.">
              <span class="param-name">Integration:</span>
              <span class="param-value">{{ selectorImplementationLabel }}</span>
            </div>
          </div>

          <div class="param-category">
            <h5>&mu; Selector Mechanics</h5>
            <div class="param-item" data-tooltip="mu does not fully replace uniform intent sampling immediately. It mixes between uniform play sampling and selector-driven play choice using alpha.">
              <span class="param-name">Alpha schedule:</span>
              <span class="param-value">{{ selectorAlphaSummary }}</span>
            </div>
            <div class="param-item" data-tooltip="Timesteps spent before selector usage begins, followed by the selector ramp window.">
              <span class="param-name">Schedule:</span>
              <span class="param-value">{{ selectorScheduleSummary }}</span>
            </div>
            <div class="param-item" data-tooltip="Uniform exploration floor mixed into selector sampling when the selector branch is active. Larger epsilon keeps broad play exploration alive even if raw selector logits start to collapse.">
              <span class="param-name">Selector eps:</span>
              <span class="param-value">{{ selectorEpsSummary }}</span>
            </div>
            <div class="param-item" data-tooltip="Timesteps spent before ramping the selector's internal uniform-exploration floor, then the ramp window from eps-start to eps-end.">
              <span class="param-name">Eps schedule:</span>
              <span class="param-value">{{ selectorEpsScheduleSummary }}</span>
            </div>
            <div class="param-item" data-tooltip="Entropy regularization on the selector distribution over intents. This is distinct from low-level PPO action entropy.">
              <span class="param-name">Selector entropy coef:</span>
              <span class="param-value">{{ selectorTrainingParams.intent_selector_entropy_coef ?? 'N/A' }}</span>
            </div>
            <div class="param-item" data-tooltip="KL-to-uniform regularization on average selector usage to prevent early play collapse.">
              <span class="param-name">Usage reg coef:</span>
              <span class="param-value">{{ selectorTrainingParams.intent_selector_usage_reg_coef ?? 'N/A' }}</span>
            </div>
            <div class="param-item" data-tooltip="Whether the selector is allowed to choose a new play again within the same possession. When disabled, one selected play remains fixed for the full possession.">
              <span class="param-name">Multiselect:</span>
              <span class="param-value">{{ selectorMultiselectEnabled ? '✓ Enabled' : '✗ Disabled' }}</span>
            </div>
            <div class="param-item" data-tooltip="Minimum segment length before a completed pass can trigger selector reselection. This only matters when multiselect is enabled.">
              <span class="param-name">Min play steps:</span>
              <span class="param-value">{{ selectorMinPlayStepsSummary }}</span>
            </div>
            <div class="param-item" data-tooltip="Weight on the selector value-loss term in the integrated selector critic path.">
              <span class="param-name">Value coef:</span>
              <span class="param-value">{{ selectorValueCoef ?? 'N/A' }}</span>
            </div>
            <div class="param-item" data-tooltip="How selector updates are optimized in this checkpoint.">
              <span class="param-name">Objective:</span>
              <span class="param-value">{{ selectorObjectiveLabel }}</span>
            </div>
            <div class="param-item" data-tooltip="Current integrated selector critic still trains on full-possession return; segment-return reselection is a later planned extension.">
              <span class="param-name">Credit target:</span>
              <span class="param-value">{{ selectorCreditAssignmentLabel }}</span>
            </div>
            <div class="param-item" data-tooltip="The action policy still produces low-level pi(a|s,z). The selector chooses z only at its configured decision boundaries; the low-level policy then executes under that active play id.">
              <span class="param-name">Low-level policy:</span>
              <span class="param-value">pi(a|s,z) under active z</span>
            </div>
          </div>

          <div class="param-category">
            <h5>Training Setup</h5>
            <div class="param-item" data-tooltip="Number of parallel environments used during training.">
              <span class="param-name">Num envs:</span>
              <span class="param-value">{{ props.gameState.training_params.num_envs || 'N/A' }}</span>
            </div>
            <div class="param-item" data-tooltip="Number of times to alternate training (each alternation loads a new opponent).">
              <span class="param-name">Alternations:</span>
              <span class="param-value">{{ props.gameState.training_params.alternations || 'N/A' }}</span>
            </div>
            <div class="param-item" data-tooltip="Number of PPO updates per alternation. Can be scheduled from start to end value.">
              <span class="param-name">Steps per alternation:</span>
              <span class="param-value" v-if="props.gameState.training_params.steps_per_alternation_end && props.gameState.training_params.steps_per_alternation_end !== props.gameState.training_params.steps_per_alternation">
                {{ props.gameState.training_params.steps_per_alternation }} → {{ props.gameState.training_params.steps_per_alternation_end }}
              </span>
              <span class="param-value" v-else>{{ props.gameState.training_params.steps_per_alternation ?? 'N/A' }}</span>
            </div>
            <div class="param-item" v-if="props.gameState.training_params.steps_per_alternation_end && props.gameState.training_params.steps_per_alternation_end !== props.gameState.training_params.steps_per_alternation" data-tooltip="Schedule type for steps per alternation: linear interpolates from start to end.">
              <span class="param-name">SPA schedule:</span>
              <span class="param-value">{{ props.gameState.training_params.steps_per_alternation_schedule || 'linear' }}</span>
            </div>
            <div class="param-item" data-tooltip="Timesteps per alternation = steps_per_alternation × num_envs × n_steps">
              <span class="param-name">Timesteps/alternation:</span>
              <span class="param-value">{{ props.gameState.training_params.steps_per_alternation && props.gameState.training_params.num_envs && props.gameState.training_params.n_steps ? ((props.gameState.training_params.steps_per_alternation * props.gameState.training_params.num_envs * props.gameState.training_params.n_steps) / 1e6).toFixed(2) + 'M' : 'N/A' }}</span>
            </div>
            <div class="param-item" data-tooltip="Total planned timesteps for training (exact value when using SPA schedule).">
              <span class="param-name">Total timesteps:</span>
              <span class="param-value" v-if="props.gameState.training_params.total_timesteps_planned">
                {{ (props.gameState.training_params.total_timesteps_planned / 1e6).toFixed(2) + 'M' }}
              </span>
              <span class="param-value" v-else>
                {{ props.gameState.training_params.alternations && props.gameState.training_params.steps_per_alternation && props.gameState.training_params.num_envs && props.gameState.training_params.n_steps ? ((props.gameState.training_params.alternations * props.gameState.training_params.steps_per_alternation * props.gameState.training_params.num_envs * props.gameState.training_params.n_steps) / 1e6).toFixed(1) + 'M' : 'N/A' }}
              </span>
            </div>
          </div>

          <div class="param-category">
            <h5>Self-Play & Opponents</h5>
            <div class="param-item" data-tooltip="Probability that each frozen-opponent training episode used deterministic argmax action selection. This replaces the old yes/no flag for scheduled or mixed opponent determinism.">
              <span class="param-name">Opponent argmax episodes:</span>
              <span class="param-value">{{ opponentDeterministicEpisodeSummary }}</span>
            </div>
            <div class="param-item" v-if="opponentDeterministicEpisodeIsScheduled" data-tooltip="Warmup/ramp window for the deterministic-opponent episode probability schedule.">
              <span class="param-name">Argmax schedule:</span>
              <span class="param-value">{{ opponentDeterministicEpisodeScheduleSummary }}</span>
            </div>
            <div class="param-item" v-if="opponentDeterministicEpisodeObservedSummary !== 'N/A'" data-tooltip="Observed fraction of active training episodes that sampled deterministic opponent behavior, logged by the JAX rollout metrics/checkpoint metadata.">
              <span class="param-name">Observed argmax rate:</span>
              <span class="param-value">{{ opponentDeterministicEpisodeObservedSummary }}</span>
            </div>
            <div class="param-item" data-tooltip="Whether each parallel env samples different opponents (prevents forgetting).">
              <span class="param-name">Per-env opponent sampling:</span>
              <span class="param-value">{{ props.gameState.training_params.per_env_opponent_sampling ? '✓ Yes' : '✗ No' }}</span>
            </div>
            <div class="param-item" v-if="props.gameState.training_params.per_env_opponent_sampling" data-tooltip="Number of recent checkpoints to sample opponents from.">
              <span class="param-name">Opponent sample K:</span>
              <span class="param-value">{{ props.gameState.training_params.opponent_sample_k || 'N/A' }}</span>
            </div>
            <div class="param-item" v-if="props.gameState.training_params.opponent_pool_beta" data-tooltip="Geometric distribution parameter for opponent sampling. Higher = more recency bias.">
              <span class="param-name">Opponent pool beta:</span>
              <span class="param-value">{{ props.gameState.training_params.opponent_pool_beta || 'N/A' }}</span>
            </div>
            <div class="param-item" v-if="props.gameState.training_params.opponent_pool_exploration" data-tooltip="Geometric distribution parameter for opponent sampling. Higher = more recency bias.">
              <span class="param-name">Opponent pool exploration:</span>
              <span class="param-value">{{ props.gameState.training_params.opponent_pool_exploration || 'N/A' }}</span>
            </div>
          </div>
        </div>
      </div>
    </div>

    <!-- Phi Shaping Tab -->
    <div v-if="activeTab === 'phi'" class="tab-content">
      <PhiShaping ref="phiRef" :game-state="props.gameState" />
    </div>

    <!-- Observation Tab -->
    <div v-if="activeTab === 'observation'" class="tab-content">
      <div class="observation-section">
        <h4>Current Observation Features</h4>
        <div v-if="!props.gameState || !props.gameState.obs" class="no-data">
          No observation data available.
        </div>
        <div v-else-if="obsTokens" class="observation-table-wrapper">
          <div class="token-table-scroll">
            <table class="observation-table token-table">
              <thead>
                <tr>
                  <th>Player</th>
                  <th>Team</th>
                  <th v-for="label in tokenFeatureLabels" :key="`obs-token-head-${label}`">
                    {{ label }}
                  </th>
                </tr>
              </thead>
              <tbody>
                <tr
                  v-for="row in tokenRows"
                  :key="`obs-token-${row.playerId}`"
                  :class="{ 'token-ball-holder': row.playerId === props.gameState.ball_holder }"
                >
                  <td>{{ formatPlayerIdentity(row.playerId) }}</td>
                  <td>{{ row.teamLabel }}</td>
                  <td
                    v-for="(label, fIdx) in tokenFeatureLabels"
                    :key="`obs-token-${row.playerId}-${label}`"
                    class="value-mono"
                  >
                    {{ formatTokenValue(row.features[fIdx]) }}
                  </td>
                </tr>
              </tbody>
            </table>
          </div>

          <h5 class="token-subtitle">Globals</h5>
          <p v-if="isGameClockGame" class="clock-observation-note">
            Game clock: {{ props.gameState.game_clock_remaining }} seconds remaining.
            <code>game_clock_remaining_norm</code> is seconds remaining divided by the fixed scale of 720, including during overtime.
          </p>
          <table class="observation-table token-table">
            <thead>
              <tr>
                <th>Global</th>
                <th>Value</th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="row in tokenGlobalRows" :key="`obs-token-global-${row.label}`">
                <td>{{ row.label }}</td>
                <td class="value-mono">{{ formatTokenValue(row.value) }}</td>
              </tr>
            </tbody>
          </table>
        </div>
        <div v-else class="observation-table-wrapper">
          <table class="observation-table">
            <thead>
              <tr>
                <th>Feature Group</th>
                <th>Element</th>
                <th>Value</th>
                <th>Notes</th>
              </tr>
            </thead>
            <tbody>
              <!-- Player Positions -->
              <tr v-for="(pos, idx) in playerPositionRows" :key="`pos-${idx}`" class="group-player-pos">
                <td v-if="idx === 0" :rowspan="playerPositionRows.length" class="group-label">Player Positions (absolute)</td>
                <td>{{ observationPlayerLabel(Math.floor(idx / 2)) }} - {{ idx % 2 === 0 ? 'Q' : 'R' }}</td>
                <td class="value-mono">{{ pos.toFixed(4) }}</td>
                <td class="notes">{{ idx % 2 === 0 ? 'Column' : 'Row' }}</td>
              </tr>

              <!-- Ball Holder One-Hot -->
              <tr v-for="(val, idx) in ballHolderOHE" :key="`bh-${idx}`" class="group-ball-holder">
                <td v-if="idx === 0" :rowspan="ballHolderOHE.length" class="group-label">Ball Holder (one-hot)</td>
                <td>{{ observationPlayerLabel(idx) }}</td>
                <td class="value-mono">{{ val }}</td>
                <td v-if="val === 1" class="notes highlight">🏀 Ball holder</td>
                <td v-else class="notes"></td>
              </tr>

              <!-- Shot Clock -->
              <tr class="group-shot-clock">
                <td class="group-label">Shot Clock</td>
                <td>-</td>
                <td class="value-mono">{{ shotClockValue }}</td>
                <td class="notes">Current shot clock</td>
              </tr>

              <!-- Pressure Exposure -->
              <tr class="group-pressure-exposure">
                <td class="group-label">Pressure Exposure</td>
                <td>-</td>
                <td class="value-mono">{{ pressureExposureObsValue.toFixed(4) }}</td>
                <td class="notes">Cumulative defender-pressure turnover probability</td>
              </tr>

              <!-- Team Encoding -->
              <tr v-for="(team, idx) in teamEncodingRows" :key="`team-${idx}`" class="group-team-encoding">
                <td v-if="idx === 0" :rowspan="teamEncodingRows.length" class="group-label">Team Encoding</td>
                <td>{{ observationPlayerLabel(idx) }}</td>
                <td class="value-mono">{{ team > 0 ? '+1' : '-1' }}</td>
                <td class="notes">{{ team > 0 ? '🏀 Offense' : '🛡️ Defense' }}</td>
              </tr>

              <!-- Ball Handler Position -->
              <tr v-for="(val, idx) in ballHandlerPositionRows" :key="`bhpos-${idx}`" class="group-ball-handler-pos">
                <td v-if="idx === 0" :rowspan="ballHandlerPositionRows.length" class="group-label">Ball Handler Position (absolute)</td>
                <td>{{ idx === 0 ? 'Q' : 'R' }}</td>
                <td class="value-mono">{{ val.toFixed(4) }}</td>
                <td class="notes">{{ idx === 0 ? 'Column' : 'Row' }} of ball handler</td>
              </tr>

              <!-- Hoop Vector -->
              <tr v-for="(val, idx) in hoopVectorRows" :key="`hoop-${idx}`" class="group-hoop">
                <td v-if="idx === 0" :rowspan="hoopVectorRows.length" class="group-label">Hoop Vector (absolute)</td>
                <td>{{ idx === 0 ? 'Q' : 'R' }}</td>
                <td class="value-mono">{{ val.toFixed(4) }}</td>
                <td class="notes">Basket position</td>
              </tr>

              <!-- All-Pairs Distances -->
              <tr v-for="(dist, idx) in allPairsDistances" :key="`dist-${idx}`" class="group-distances">
                <td v-if="idx === 0" :rowspan="allPairsDistances.length" class="group-label">All-Pairs Distances</td>
                <td>{{ observationPlayerLabel(formatOffenseId(Math.floor(idx / numDefenders))) }} → {{ observationPlayerLabel(formatDefenseId(idx % numDefenders)) }}</td>
                <td class="value-mono">{{ dist.toFixed(4) }}</td>
                <td class="notes">Hex distance</td>
              </tr>

              <!-- All-Pairs Angles -->
              <tr v-for="(angle, idx) in allPairsAngles" :key="`angle-${idx}`" class="group-angles">
                <td v-if="idx === 0" :rowspan="allPairsAngles.length" class="group-label">All-Pairs Angles (signed)</td>
                <td>{{ observationPlayerLabel(formatOffenseId(Math.floor(idx / numDefenders))) }} → {{ observationPlayerLabel(formatDefenseId(idx % numDefenders)) }}</td>
                <td class="value-mono">{{ formatAngleValue(angle) }}</td>
                <td class="notes">{{ getAngleDescription(angle) }}</td>
              </tr>

              <!-- Teammate Distances -->
              <tr
                v-for="(dist, idx) in teammateDistances"
                :key="`team-dist-${idx}`"
                class="group-teammate-distances"
              >
                <td
                  v-if="idx === 0"
                  :rowspan="teammateDistances.length"
                  class="group-label"
                >
                  Teammate Distances
                </td>
                <td>{{ teammateDistanceLabels[idx] || 'Teammate spacing' }}</td>
                <td class="value-mono">{{ dist.toFixed(4) }}</td>
                <td class="notes">Team spacing</td>
              </tr>

              <!-- Teammate Angles -->
              <tr
                v-for="(angle, idx) in teammateAngles"
                :key="`team-angle-${idx}`"
                class="group-teammate-angles"
              >
                <td
                  v-if="idx === 0"
                  :rowspan="teammateAngles.length"
                  class="group-label"
                >
                  Teammate Angles (signed)
                </td>
                <td>{{ teammateAngleLabels[idx] || 'Teammate direction' }}</td>
                <td class="value-mono">{{ formatAngleValue(angle) }}</td>
                <td class="notes">{{ getAngleDescription(angle) }}</td>
              </tr>

              <!-- Lane Steps -->
              <tr v-for="(steps, idx) in laneSteps" :key="`lane-${idx}`" class="group-lane-steps">
                <td v-if="idx === 0" :rowspan="laneSteps.length" class="group-label">Lane Steps</td>
                <td>{{ observationPlayerLabel(idx) }}</td>
                <td class="value-mono">{{ steps }}</td>
                <td class="notes">Time in lane</td>
              </tr>

              <!-- Expected Points -->
              <tr v-for="(ep, idx) in expectedPoints" :key="`ep-${idx}`" class="group-ep">
                <td v-if="idx === 0" :rowspan="expectedPoints.length" class="group-label">Expected Points (EP)</td>
                <td>{{ observationPlayerLabel(formatOffenseId(idx)) }}</td>
                <td class="value-mono">{{ ep.toFixed(4) }}</td>
                <td class="notes">Shot quality estimate</td>
              </tr>

              <!-- Turnover Probabilities -->
              <tr v-for="(prob, idx) in turnoverProbs" :key="`turnover-${idx}`" class="group-turnover">
                <td v-if="idx === 0" :rowspan="turnoverProbs.length" class="group-label">Turnover Probs</td>
                <td>{{ observationPlayerLabel(formatOffenseId(idx)) }}</td>
                <td class="value-mono">{{ prob.toFixed(4) }}</td>
                <td v-if="prob > 0" class="notes highlight">🚨 Risk</td>
                <td v-else class="notes">No risk</td>
              </tr>

              <!-- Steal Risks -->
              <tr v-for="(risk, idx) in stealRisks" :key="`steal-${idx}`" class="group-steal">
                <td v-if="idx === 0" :rowspan="stealRisks.length" class="group-label">Steal Risks</td>
                <td>{{ observationPlayerLabel(formatOffenseId(idx)) }}</td>
                <td class="value-mono">{{ risk.toFixed(4) }}</td>
                <td v-if="risk > 0" class="notes highlight">⚠️ Risk</td>
                <td v-else class="notes">Safe</td>
              </tr>

              <!-- Role Flag -->
              <tr class="group-role-flag">
                <td class="group-label">Role Flag</td>
                <td>Observer role</td>
                <td class="value-mono">{{ roleFlagObsValue.toFixed(4) }}</td>
                <td class="notes">{{ roleFlagObsValue > 0 ? 'Offense policy view' : 'Defense policy view' }}</td>
              </tr>

              <!-- Offense Skill Deltas -->
              <tr
                v-for="(delta, idx) in offenseSkillDeltas"
                :key="`skill-delta-${idx}`"
                class="group-skill-deltas"
              >
                <td
                  v-if="idx === 0"
                  :rowspan="offenseSkillDeltas.length"
                  class="group-label"
                >
                  Offense Skill Deltas
                </td>
                <td>{{ offenseSkillDeltaLabel(idx) }}</td>
                <td class="value-mono">{{ delta.toFixed(4) }}</td>
                <td class="notes">Sampled player skill minus configured mean</td>
              </tr>
            </tbody>
          </table>
        </div>

      </div>
    </div>

    <!-- Keep the original tab usable in standalone contexts; the dev app
         places this same live visualization alongside the box score. -->
    <div v-if="activeTab === 'attention' && attentionMountEl" class="tab-content">The attention map is shown beside the box score above.</div>
    <Teleport :to="attentionMountEl || 'body'" :disabled="!attentionMountEl">
    <div v-if="attentionMountEl || activeTab === 'attention'" class="tab-content" :class="{ 'attention-compact': attentionMountEl }">
      <div class="observation-section">
        <div class="token-section">
          <h4>Attention Map (Set-Observation)</h4>
          <div v-if="!obsTokens" class="no-data">
            {{ props.gameState?.fast_mode ? 'Attention is unavailable while Fast Mode is playing; pause to calculate it.' : 'No token data available.' }}
          </div>
          <div v-else class="token-attn-section">
            <div v-if="tokenAttentionMatrix.length === 0" class="no-data">
              Attention weights are not available.
            </div>
            <div v-else class="token-table-wrapper">
              <div class="token-attn-controls" v-if="tokenAttentionHeads">
                <template v-if="tokenAttentionObserverOptions.length > 1">
                  <label for="token-attn-observer">Observer:</label>
                  <select id="token-attn-observer" v-model="attentionObserverView">
                    <option
                      v-for="option in tokenAttentionObserverOptions"
                      :key="`attn-observer-${option.value}`"
                      :value="option.value"
                    >
                      {{ option.label }}
                    </option>
                  </select>
                </template>
                <label for="token-attn-view">View:</label>
                <select id="token-attn-view" v-model="attentionView">
                  <option value="avg">Average</option>
                  <option v-for="idx in attentionHeadOptions" :key="`head-${idx}`" :value="String(idx)">
                    Head {{ idx + 1 }}
                  </option>
                </select>
                <button class="token-attn-download" type="button" @click="downloadAttentionPng">
                  Download PNG
                </button>
              </div>
              <div class="token-table-scroll">
                <table class="observation-table token-table token-attn-table">
                  <thead>
                    <tr>
                      <th>From \ To</th>
                      <th v-for="label in tokenAttentionLabels" :key="`attn-head-${label}`">
                        {{ label }}
                      </th>
                    </tr>
                  </thead>
                  <tbody>
                    <tr v-for="(row, rIdx) in tokenAttentionMatrix" :key="`attn-row-${rIdx}`">
                      <td>{{ tokenAttentionLabels[rIdx] || `T${rIdx}` }}</td>
                      <td
                        v-for="(val, cIdx) in row"
                        :key="`attn-${rIdx}-${cIdx}`"
                        class="value-mono"
                        :style="attentionCellStyle(val)"
                      >
                        {{ formatAttentionValue(val) }}
                      </td>
                    </tr>
                  </tbody>
                </table>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
    </Teleport>
      </div>
    </Teleport>
  </div>
</template>

<style scoped>
.player-controls-container {
  display: flex;
  flex-direction: column;
  height: 100%;
  min-height: 400px;
  padding: 0.2rem 0.4rem;
  gap: 0.9rem;
}

.player-controls-container > h3 {
  margin: 0;
  color: var(--app-accent);
  letter-spacing: 0.08em;
  text-transform: uppercase;
  font-size: 0.95rem;
}

.turn-controls-panel {
  display: flex;
  flex-direction: column;
  gap: 0.85rem;
  margin-bottom: 1rem;
  border: 1px solid rgba(148, 163, 184, 0.24);
  border-radius: 14px;
  padding: 0.75rem;
  background: rgba(15, 23, 42, 0.2);
}

.tabs-content-shell {
  display: flex;
  flex-direction: column;
  min-width: 0;
}

.controls-wrapper {
  display: flex;
  flex-direction: column;
  flex: 1;
  overflow-y: auto;
}

.tab-navigation {
  display: flex;
  gap: 0.5rem;
  border-bottom: 1px solid var(--app-panel-border);
  margin-bottom: 1rem;
  flex-wrap: wrap;
}

.tab-navigation button {
  padding: 0.5rem 1rem;
  border: 1px solid var(--app-panel-border);
  background-color: transparent;
  cursor: grab;
  border-bottom: 1px solid transparent;
  font-weight: 500;
  color: var(--app-text-muted);
  transition: all 0.2s ease;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  font-size: 1rem;
}

.tab-navigation button:hover {
  color: var(--app-text);
  background-color: rgba(255, 255, 255, 0.03);
}

.tab-navigation button.dragging {
  opacity: 0.6;
  cursor: grabbing;
}

.tab-navigation button.active {
  border-bottom-color: var(--app-accent);
  color: var(--app-accent);
}

.tab-content {
  flex: 1;
  display: flex;
  flex-direction: column;
  gap: 1rem;
}

.jax-config-pre {
  margin: 0;
  padding: 0.75rem;
  max-height: 18rem;
  overflow: auto;
  border: 1px solid var(--app-panel-border);
  border-radius: 0.5rem;
  background: rgba(0, 0, 0, 0.22);
  color: var(--app-text);
  font-size: 0.85rem;
  line-height: 1.35;
  white-space: pre-wrap;
  word-break: break-word;
}

/* Player tabs */
.player-tabs {
  display: flex;
  gap: 0.5rem;
  flex-wrap: wrap;
  margin-bottom: 0;
}

.player-tabs button {
  border-radius: 999px;
  border: 1px solid rgba(148, 163, 184, 0.4);
  background: transparent;
  color: var(--app-text);
  padding: 0.4rem 0.85rem;
  font-size: 0.85rem;
  letter-spacing: 0.02em;
  cursor: pointer;
  transition: border-color 0.18s ease, color 0.18s ease, box-shadow 0.18s ease;
}

.player-tabs button:hover:not(:disabled) {
  border-color: var(--app-accent-strong);
  color: var(--app-accent);
  box-shadow: 0 0 12px rgba(56, 189, 248, 0.16);
}

.player-tabs button.active {
  background-color: transparent;
  color: var(--app-accent);
  border-color: var(--app-accent-strong);
  box-shadow: 0 0 14px rgba(56, 189, 248, 0.2);
}

.player-tabs button:disabled {
  background-color: rgba(0, 0, 0, 0.2);
  color: var(--app-text-muted);
  opacity: 0.5;
  cursor: not-allowed;
  border-color: transparent;
}

/* Advisor */
.advisor-tab {
  display: flex;
  flex-direction: column;
  gap: 12px;
}

.advisor-table-wrapper {
  overflow-x: auto;
}

.advisor-table {
  width: 100%;
  border-collapse: collapse;
  background: rgba(255, 255, 255, 0.02);
  border: 1px solid var(--app-panel-border);
  border-radius: 12px;
}

.advisor-table th,
.advisor-table td {
  padding: 10px;
  border-bottom: 1px solid var(--app-panel-border);
  text-align: left;
  font-size: 14px;
}

.advisor-table th {
  color: var(--app-text-muted);
  font-weight: 600;
}

.advisor-table tr:last-child td {
  border-bottom: none;
}

.policy-row {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  margin-top: 6px;
}

.policy-chip {
  background: rgba(56, 189, 248, 0.12);
  color: var(--app-accent);
  padding: 2px 8px;
  border-radius: 999px;
  font-size: 12px;
}

.advisor-stat-cell {
  display: flex;
  flex-direction: column;
  gap: 2px;
  color: var(--app-text-muted);
}

.advisor-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
  gap: 10px;
  align-items: end;
}

.advisor-grid label {
  font-size: 14px;
  display: flex;
  flex-direction: column;
  gap: 4px;
  color: var(--app-text-muted);
}

.advisor-grid input,
.advisor-grid select {
  padding: 8px 10px;
  border: 1px solid var(--app-panel-border);
  border-radius: 8px;
  background: rgba(255, 255, 255, 0.08);
  color: var(--app-text);
}

.advisor-grid .checkbox {
  flex-direction: row;
  align-items: center;
  gap: 8px;
}

.advisor-actions {
  display: flex;
  gap: 8px;
}

.advisor-actions button {
  padding: 10px 12px;
  border: none;
  border-radius: 8px;
  background: var(--app-accent);
  color: #fff;
  cursor: pointer;
  font-weight: 600;
}

.advisor-actions button:disabled {
  background: rgba(56, 189, 248, 0.4);
  cursor: not-allowed;
}

.advisor-results {
  background: rgba(56, 189, 248, 0.08);
  border: 1px solid rgba(56, 189, 248, 0.2);
  border-radius: 12px;
  padding: 12px;
}

.advisor-summary {
  display: flex;
  flex-wrap: wrap;
  gap: 10px;
  align-items: center;
  font-size: 14px;
  color: var(--app-text);
}

.advisor-stats span {
  margin-right: 10px;
  color: var(--app-text-muted);
}

.advisor-policy {
  margin-top: 8px;
  display: flex;
  flex-direction: column;
  gap: 4px;
}

.advisor-policy-row {
  display: flex;
  justify-content: space-between;
  font-size: 14px;
}

.policy-action {
  font-weight: 700;
}

.policy-prob {
  color: var(--app-accent);
}

.policy-visits {
  color: var(--app-text-muted);
}

.advisor-error {
  color: #fca5a5;
  font-weight: 700;
}

.advisor-progress {
  display: flex;
  align-items: center;
  gap: 10px;
  font-size: 13px;
  color: var(--app-text-muted);
}

.advisor-progress-bar {
  position: relative;
  flex: 1;
  height: 8px;
  background: rgba(255, 255, 255, 0.08);
  border-radius: 6px;
  overflow: hidden;
  border: 1px solid var(--app-panel-border);
}

.advisor-progress-fill {
  position: absolute;
  left: 0;
  top: 0;
  bottom: 0;
  width: 0%;
  height: 100%;
  background: linear-gradient(90deg, rgba(56, 189, 248, 0.9), rgba(14, 165, 233, 0.9));
  transition: width 0.2s ease;
}

.advisor-progress-fill.indeterminate {
  width: 40%;
  animation: advisor-indeterminate 1s ease-in-out infinite;
}

@keyframes advisor-indeterminate {
  0% { left: -40%; }
  50% { left: 60%; }
  100% { left: -40%; }
}

.advisor-progress-text {
  min-width: 70px;
}

.advisor-note {
  font-size: 13px;
  color: var(--app-text-muted);
  background: rgba(56, 189, 248, 0.08);
  border: 1px solid rgba(56, 189, 248, 0.15);
  padding: 8px 10px;
  border-radius: 8px;
}

/* Rewards styles */
.rewards-section {
  display: flex;
  flex-direction: column;
  gap: 1rem;
}

.episode-totals {
  display: flex;
  gap: 1rem;
  padding: 1rem;
  background-color: rgba(15, 23, 42, 0.6);
  border-radius: 16px;
  border: 1px solid var(--app-panel-border);
  justify-content: space-around;
}

.total-item {
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 0.25rem;
}

.team-label {
  font-weight: 600;
  font-size: 0.85rem;
  text-transform: uppercase;
  letter-spacing: 0.05em;
}

.team-label.offense {
  color: #fb7185;
}

.team-label.defense {
  color: var(--app-accent);
}

.reward-value {
  font-size: 1.3rem;
  font-weight: bold;
  font-family: 'DSEG7 Classic', monospace;
  color: var(--app-text);
  text-shadow: 0 0 10px rgba(255, 255, 255, 0.1);
}

.reward-history {
  max-height: 300px;
  overflow-y: auto;
  border-radius: 12px;
  border: 1px solid var(--app-panel-border);
}

.entropy-section {
  display: flex;
  flex-direction: column;
  gap: 0.75rem;
}

.entropy-note {
  color: var(--app-text-muted);
  font-size: 0.9rem;
  margin: 0;
}

.entropy-table-wrapper {
  border: 1px solid var(--app-panel-border);
  border-radius: 12px;
  overflow: hidden;
}

.entropy-table {
  width: 100%;
  border-collapse: collapse;
}

.entropy-table th,
.entropy-table td {
  border-bottom: 1px solid rgba(148, 163, 184, 0.12);
  padding: 0.65rem 0.75rem;
  text-align: left;
  font-size: 0.9rem;
}

.entropy-table th {
  background: rgba(15, 23, 42, 0.8);
  color: var(--app-text-muted);
  text-transform: uppercase;
  letter-spacing: 0.04em;
  font-size: 0.8rem;
}

/* entropy debug removed */

.entropy-table tr:nth-child(even) td {
  background: rgba(255, 255, 255, 0.02);
}

.entropy-table td:last-child {
  font-family: 'Courier New', monospace;
  color: var(--app-accent);
}

.selector-intent-card {
  margin-bottom: 1rem;
}

.probability-bar-row,
.selector-intent-row {
  --selector-prob-width: 0%;
  background-image: linear-gradient(90deg, rgba(56, 189, 248, 0.24), rgba(56, 189, 248, 0.24));
  background-repeat: no-repeat;
  background-size: var(--selector-prob-width) 100%;
  cursor: pointer;
  transition: background-size 160ms ease-out;
}

.probability-bar-row td,
.selector-intent-row td {
  position: relative;
  z-index: 1;
  background: transparent;
  text-shadow: 0 1px 0 rgba(2, 6, 23, 0.8);
}

.probability-bar-row:hover td,
.selector-intent-row:hover td {
  background: rgba(148, 163, 184, 0.06);
}

.selector-intent-row:focus-visible td {
  outline: 1px solid rgba(56, 189, 248, 0.75);
  outline-offset: -2px;
}

.selector-intent-row-disabled {
  cursor: not-allowed;
  opacity: 0.62;
}

.selector-intent-row-disabled:hover td {
  background: transparent;
}

.current-intent-row {
  background-color: rgba(244, 114, 182, 0.06);
  background-image: linear-gradient(90deg, rgba(244, 114, 182, 0.24), rgba(244, 114, 182, 0.24));
  background-repeat: no-repeat;
  background-size: var(--selector-prob-width) 100%;
}

.current-intent-row td {
  font-weight: 600;
  font-size: larger;
}

.no-rewards {
  text-align: center;
  padding: 2rem;
  color: var(--app-text-muted);
  font-style: italic;
}

.reward-table {
  background-color: transparent;
  width: 100%;
  border-collapse: collapse;
}

.reward-header {
  display: grid;
  grid-template-columns: 0.8fr 0.8fr 1fr 1.5fr 1fr 1.5fr;
  padding: 0.75rem;
  background-color: rgba(15, 23, 42, 0.8);
  font-weight: 600;
  border-bottom: 1px solid var(--app-panel-border);
  text-align: center;
  color: var(--app-text-muted);
  font-size: 0.85rem;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  position: sticky;
  top: 0;
}

.reward-table.with-phi .reward-header {
  grid-template-columns: 0.8fr 0.8fr 1fr 1.5fr 1fr 1.5fr 1fr 1fr;
}

.reward-row {
  display: grid;
  grid-template-columns: 0.8fr 0.8fr 1fr 1.5fr 1fr 1.5fr;
  padding: 0.6rem 0.75rem;
  border-bottom: 1px solid rgba(148, 163, 184, 0.1);
  text-align: center;
  font-size: 0.9rem;
  color: var(--app-text);
}

.reward-table.with-phi .reward-row {
  grid-template-columns: 0.8fr 0.8fr 1fr 1.5fr 1fr 1.5fr 1fr 1fr;
}

.reward-row:last-child {
  border-bottom: none;
}

.reward-row:hover {
  background-color: rgba(255, 255, 255, 0.03);
}

.reward-row.current-reward-row {
  background-color: rgba(251, 146, 60, 0.1) !important;
  border-top: 1px solid rgba(251, 146, 60, 0.3);
  border-bottom: 1px solid rgba(251, 146, 60, 0.3);
}

.reward-row.current-reward-row:hover {
  background-color: rgba(251, 146, 60, 0.15) !important;
}

.positive {
  color: var(--app-success);
  font-weight: 600;
}

.negative {
  color: #fb7185;
  font-weight: 600;
}

.reason-text {
  font-size: 0.8rem;
  color: var(--app-text-muted);
}

/* Existing control styles */
.control-pad-wrapper {
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 0.8rem;
  padding: 0;
  background: transparent;
  border: none;
  width: 100%;
}

.pointer-pass-controls {
  width: 100%;
  max-width: 100%;
}

.pointer-pass-label {
  margin: 0 0 0.4rem;
  font-size: 0.76rem;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--app-text-muted);
}

.pointer-pass-note {
  margin: 0;
  font-size: 0.76rem;
  color: var(--app-text-muted);
}

.pointer-pass-buttons {
  display: flex;
  flex-wrap: wrap;
  gap: 0.45rem;
}

.pointer-pass-button {
  border: 1px solid rgba(148, 163, 184, 0.4);
  border-radius: 999px;
  background: transparent;
  color: var(--app-text);
  padding: 0.32rem 0.72rem;
  font-size: 0.76rem;
  letter-spacing: 0.02em;
  cursor: pointer;
  transition: border-color 0.16s ease, color 0.16s ease, box-shadow 0.16s ease;
}

.pointer-pass-button:hover:not(:disabled) {
  border-color: var(--app-accent-strong);
  color: var(--app-accent);
  box-shadow: 0 0 10px rgba(56, 189, 248, 0.14);
}

.pointer-pass-button.selected {
  border-color: var(--app-accent-strong);
  background: transparent;
  color: var(--app-accent);
  box-shadow: 0 0 12px rgba(56, 189, 248, 0.2);
}

/* Fail-safe: when no pass is selected, never render highlighted target buttons. */
.pointer-pass-controls:not(.has-pass-selection) .pointer-pass-button.selected {
  border-color: rgba(148, 163, 184, 0.4);
  background: transparent;
  color: var(--app-text);
  box-shadow: none;
}

.pointer-pass-button:disabled {
  opacity: 0.55;
  cursor: not-allowed;
}

.disabled {
  opacity: 0.5;
  pointer-events: none;
  filter: grayscale(100%);
}

/* Moves styles */
.moves-section {
  padding: 0.5rem;
}

.moves-summary {
  display: flex;
  justify-content: flex-end;
  gap: 0.4rem;
  margin: 0.2rem 0 0.8rem;
  color: var(--app-text-muted);
  font-size: 0.85rem;
}

.moves-summary .summary-label {
  text-transform: uppercase;
  letter-spacing: 0.04em;
}

.moves-summary .summary-value {
  color: var(--app-accent);
  font-family: 'Courier New', monospace;
  font-weight: 600;
}

.moves-table {
  width: 100%;
  border-collapse: collapse;
  margin-top: 0;
  border-radius: 8px;
  overflow: hidden;
}

.moves-table th,
.moves-table td {
  border: 1px solid rgba(148, 163, 184, 0.15);
  padding: 0.6rem;
  text-align: center;
  font-size: 0.9rem;
}

.moves-table th {
  background-color: rgba(15, 23, 42, 0.8);
  color: var(--app-text-muted);
  font-weight: 600;
  text-transform: uppercase;
  font-size: 0.8rem;
  letter-spacing: 0.05em;
}

.value-cell {
  font-family: 'Courier New', monospace;
  font-size: 0.9em;
  color: var(--app-accent);
  font-weight: 500;
}

.moves-table tr:nth-child(even) {
  background-color: rgba(255, 255, 255, 0.02);
}

.moves-table tr.current-shot-clock-row {
  background-color: rgba(56, 189, 248, 0.15) !important;
  box-shadow: inset 0 0 10px rgba(56, 189, 248, 0.1);
}

.moves-table tr.current-shot-clock-row td {
  border-top: 1px solid rgba(56, 189, 248, 0.4);
  border-bottom: 1px solid rgba(56, 189, 248, 0.4);
  color: var(--app-text);
}

.moves-table tr.current-shot-clock-row td:first-child {
  border-left: 1px solid rgba(56, 189, 248, 0.4);
}

.moves-table tr.current-shot-clock-row td:last-child {
  border-right: 1px solid rgba(56, 189, 248, 0.4);
}

.moves-note-cell {
  text-align: left;
  padding: 0.6rem 0.8rem;
  font-size: 0.85rem;
  color: var(--app-text-muted);
  background: rgba(148, 163, 184, 0.06);
}

.move-cell {
  padding: 6px 8px;
}

.move-action {
  font-weight: 500;
  color: var(--app-text);
}

.ball-holder-icon {
  font-size: 1em;
  color: var(--app-warning);
  margin-left: 4px;
}

.mcts-icon {
  color: var(--app-accent);
}

.shot-result-info {
  margin-top: 0.15rem;
  color: #7dd3fc;
  font-size: 0.78rem;
  font-weight: 700;
  text-shadow: 0 0 6px rgba(125, 211, 252, 0.35);
}

.rebound-contest-prob-info {
  margin-top: 0.15rem;
  color: #facc15;
  font-size: 0.78rem;
  font-weight: 700;
  text-shadow: 0 0 6px rgba(250, 204, 21, 0.35);
}

.pass-steal-info {
  font-size: 0.75em;
  color: #fb7185;
  font-style: italic;
}

.defender-pressure-info {
  font-size: 0.75em;
  color: var(--app-warning);
  font-style: italic;
}

.shot-clock-cell {
  font-weight: 600;
  color: var(--app-warning);
  font-family: 'DSEG7 Classic', monospace;
}

.no-moves {
  text-align: center;
  color: var(--app-text-muted);
  font-style: italic;
  padding: 20px;
}

/* Parameters styles */
.parameters-section {
  padding: 0;
}

.parameters-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
  gap: 1rem;
}

.param-category {
  background: rgba(15, 23, 42, 0.4);
  border-radius: 12px;
  padding: 1rem;
  border: 1px solid var(--app-panel-border);
}

.start-template-preview {
  margin-top: 0.85rem;
  display: flex;
  flex-direction: column;
  gap: 0.45rem;
}

.start-template-preview-svg {
  width: 100%;
  max-width: 360px;
  background: linear-gradient(180deg, #0f172a 0%, #111827 100%);
  border: 1px solid rgba(226, 232, 240, 0.16);
  border-radius: 10px;
  box-shadow: inset 0 0 0 1px rgba(255, 255, 255, 0.03);
}

.start-template-preview-board {
  fill: transparent;
  stroke: rgba(248, 250, 252, 0.92);
  stroke-width: 2;
}

.start-template-preview-line {
  fill: none;
  stroke: rgba(248, 250, 252, 0.92);
  stroke-width: 2;
  stroke-linecap: round;
  stroke-linejoin: round;
}

.start-template-preview-marker {
  fill: rgba(248, 250, 252, 0.96);
  font-family: "Courier New", monospace;
  font-size: 16px;
  font-weight: 700;
  letter-spacing: 0.04em;
}

.start-template-preview-marker.team-defense {
  fill: rgba(226, 232, 240, 0.82);
}

.start-template-thumbnail-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
  gap: 0.75rem;
  margin: 0.85rem 0 1rem;
}

.template-editor-thumbnail-grid {
  grid-template-columns: repeat(auto-fit, minmax(170px, 1fr));
}

.start-template-thumbnail-btn {
  display: flex;
  flex-direction: column;
  gap: 0.4rem;
  align-items: stretch;
  padding: 0.55rem;
  border: 1px solid rgba(148, 163, 184, 0.22);
  border-radius: 12px;
  background: rgba(15, 23, 42, 0.55);
  color: var(--app-text);
  cursor: pointer;
  text-align: left;
  transition: border-color 0.15s ease, transform 0.15s ease, background 0.15s ease;
}

.start-template-thumbnail-btn:hover {
  border-color: rgba(56, 189, 248, 0.58);
  background: rgba(15, 23, 42, 0.78);
  transform: translateY(-1px);
}

.start-template-thumbnail-btn.active {
  border-color: var(--app-accent);
  box-shadow: 0 0 0 1px rgba(56, 189, 248, 0.35), 0 10px 24px rgba(8, 47, 73, 0.22);
}

.start-template-thumbnail-svg {
  width: 100%;
  aspect-ratio: 3 / 2;
  background: linear-gradient(180deg, #0f172a 0%, #111827 100%);
  border-radius: 9px;
}

.start-template-preview-marker.thumbnail-marker {
  font-size: 19px;
}

.start-template-thumbnail-label {
  overflow: hidden;
  color: var(--app-text);
  font-size: 0.78rem;
  font-weight: 700;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.param-category h5 {
  margin: 0 0 0.8rem 0;
  color: var(--app-accent);
  font-weight: 600;
  border-bottom: 1px solid var(--app-panel-border);
  padding-bottom: 0.5rem;
  text-transform: uppercase;
  font-size: 0.8rem;
  letter-spacing: 0.05em;
}

.param-section-label {
  margin: 0.75rem 0 0.15rem;
  padding-top: 0.5rem;
  border-top: 1px solid rgba(148, 163, 184, 0.16);
  color: var(--app-accent);
  font-size: 0.72rem;
  font-weight: 700;
  letter-spacing: 0.08em;
  text-transform: uppercase;
}

.category-help {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  margin-left: 0.45rem;
  width: 15px;
  height: 15px;
  font-size: 0.68rem;
  line-height: 1;
  border-radius: 50%;
  border: 1px solid rgba(56, 189, 248, 0.45);
  background: rgba(56, 189, 248, 0.16);
  color: var(--app-accent);
  text-transform: none;
  cursor: help;
  vertical-align: middle;
}

.param-item {
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding: 0.4rem 0;
  border-bottom: 1px solid rgba(148, 163, 184, 0.1);
  position: relative;
  cursor: help;
}

.env-param-input {
  width: 110px;
  padding: 0.3rem 0.5rem;
  border: 1px solid var(--app-panel-border);
  border-radius: 6px;
  background: rgba(13, 20, 38, 0.85);
  color: var(--app-text);
  font-size: 0.85rem;
  text-align: right;
}

.env-param-input:disabled {
  opacity: 0.55;
  cursor: not-allowed;
}

.env-checkbox {
  display: inline-flex;
  align-items: center;
  gap: 0.4rem;
  color: var(--app-text);
  font-size: 0.85rem;
  cursor: pointer;
}

/* Tooltip styles */
.param-item[data-tooltip] {
  cursor: help;
}

.param-item[data-tooltip]::before {
  content: attr(data-tooltip);
  position: absolute;
  bottom: calc(100% + 8px);
  left: 50%;
  transform: translateX(-50%);
  padding: 0.6rem 0.8rem;
  background: rgba(15, 23, 42, 0.98);
  color: var(--app-text);
  font-size: 0.8rem;
  font-weight: 400;
  line-height: 1.4;
  border-radius: 8px;
  border: 1px solid var(--app-accent);
  box-shadow: 0 4px 20px rgba(0, 0, 0, 0.4), 0 0 15px rgba(56, 189, 248, 0.15);
  white-space: normal;
  width: max-content;
  max-width: 280px;
  z-index: 1000;
  opacity: 0;
  visibility: hidden;
  transition: opacity 0.2s ease, visibility 0.2s ease;
  pointer-events: none;
  text-align: left;
}

.param-item[data-tooltip]::after {
  content: '';
  position: absolute;
  bottom: calc(100% + 2px);
  left: 50%;
  transform: translateX(-50%);
  border: 6px solid transparent;
  border-top-color: var(--app-accent);
  z-index: 1001;
  opacity: 0;
  visibility: hidden;
  transition: opacity 0.2s ease, visibility 0.2s ease;
}

.param-item[data-tooltip]:hover::before,
.param-item[data-tooltip]:hover::after {
  opacity: 1;
  visibility: visible;
}

/* Adjust tooltip position for items near edges */
.param-item[data-tooltip]:first-child::before {
  left: 0;
  transform: translateX(0);
}

.param-item[data-tooltip]:first-child::after {
  left: 20px;
  transform: translateX(0);
}

/* Add a subtle help indicator */
.param-item[data-tooltip] .param-name::after {
  content: '?';
  display: inline-flex;
  align-items: center;
  justify-content: center;
  margin-left: 0.4rem;
  width: 14px;
  height: 14px;
  font-size: 0.65rem;
  font-weight: 600;
  background: rgba(56, 189, 248, 0.15);
  color: var(--app-accent);
  border-radius: 50%;
  border: 1px solid rgba(56, 189, 248, 0.3);
  opacity: 0.6;
  transition: opacity 0.2s ease;
}

.param-item[data-tooltip]:hover .param-name::after {
  opacity: 1;
  background: rgba(56, 189, 248, 0.25);
}

.policy-select-item {
  flex-direction: column;
  align-items: flex-start;
  gap: 0.5rem;
}

.policy-label {
  font-weight: 500;
  color: var(--app-text-muted);
  font-size: 0.9rem;
}

.policy-select-wrapper {
  width: 100%;
}

.policy-select-wrapper select {
  width: 100%;
  padding: 0.4rem 0.6rem;
  border: 1px solid var(--app-panel-border);
  border-radius: 8px;
  font-size: 0.9rem;
  background: rgba(13, 20, 38, 0.8);
  color: var(--app-text);
}

.policy-select-wrapper select:disabled {
  opacity: 0.5;
  cursor: not-allowed;
}

.policy-status {
  font-size: 0.8rem;
  margin-top: 0.2rem;
  color: var(--app-text-muted);
}

.policy-status.error {
  color: #fb7185;
}

.policy-mode-note {
  margin: -0.1rem 0 0.6rem;
  color: var(--app-text-muted);
  font-size: 0.8rem;
  line-height: 1.35;
}

.policy-actions {
  margin-top: 0.5rem;
  display: flex;
  justify-content: flex-end;
}

.refresh-policies-btn {
  display: inline-flex;
  align-items: center;
  gap: 0.4rem;
  padding: 0.35rem 0.75rem;
  font-size: 0.8rem;
  border-radius: 6px;
  border: 1px solid var(--app-panel-border);
  background: rgba(56, 189, 248, 0.1);
  color: var(--app-text);
  cursor: pointer;
  transition: all 0.15s ease;
}

.refresh-policies-btn:hover:not(:disabled) {
  background: rgba(56, 189, 248, 0.25);
  border-color: var(--app-accent);
}

.refresh-policies-btn:disabled {
  opacity: 0.5;
  cursor: not-allowed;
}

.offense-skills-editor {
  display: flex;
  flex-direction: column;
  gap: 0.35rem;
}

.offense-skills-row {
  display: grid;
  grid-template-columns: 0.9fr repeat(3, 1fr);
  gap: 0.5rem;
  align-items: center;
}

.offense-skills-row.sampled-rebound-skills-row {
  grid-template-columns: 0.9fr 1fr 1fr;
}

.offense-skills-row.sampled-shooting-skills-row {
  grid-template-columns: 0.9fr repeat(3, 1fr);
}

.offense-skills-row.sampled-episode-skills-row {
  grid-template-columns: 0.9fr repeat(3, 1fr);
}

.offense-skills-row.sampled-defense-skills-row {
  grid-template-columns: 0.9fr repeat(4, 1fr);
}

.skill-team-heading {
  margin: 0.5rem 0 0.1rem;
  font-size: 0.85rem;
  font-weight: 700;
}

.skill-team-player {
  color: #60a5fa;
}

.skill-team-ai {
  color: #f87171;
}

.offense-skills-row.header {
  font-size: 0.8rem;
  color: var(--app-text-muted);
  text-transform: uppercase;
  letter-spacing: 0.05em;
  border-bottom: 1px solid rgba(148, 163, 184, 0.15);
  padding-bottom: 0.25rem;
}

.offense-skill-input {
  display: flex;
  flex-direction: column;
  gap: 4px;
}

.offense-skill-input input {
  width: 100%;
  padding: 0.35rem 0.5rem;
  border: 1px solid var(--app-panel-border);
  border-radius: 6px;
  background: rgba(13, 20, 38, 0.7);
  color: var(--app-text);
}

.skills-player {
  font-weight: 600;
  color: var(--app-text);
}

.offense-skill-default {
  font-size: 0.75rem;
  color: var(--app-text-muted);
}

.offense-skill-actions {
  display: flex;
  flex-wrap: wrap;
  justify-content: center;
  gap: 0.5rem;
  margin-top: 0.25rem;
}

.param-item:last-child {
  border-bottom: none;
}

.param-name {
  font-weight: 500;
  color: var(--app-text-muted);
  font-size: 0.9rem;
}

.param-value {
  font-family: 'Courier New', monospace;
  background: rgba(0, 0, 0, 0.3);
  padding: 0.2rem 0.5rem;
  border-radius: 4px;
  border: 1px solid rgba(148, 163, 184, 0.2);
  font-size: 0.85em;
  color: var(--app-accent);
}

.param-value.policy-class-value {
  font-size: 0.75em;
  word-break: break-all;
  max-width: 180px;
  text-align: right;
}

/* Observation Tab Styles */
.clock-observation-note {
  margin: 0 12px 12px;
  color: #94a3b8;
  font-size: 12px;
}

.observation-section {
  padding: 0;
}

.observation-table-wrapper {
  max-height: 600px;
  overflow-y: auto;
  border: 1px solid var(--app-panel-border);
  border-radius: 12px;
  background: rgba(15, 23, 42, 0.4);
}

.observation-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 0.9em;
  background: transparent;
}

.observation-table th {
  position: sticky;
  top: 0;
  background-color: rgba(15, 23, 42, 0.95);
  color: var(--app-text-muted);
  padding: 0.75rem;
  text-align: left;
  font-weight: 600;
  border-bottom: 1px solid var(--app-panel-border);
  z-index: 10;
  text-transform: uppercase;
  font-size: 0.8rem;
  letter-spacing: 0.05em;
}

.observation-table td {
  padding: 0.6rem 0.75rem;
  border-bottom: 1px solid rgba(148, 163, 184, 0.1);
  color: var(--app-text);
}

.observation-table tbody tr:hover {
  background-color: rgba(255, 255, 255, 0.03);
}

.token-section {
  margin-top: 1.5rem;
}

.token-table-wrapper {
  display: flex;
  flex-direction: column;
  gap: 0.75rem;
}

.token-table {
  font-size: 0.9em;
}

.token-table-scroll {
  overflow-x: auto;
  max-width: 100%;
}

.token-table-scroll .token-table {
  min-width: max-content;
}

.token-ball-holder {
  background-color: rgba(251, 191, 36, 0.12);
}

.token-subtitle {
  margin: 0.25rem 0;
  font-size: 0.95rem;
  color: var(--app-text-muted);
}

.token-attn-section {
  margin-top: 0.75rem;
}

.token-attn-controls {
  display: flex;
  align-items: center;
  gap: 0.5rem;
  font-size: 0.85rem;
  color: var(--app-text-muted);
  flex-wrap: wrap;
}

.token-attn-controls select {
  padding: 0.25rem 0.5rem;
  border: 1px solid var(--app-panel-border);
  border-radius: 6px;
  background: rgba(15, 23, 42, 0.7);
  color: var(--app-text);
  font-size: 0.85rem;
}

.token-attn-download {
  margin-left: auto;
  padding: 0.3rem 0.6rem;
  border: 1px solid var(--app-panel-border);
  border-radius: 6px;
  background: rgba(15, 23, 42, 0.7);
  color: var(--app-text);
  font-size: 0.85rem;
  cursor: pointer;
}

.token-attn-download:hover {
  background: rgba(59, 130, 246, 0.2);
}

.token-attn-note {
  font-size: 0.85rem;
  color: var(--app-text-muted);
}

.token-attn-table th,
.token-attn-table td {
  text-align: center;
  white-space: nowrap;
  border-radius: 0;
}

.token-attn-table th,
.token-attn-table td:first-child {
  white-space: pre;
  line-height: 1.4;
}

/* The pinned attention map shares the court column with the box score. */
.attention-compact .token-section { margin-top: 0; }
.attention-compact .token-table-scroll { overflow: visible; }
.attention-compact .token-table-scroll .token-attn-table {
  width: 100%; min-width: 0; table-layout: fixed;
}
.attention-compact .token-attn-table th,
.attention-compact .token-attn-table td {
  padding: 2px 1px; font-size: clamp(7px, 1.8cqw, 10px);
  letter-spacing: 0; line-height: 1.1; white-space: pre-line;
  overflow-wrap: anywhere;
}
.attention-compact .token-attn-table th:first-child,
.attention-compact .token-attn-table td:first-child { width: 19%; }

.group-label {
  font-weight: 600;
  background-color: rgba(15, 23, 42, 0.6);
  color: var(--app-accent);
  min-width: 140px;
  border-right: 1px solid rgba(148, 163, 184, 0.1);
}

.ball-holder-row {
  display: flex;
  align-items: center;
  gap: 10px;
  margin-bottom: 0;
  flex-wrap: wrap;
}

.ball-holder-row label {
  font-size: 0.76rem;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--app-text-muted);
}

.ball-holder-row select {
  background: rgba(13, 20, 38, 0.85);
  border: 1px solid rgba(56, 189, 248, 0.35);
  color: var(--app-text);
  border-radius: 999px;
  padding: 0.28rem 0.6rem;
  font-size: 0.78rem;
}

.ball-holder-row select:focus {
  outline: none;
  border-color: var(--app-accent-strong);
  box-shadow: 0 0 0 2px rgba(56, 189, 248, 0.2);
}

.self-play-template-toggle {
  display: flex;
  align-items: center;
  gap: 0.5rem;
  margin-top: 0.65rem;
  color: var(--app-text);
  font-size: 0.82rem;
}

.self-play-template-toggle input {
  accent-color: var(--app-accent);
}

.self-play-template-toggle.disabled {
  opacity: 0.55;
}

.status-note {
  color: var(--app-text-muted);
  font-size: 0.85rem;
}

.error-note {
  color: #ff7676;
  font-size: 0.85rem;
}

.value-mono {
  font-family: 'Courier New', monospace;
  background: rgba(0, 0, 0, 0.3);
  padding: 0.2rem 0.4rem;
  border-radius: 3px;
  font-weight: 500;
  color: var(--app-warning);
  border: 1px solid rgba(148, 163, 184, 0.15);
}

.notes {
  font-size: 0.85em;
  color: var(--app-text-muted);
  font-style: italic;
}

.notes.highlight {
  color: #fb7185;
  font-weight: 600;
  font-style: normal;
}

.group-player-pos td:first-child { background-color: rgba(56, 189, 248, 0.05); }
.group-ball-holder td:first-child { background-color: rgba(251, 146, 60, 0.05); }
.group-shot-clock td:first-child { background-color: rgba(56, 189, 248, 0.08); }
.group-team-encoding td:first-child { background-color: rgba(168, 85, 247, 0.05); }
.group-ball-handler-pos td:first-child { background-color: rgba(251, 146, 60, 0.08); }
.group-hoop td:first-child { background-color: rgba(45, 212, 191, 0.05); }
.group-distances td:first-child { background-color: rgba(244, 114, 182, 0.05); }
.group-angles td:first-child { background-color: rgba(192, 132, 252, 0.05); }
.group-lane-steps td:first-child { background-color: rgba(251, 146, 60, 0.05); }
.group-ep td:first-child { background-color: rgba(45, 212, 191, 0.08); }
.group-turnover td:first-child { background-color: rgba(251, 113, 133, 0.08); }

/* Eval tab */
.eval-tab .eval-row {
  display: flex;
  gap: 0.75rem;
  align-items: center;
  flex-wrap: wrap;
  margin-bottom: 0.75rem;
}
.eval-tab .inline-label {
  display: inline-flex;
  align-items: center;
  gap: 0.35rem;
}
.eval-tab .compact-field input {
  width: 5.5rem;
}
.playbook-controls .eval-row {
  display: flex;
  gap: 0.75rem;
  align-items: center;
  flex-wrap: wrap;
  margin-bottom: 0.75rem;
}
.playbook-controls .inline-label {
  display: inline-flex;
  align-items: center;
  gap: 0.35rem;
}
.playbook-results-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(420px, 1fr));
  gap: 1rem;
  margin-top: 1rem;
}
.playbook-summary-table-wrap {
  margin-top: 0.9rem;
  overflow-x: auto;
  border: 1px solid rgba(148, 163, 184, 0.2);
  border-radius: 12px;
  background: rgba(15, 23, 42, 0.52);
}
.playbook-summary-table {
  width: 100%;
  min-width: 1120px;
  border-collapse: collapse;
}
.playbook-summary-table th,
.playbook-summary-table td {
  padding: 0.65rem 0.75rem;
  border-bottom: 1px solid rgba(148, 163, 184, 0.16);
  text-align: left;
  vertical-align: top;
  color: #cbd5e1;
  font-size: 0.9rem;
  line-height: 1.4;
}
.playbook-summary-table th {
  position: sticky;
  top: 0;
  z-index: 1;
  background: rgba(15, 23, 42, 0.96);
  color: #94a3b8;
  font-size: 0.78rem;
  font-weight: 700;
  letter-spacing: 0.03em;
  text-transform: uppercase;
  white-space: nowrap;
}
.playbook-summary-table tbody tr:last-child td {
  border-bottom: none;
}
.playbook-summary-table tbody tr:hover td {
  background: rgba(30, 41, 59, 0.42);
}
.playbook-summary-play-cell {
  color: #38bdf8 !important;
  font-weight: 700;
  white-space: nowrap;
}
.eval-run-btn {
  padding: 0.5rem 1rem;
  border-radius: 12px;
  background: #0ea5e9;
  color: #0b1221;
  border: none;
  cursor: pointer;
}
.eval-run-btn:disabled {
  opacity: 0.6;
  cursor: not-allowed;
}
.eval-progress-wrap {
  display: flex;
  align-items: center;
  gap: 0.5rem;
  min-width: 0;
}
.eval-running-notice {
  display: flex;
  align-items: center;
  gap: 0.8rem;
  width: 100%;
  box-sizing: border-box;
  margin-bottom: 0.85rem;
  padding: 0.85rem 1rem;
  border: 1px solid rgba(56, 189, 248, 0.72);
  border-radius: 12px;
  background: rgba(3, 105, 161, 0.22);
  color: #e0f2fe;
  box-shadow: 0 0 20px rgba(56, 189, 248, 0.16);
}
.eval-running-notice div {
  display: flex;
  flex-direction: column;
  gap: 0.15rem;
}
.eval-running-notice strong {
  color: #7dd3fc;
  font-size: 0.95rem;
  letter-spacing: 0.08em;
  text-transform: uppercase;
}
.eval-running-notice span:not(.eval-running-spinner) {
  color: #cbd5e1;
  font-size: 0.85rem;
}
.eval-running-spinner {
  width: 20px;
  height: 20px;
  flex: 0 0 20px;
  border: 3px solid rgba(125, 211, 252, 0.25);
  border-top-color: #38bdf8;
  border-radius: 50%;
  animation: eval-running-spin 0.8s linear infinite;
}
@keyframes eval-running-spin {
  to { transform: rotate(360deg); }
}
.eval-progress-bar {
  width: 180px;
  height: 6px;
  background: rgba(15, 23, 42, 0.7);
  border-radius: 999px;
  border: 1px solid rgba(148, 163, 184, 0.35);
  overflow: hidden;
  flex: 0 0 auto;
}
.eval-progress-fill {
  height: 100%;
  background: linear-gradient(90deg, #22c55e, #38bdf8);
}
.eval-progress-fill.indeterminate {
  animation: indeterminate-progress 1.5s linear infinite;
}
.eval-status {
  color: #38bdf8;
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
.eval-custom {
  display: flex;
  flex-direction: column;
  gap: 0.9rem;
}
.radio-row {
  display: flex;
  gap: 1rem;
}
.eval-skills {
  border: 1px solid rgba(148, 163, 184, 0.2);
  border-radius: 12px;
  padding: 0.75rem;
  background: rgba(15, 23, 42, 0.5);
  display: flex;
  flex-direction: column;
  gap: 0.4rem;
}
.eval-roster-actions {
  flex-wrap: wrap;
}
.eval-roster-note {
  margin-bottom: 0.55rem;
}
.eval-player-roster-wrap {
  border: 1px solid rgba(56, 189, 248, 0.25);
  border-radius: 12px;
  padding: 0.75rem;
  background: rgba(8, 47, 73, 0.16);
}
.eval-player-roster-scroll {
  overflow-x: auto;
}
.eval-player-roster-table {
  width: 100%;
  min-width: 1050px;
  border-collapse: separate;
  border-spacing: 0 0.3rem;
  font-size: 0.78rem;
}
.eval-player-roster-table th {
  color: #94a3b8;
  font-weight: 700;
  text-align: left;
  white-space: nowrap;
  padding: 0 0.25rem;
}
.eval-player-roster-table td {
  color: #e2e8f0;
  padding: 0 0.25rem;
  white-space: nowrap;
}
.eval-player-roster-table input {
  width: 78px;
  padding: 0.3rem 0.4rem;
  border-radius: 8px;
  border: 1px solid rgba(148, 163, 184, 0.35);
  background: rgba(15, 23, 42, 0.78);
  color: #e2e8f0;
}
.skills-header,
.skills-row {
  display: grid;
  grid-template-columns: 1.2fr 1fr 1fr 1fr;
  gap: 0.5rem;
  align-items: center;
}
.skills-header {
  font-size: 0.85rem;
  color: #cbd5e1;
  opacity: 0.8;
}
.skills-row input {
  width: 100%;
  padding: 0.35rem 0.5rem;
  border-radius: 10px;
  border: 1px solid rgba(148, 163, 184, 0.35);
  background: rgba(15, 23, 42, 0.7);
  color: #e2e8f0;
}
.skills-player {
  font-weight: 600;
}
.skills-actions {
  display: flex;
  justify-content: flex-end;
  margin-top: 0.25rem;
}
.rebound-skills-header,
.rebound-skills-row {
  grid-template-columns: 1.2fr 1fr 1fr;
}
.rebound-sampler {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(110px, 1fr));
  gap: 0.5rem;
  align-items: end;
  padding: 0.55rem;
  border: 1px solid rgba(56, 189, 248, 0.18);
  border-radius: 10px;
  background: rgba(8, 47, 73, 0.18);
}
.rebound-sampler-title {
  grid-column: 1 / -1;
  color: #38bdf8;
  font-size: 0.78rem;
  font-weight: 800;
  letter-spacing: 0.06em;
  text-transform: uppercase;
}
.rebound-sampler label {
  display: flex;
  flex-direction: column;
  gap: 0.25rem;
  color: #94a3b8;
  font-size: 0.78rem;
}
.rebound-sampler input {
  width: 100%;
  padding: 0.35rem 0.5rem;
  border-radius: 9px;
  border: 1px solid rgba(148, 163, 184, 0.35);
  background: rgba(15, 23, 42, 0.78);
  color: #e2e8f0;
}
.rebound-sampler-status,
.rebound-sampler-error {
  font-size: 0.78rem;
  line-height: 1.35;
}
.rebound-sampler-status {
  color: #67e8f9;
}
.rebound-sampler-error {
  color: #fca5a5;
}
.template-player-grid {
  gap: 0.55rem;
}
.template-library-shell {
  display: flex;
  flex-direction: column;
  gap: 1rem;
}
.template-library-toolbar,
.template-library-picker-card,
.template-editor-shell {
  border: 1px solid rgba(148, 163, 184, 0.2);
  border-radius: 12px;
  padding: 0.85rem;
  background: rgba(15, 23, 42, 0.5);
}
.template-library-toolbar {
  display: flex;
  flex-direction: column;
  gap: 0.6rem;
}
.template-library-path-row {
  align-items: center;
}
.template-file-input-hidden {
  display: none;
}
.template-path-input {
  flex: 1 1 320px;
  min-width: 220px;
}
.template-library-meta {
  display: flex;
  flex-wrap: wrap;
  gap: 0.75rem;
}
.template-library-dirty {
  color: #fbbf24;
}
.template-help {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  margin-left: 0.35rem;
  width: 15px;
  height: 15px;
  border-radius: 50%;
  border: 1px solid rgba(56, 189, 248, 0.45);
  background: rgba(56, 189, 248, 0.16);
  color: var(--app-accent);
  font-size: 0.68rem;
  font-weight: 700;
  line-height: 1;
  cursor: help;
  position: relative;
  vertical-align: middle;
}
.template-help[data-tooltip]::before {
  content: attr(data-tooltip);
  position: absolute;
  bottom: calc(100% + 8px);
  left: 50%;
  transform: translateX(-50%);
  padding: 0.6rem 0.8rem;
  background: rgba(15, 23, 42, 0.98);
  color: var(--app-text);
  font-size: 0.8rem;
  font-weight: 400;
  line-height: 1.4;
  border-radius: 8px;
  border: 1px solid var(--app-accent);
  box-shadow: 0 4px 20px rgba(0, 0, 0, 0.4), 0 0 15px rgba(56, 189, 248, 0.15);
  white-space: normal;
  width: max-content;
  max-width: 280px;
  z-index: 1000;
  opacity: 0;
  visibility: hidden;
  transition: opacity 0.2s ease, visibility 0.2s ease;
  pointer-events: none;
  text-align: left;
}
.template-help[data-tooltip]::after {
  content: '';
  position: absolute;
  bottom: calc(100% + 2px);
  left: 50%;
  transform: translateX(-50%);
  border: 6px solid transparent;
  border-top-color: var(--app-accent);
  z-index: 1001;
  opacity: 0;
  visibility: hidden;
  transition: opacity 0.2s ease, visibility 0.2s ease;
}
.template-help[data-tooltip]:hover::before,
.template-help[data-tooltip]:hover::after,
.template-help[data-tooltip]:focus::before,
.template-help[data-tooltip]:focus::after {
  opacity: 1;
  visibility: visible;
}
.template-help:focus {
  outline: 2px solid rgba(56, 189, 248, 0.65);
  outline-offset: 2px;
}
.template-library-chip-list {
  display: flex;
  flex-wrap: wrap;
  gap: 0.5rem;
}
.template-chip-btn {
  border: 1px solid rgba(148, 163, 184, 0.35);
  border-radius: 999px;
  padding: 0.32rem 0.75rem;
  background: rgba(15, 23, 42, 0.45);
  color: #cbd5e1;
  cursor: pointer;
  transition: border-color 0.16s ease, color 0.16s ease, background 0.16s ease;
}
.template-chip-btn:hover {
  border-color: #7dd3fc;
  color: #f8fafc;
}
.template-chip-btn.active {
  border-color: #38bdf8;
  background: rgba(56, 189, 248, 0.14);
  color: #38bdf8;
}
.template-grid-header,
.template-grid-row {
  grid-template-columns: 0.9fr 0.9fr 0.6fr 1fr 0.8fr 1.2fr;
}
.template-grid-row span {
  color: #e2e8f0;
}
.template-anchor-inputs {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 0.35rem;
}
.template-anchor-inputs input {
  width: 100%;
}
.template-export-actions {
  justify-content: flex-end;
}
.template-export-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
  gap: 0.9rem;
}
.template-export-card {
  border: 1px solid rgba(148, 163, 184, 0.2);
  border-radius: 12px;
  padding: 0.75rem;
  background: rgba(15, 23, 42, 0.5);
  display: flex;
  flex-direction: column;
  gap: 0.5rem;
}
.template-export-card h5 {
  margin: 0;
  color: #cbd5e1;
}
.template-export-textarea {
  width: 100%;
  min-height: 260px;
  resize: vertical;
  border-radius: 10px;
  border: 1px solid rgba(148, 163, 184, 0.28);
  background: rgba(2, 6, 23, 0.72);
  color: #e2e8f0;
  padding: 0.75rem;
  font-family: 'JetBrains Mono', 'Courier New', monospace;
  font-size: 0.82rem;
  line-height: 1.45;
}
.ghost-btn {
  background: transparent;
  color: #38bdf8;
  border: 1px solid rgba(56, 189, 248, 0.4);
  border-radius: 10px;
  padding: 0.35rem 0.75rem;
  cursor: pointer;
}
.ghost-btn:hover {
  border-color: #7dd3fc;
}
.ghost-btn:disabled {
  opacity: 0.5;
  cursor: not-allowed;
}
.template-danger-btn {
  color: #fda4af;
  border-color: rgba(244, 63, 94, 0.35);
}
.template-danger-btn:hover:not(:disabled) {
  border-color: #fb7185;
}
.stats-selector {
  display: flex;
  align-items: center;
  gap: 0.5rem;
  margin-bottom: 0.75rem;
}
.eval-stats-summary {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(120px, 1fr));
  gap: 0.5rem;
  margin-bottom: 0.75rem;
}
.stat-chip {
  padding: 0.75rem;
  border-radius: 12px;
  background: rgba(15, 23, 42, 0.65);
  border: 1px solid rgba(148, 163, 184, 0.2);
  display: flex;
  flex-direction: column;
  gap: 0.2rem;
}
.stat-chip span {
  color: #94a3b8;
  font-size: 0.85rem;
}
.stat-chip strong {
  color: #e2e8f0;
  font-size: 1.05rem;
}
.shot-chart-wrapper {
  border: 1px solid rgba(148, 163, 184, 0.2);
  border-radius: 14px;
  background: rgba(15, 23, 42, 0.55);
  padding: 0.75rem;
  margin-bottom: 1rem;
}
.shot-chart {
  width: 100%;
  max-width: 420px;
  height: 280px;
}
.shot-chart-legend {
  margin-top: 0.35rem;
  color: #cbd5e1;
  font-size: 0.85rem;
  display: flex;
  align-items: center;
  gap: 0.35rem;
}
.legend-dot {
  display: inline-block;
  width: 10px;
  height: 10px;
  border-radius: 50%;
  background: #22c55e;
}
.legend-dot.made {
  background: #22c55e;
}
.per-player-stats {
  margin-top: 0.75rem;
}
.per-player-table-scroll {
  width: 100%;
  overflow-x: auto;
  border: 1px solid rgba(148, 163, 184, 0.18);
  border-radius: 8px;
}
.per-player-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 0.9rem;
}
.per-player-table th,
.per-player-table td {
  padding: 0.45rem 0.6rem;
  border-bottom: 1px solid rgba(148, 163, 184, 0.2);
}
.per-player-table th {
  text-align: left;
  color: #cbd5e1;
}
.per-player-table td {
  color: #e2e8f0;
}
.eval-box-score-table {
  min-width: 1580px;
  font-size: 0.82rem;
}
.eval-box-score-table th,
.eval-box-score-table td {
  white-space: nowrap;
  text-align: center;
}
.eval-box-score-table th:first-child,
.eval-box-score-table td:first-child {
  position: sticky;
  left: 0;
  z-index: 2;
  min-width: 130px;
  text-align: left;
  background: #101a2b;
}
.eval-box-score-table thead th:first-child {
  z-index: 4;
}
.eval-box-score-table .column-groups th {
  color: #7dd3fc;
  text-align: center;
  border-bottom-color: rgba(125, 211, 252, 0.35);
}
.eval-box-score-table .team-cell.player-team {
  color: #60a5fa;
}
.eval-box-score-table .team-cell.ai-team {
  color: #fb7185;
}
.eval-box-score-table .skill-cell.offense-skill {
  background: rgba(59, 130, 246, 0.07);
}
.eval-box-score-table .skill-cell.defense-skill {
  background: rgba(244, 63, 94, 0.07);
}
.eval-box-score-table .skill-cell.shared-skill {
  background: rgba(250, 204, 21, 0.07);
}

.group-steal td:first-child { background-color: rgba(251, 113, 133, 0.08); }

.pass-lab-shell {
  display: flex;
  flex-direction: column;
  gap: 1rem;
}

.pass-lab-header {
  display: flex;
  align-items: flex-start;
  justify-content: space-between;
  gap: 1rem;
  border-bottom: 1px solid var(--app-panel-border);
  padding-bottom: 0.75rem;
}

.pass-lab-header h5 {
  margin-bottom: 0.35rem;
  border-bottom: none;
  padding-bottom: 0;
}

.pass-lab-actions {
  display: flex;
  flex-wrap: wrap;
  gap: 0.5rem;
  justify-content: flex-end;
}

.pass-lab-layout {
  display: grid;
  grid-template-columns: minmax(460px, 1.25fr) minmax(340px, 0.75fr);
  gap: 1rem;
  align-items: start;
}


.pass-lab-main-board-mode {
  grid-template-columns: minmax(240px, 0.45fr) minmax(420px, 1fr);
}

.pass-lab-board-note {
  border: 1px solid rgba(56, 189, 248, 0.24);
  border-radius: 12px;
  background: rgba(8, 47, 73, 0.18);
  padding: 0.85rem;
  color: var(--app-text-muted);
}

.pass-lab-board-note h5 {
  margin-bottom: 0.45rem;
  border-bottom: none;
  padding-bottom: 0;
}

.pass-lab-board-note p {
  margin: 0;
  line-height: 1.35;
}

.pass-lab-board-panel {
  min-width: 0;
  min-height: 620px;
  border: 1px solid rgba(148, 163, 184, 0.22);
  border-radius: 14px;
  background: rgba(2, 6, 23, 0.34);
  overflow: hidden;
}

.pass-lab-board-panel :deep(.game-board-container.minimal-chrome) {
  min-height: 620px;
  padding: 0.35rem;
}

.pass-lab-board-panel :deep(.board-svg) {
  max-height: 680px;
}

.pass-lab-side-panel {
  display: flex;
  flex-direction: column;
  gap: 0.85rem;
  min-width: 0;
}

.pass-lab-control-card {
  border: 1px solid rgba(148, 163, 184, 0.2);
  border-radius: 12px;
  background: rgba(15, 23, 42, 0.52);
  padding: 0.85rem;
}

.pass-lab-control-card h5 {
  margin: 0 0 0.65rem 0;
  padding-bottom: 0.45rem;
}

.pass-lab-form-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 0.75rem;
  margin-bottom: 0.75rem;
}

.pass-lab-form-row select,
.pass-lab-param-grid input {
  border: 1px solid var(--app-panel-border);
  border-radius: 7px;
  background: rgba(13, 20, 38, 0.88);
  color: var(--app-text);
  padding: 0.35rem 0.45rem;
}

.pass-lab-form-row select {
  min-width: 145px;
}

.pass-lab-checkbox-row {
  display: inline-flex;
  align-items: center;
  gap: 0.45rem;
  color: var(--app-text);
  margin-bottom: 0.75rem;
}

.pass-lab-param-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 0.65rem;
}

.pass-lab-param-grid label {
  display: flex;
  flex-direction: column;
  gap: 0.25rem;
  color: var(--app-text-muted);
  font-size: 0.82rem;
}

.pass-lab-param-label {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 0.45rem;
  min-height: 18px;
}

.pass-lab-param-label code {
  color: var(--app-accent);
  font-size: 0.75rem;
  font-weight: 700;
  background: rgba(56, 189, 248, 0.08);
  border: 1px solid rgba(56, 189, 248, 0.18);
  border-radius: 999px;
  padding: 0.05rem 0.32rem;
}

.pass-lab-param-help {
  flex: 0 0 auto;
  margin-left: 0;
}


.pass-lab-param-grid input {
  width: 100%;
  color: var(--app-text);
}

.pass-lab-summary-grid {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 0.5rem;
}

.pass-lab-summary-grid > div {
  border: 1px solid rgba(148, 163, 184, 0.16);
  border-radius: 10px;
  background: rgba(2, 6, 23, 0.25);
  padding: 0.55rem;
  display: flex;
  flex-direction: column;
  gap: 0.15rem;
}

.pass-lab-summary-grid span {
  color: var(--app-text-muted);
  font-size: 0.72rem;
  text-transform: uppercase;
  letter-spacing: 0.04em;
}

.pass-lab-summary-grid strong {
  color: var(--app-text);
  font-size: 0.95rem;
}

.pass-lab-results-card {
  min-height: 0;
}

.pass-lab-table-wrap {
  overflow-x: auto;
}

.pass-lab-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 0.86rem;
}

.pass-lab-table th,
.pass-lab-table td {
  padding: 0.45rem 0.5rem;
  border-bottom: 1px solid rgba(148, 163, 184, 0.18);
  text-align: left;
  vertical-align: top;
}

.pass-lab-table th {
  color: var(--app-text-muted);
  font-weight: 700;
}

.pass-lab-table tr:last-child td {
  border-bottom: none;
}

.pass-lab-chip {
  display: inline-flex;
  margin-left: 0.35rem;
  padding: 0.05rem 0.35rem;
  border-radius: 999px;
  background: rgba(56, 189, 248, 0.14);
  color: var(--app-accent);
  font-size: 0.68rem;
  text-transform: uppercase;
  letter-spacing: 0.04em;
}

.risk-cell {
  color: #fb7185;
  font-weight: 700;
}

.safe-cell {
  color: #34d399;
  font-weight: 700;
}

.pass-lab-param-section {
  margin-top: 0.85rem;
}

.pass-lab-section-title {
  color: #cbd5e1;
  font-size: 0.78rem;
  font-weight: 700;
  letter-spacing: 0.06em;
  margin-bottom: 0.55rem;
  text-transform: uppercase;
}

.pass-lab-help-text {
  color: var(--app-text-muted);
  font-size: 0.82rem;
  line-height: 1.4;
  margin: 0 0 0.65rem 0;
}

.pass-lab-components {
  min-width: 150px;
  white-space: nowrap;
}

.pass-lab-equations-card {
  border-color: rgba(56, 189, 248, 0.22);
  background: linear-gradient(180deg, rgba(8, 47, 73, 0.2), rgba(15, 23, 42, 0.52));
}

.pass-lab-equation-list {
  display: flex;
  flex-direction: column;
  gap: 0.45rem;
}

.math-line {
  border: 1px solid rgba(148, 163, 184, 0.16);
  border-radius: 8px;
  background: rgba(2, 6, 23, 0.42);
  color: #e2e8f0;
  font-family: 'Times New Roman', Georgia, serif;
  font-size: 1.9rem;
  line-height: 1.5;
  overflow-x: auto;
  padding: 0.7rem 0.85rem;
  white-space: nowrap;
}

@media (max-width: 1100px) {
  .pass-lab-layout {
    grid-template-columns: 1fr;
  }
}

.no-data {
  text-align: center;
  padding: 2rem;
  color: var(--app-text-muted);
  font-style: italic;
}
</style> 
