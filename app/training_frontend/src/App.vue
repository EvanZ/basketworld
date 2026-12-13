<script setup>
import { computed, onBeforeUnmount, onMounted, ref, watch } from 'vue'
import { api } from './api'
import {
  eloSparklineCoordinates,
  eloSparklinePoints,
  eloWarningMessages,
  fitLogElo,
  latestEloGainPerThousandUpdates,
  nextEloEvaluation,
  prepareEloSeries,
} from './elo'
import {
  estimateRemainingTrainingSeconds,
  remainingTrainingTimeCaption,
} from './runTiming'
import {
  continuationHistoricalEvalSchedule as buildContinuationHistoricalEvalSchedule,
  historicalEvalUpdatesForTarget,
  parseHistoricalEvalUpdates,
  savedHistoricalEvalUpdates,
} from './configEditing'
import { launchGitCommit, launchWorktreeState } from './runProvenance'
import { pfspRows, metricDefinition } from './pfsp'
import { isLegacyLayupMetric, metricPickerCatalog, scoringMetricGroup } from './scoringMetrics'
import OpponentUsageChart from './OpponentUsageChart.vue'
import EvolvingOpponentTable from './EvolvingOpponentTable.vue'
import { downloadChartPng } from './chartPng'
import LeagueManager from './LeagueManager.vue'
import LeagueSelector from './LeagueSelector.vue'
import RosterMatchmaking from './RosterMatchmaking.vue'
import ExploiterExperiment from './ExploiterExperiment.vue'

const defaultConfig = () => ({
  name: `halfcourt-${new Date().toISOString().slice(0, 10)}`,
  preset: 'halfcourt_multi_possession',
  mlflow_tracking_uri: 'http://localhost:5000',
  mlflow_experiment_name: 'halfcourt_multi_possessions',
  num_updates: 5000,
  policy_seed: 0,
  historical_eval_updates: null,
  historical_eval_episodes: 200,
  possession_limit_start: 1,
  possession_limit_end: 25,
  possession_limit_ramp_updates: 5000,
  made_basket_restart_mode: 'check',
  check_deadline_steps: 5,
  check_setup_steps: 5,
  check_clearance: 0,
  random_check_location: false,
  require_all_offense_clear: false,
  multi_possession_use_inbounds: true,
  overrides: {},
  roster_matchmaking: 'uniform',
  roster_pfsp_exponent: 1.0,
  roster_pfsp_epsilon: 0.10,
  roster_pfsp_half_life_updates: 500,
  roster_pfsp_max_effective_games: 256,
  roster_source: 'random',
  league_team_probability: 0.75,
  league_reference: null,
})

const PIN_STORAGE_KEY = 'basketworld.training.pinned-configs.v1'
const PIN_MIGRATION_KEY = 'basketworld.training.pinned-configs.migration.v1'
const PIN_MIGRATION_VERSION = 'evolving-opponents-visible-v13'
const MIGRATED_PINNED_FIELDS = [
  'train_opponents',
  'opponent_snapshot_every_updates',
  'opponent_pool_size',
  'opponent_pool_sampling',
  'roster_pfsp_exponent',
  'opponent_pfsp_exponent',
  'opponent_pfsp_alpha',
  'opponent_pfsp_epsilon',
  'entropy_decay_updates',
  'attention_num_layers',
  'team_action_mode',
  'offense_action_order',
  'defense_action_order',
  'rim_protection_enabled',
  'contested_shooting_enabled',
  'shot_contest_skill_mean',
  'shot_contest_skill_std',
  'shot_contest_skill_effect_weight',
  'random_check_location',
  'require_all_offense_clear',
  'prefer_higher_percentage_shot',
]
const METRIC_STORAGE_KEY = 'basketworld.training.sparkline-metrics.v1'
const MAX_SELECTED_METRICS = 16
const DEFAULT_METRICS = [
  'jax/train/train_loop_steps_per_sec',
  'jax/train/total_loss',
  'jax/train/policy_loss',
  'jax/train/value_loss',
  'jax/train/entropy_coef',
  'jax/train/intent_disc_auc_ovr_macro_holdout',
  'jax/train/mean_completed_episode_length',
  'jax/train/learner_points_scored_per_completed_game',
  'jax/train/learner_points_allowed_per_completed_game',
  'jax/train/learner_points_scored_per_completed_offensive_possession',
  'jax/train/learner_points_allowed_per_completed_defensive_possession',
  'jax/train/learner_completed_game_win_score',
  'jax/train/completed_game_count',
  'jax/train/truncated_game_count',
]
const DEFAULT_PINNED_FIELDS = [
  'train_opponents',
  'opponent_snapshot_every_updates',
  'opponent_pool_size',
  'opponent_pool_sampling',
  'roster_pfsp_exponent',
  'opponent_pfsp_exponent',
  'opponent_pfsp_alpha',
  'opponent_pfsp_epsilon',
  'mlflow_run_name',
  'mlflow_experiment_name',
  'num_updates',
  'entropy_decay_updates',
  'rim_protection_enabled',
  'contested_shooting_enabled',
  'shot_contest_skill_mean',
  'shot_contest_skill_std',
  'shot_contest_skill_effect_weight',
  'policy_seed',
  'attention_num_layers',
  'team_action_mode',
  'offense_action_order',
  'defense_action_order',
  'multi_possession_limit_start',
  'multi_possession_limit_end',
  'multi_possession_limit_ramp_updates',
  'historical_eval_episodes',
  'made_basket_restart_mode',
  'check_deadline_steps',
  'check_setup_steps',
  'check_clearance',
  'random_check_location',
  'require_all_offense_clear',
  'prefer_higher_percentage_shot',
  'multi_possession_use_inbounds',
]
const APP_CONFIG_KEYS = {
  roster_pfsp_exponent: 'roster_pfsp_exponent',
  mlflow_run_name: 'name',
  mlflow_experiment_name: 'mlflow_experiment_name',
  num_updates: 'num_updates',
  policy_seed: 'policy_seed',
  historical_eval_updates: 'historical_eval_updates',
  historical_eval_episodes: 'historical_eval_episodes',
  multi_possession_limit: 'possession_limit_end',
  multi_possession_limit_start: 'possession_limit_start',
  multi_possession_limit_end: 'possession_limit_end',
  multi_possession_limit_ramp_updates: 'possession_limit_ramp_updates',
  multi_possession_use_inbounds: 'multi_possession_use_inbounds',
  made_basket_restart_mode: 'made_basket_restart_mode',
  check_deadline_steps: 'check_deadline_steps',
  check_setup_steps: 'check_setup_steps',
  check_clearance: 'check_clearance',
  random_check_location: 'random_check_location',
  require_all_offense_clear: 'require_all_offense_clear',
}

function loadPinnedConfigNames() {
  try {
    const stored = JSON.parse(window.localStorage.getItem(PIN_STORAGE_KEY))
    const pinned = Array.isArray(stored)
      ? [...new Set(stored.filter((name) => typeof name === 'string'))]
      : [...DEFAULT_PINNED_FIELDS]
    if (window.localStorage.getItem(PIN_MIGRATION_KEY) !== PIN_MIGRATION_VERSION) {
      for (const name of MIGRATED_PINNED_FIELDS) {
        if (!pinned.includes(name)) pinned.push(name)
      }
      window.localStorage.setItem(PIN_STORAGE_KEY, JSON.stringify(pinned))
      window.localStorage.setItem(PIN_MIGRATION_KEY, PIN_MIGRATION_VERSION)
    }
    return pinned
  } catch {
    return [...DEFAULT_PINNED_FIELDS]
  }
}

function loadSelectedMetricNames() {
  try {
    const stored = JSON.parse(window.localStorage.getItem(METRIC_STORAGE_KEY))
    return Array.isArray(stored)
      ? [...new Set(stored.filter((name) => typeof name === 'string'))].slice(0, MAX_SELECTED_METRICS)
      : [...DEFAULT_METRICS]
  } catch {
    return [...DEFAULT_METRICS]
  }
}

const runs = ref([])
const loadingRuns = ref(false)
const runsLoaded = ref(false)
const runStatusFilter = ref('all')
const runStatuses = ['queued', 'starting', 'running', 'pausing', 'paused', 'stopping', 'stopped', 'completed', 'failed']
const filteredRuns = computed(() => runs.value.filter((run) =>
  !run.provenance?.exploiter_experiment &&
  (runStatusFilter.value === 'all' || run.status === runStatusFilter.value)))
const selected = ref(null)
const config = ref(defaultConfig())
const configInputDrafts = ref({})
const historicalEvalScheduleSource = ref({
  updates: config.value.historical_eval_updates,
  target: config.value.num_updates,
})
const preview = ref(null)
const configSchema = ref([])
const configSearch = ref('')
const runConfigSearch = ref('')
const showFrozenConfigs = ref(false)
const showInternalConfigs = ref(false)
const pinnedConfigNames = ref(loadPinnedConfigNames())
const mlflowRunId = ref('')
const copiedMlflowRunId = ref(false)
const importingMlflow = ref(false)
const importResult = ref(null)
const loading = ref(false)
const launching = ref(false)
const error = ref('')
const logs = ref('')
const availableMetrics = ref([])
const pfspOpponents = computed(() => pfspRows(availableMetrics.value))
const selectedMetricNames = ref(loadSelectedMetricNames())
const metricSeries = ref({})
const metricToAdd = ref('')
const metricPickerOpen = ref(false)
const metricsLoading = ref(false)
const metricsError = ref('')
const eloSummary = ref(null)
const eloLoading = ref(false)
const eloError = ref('')
const activeView = ref('runs')
let refreshTimer = null
let previewTimer = null
let previewRequest = 0
let metricRefreshTimer = null
let lastMetricCatalogAt = 0

const activeRun = computed(() => runs.value.find((run) =>
  ['starting', 'running', 'pausing', 'stopping'].includes(run.status)
))
const workerSlot = ref(null)
const activeWorker = computed(() => workerSlot.value || activeRun.value)
const canPause = computed(() => selected.value?.status === 'running')
const canResume = computed(() => selected.value?.status === 'paused')
const canRecover = computed(() => ['stopped', 'failed'].includes(selected.value?.status))
const resumeHistoricalEvalUpdates = ref('')
const resumeEntropyCoefficient = ref('')
const resumeEntropyError = computed(() => {
  const value = String(resumeEntropyCoefficient.value).trim()
  return value && (!Number.isFinite(Number(value)) || Number(value) < 0) ? 'Enter a nonnegative finite entropy coefficient.' : ''
})
const resumeHistoricalEvalInput = computed(() => parseHistoricalEvalUpdates(resumeHistoricalEvalUpdates.value))
const resumeHistoricalEvalSchedule = computed(() => {
  const existing = savedHistoricalEvalUpdates(selected.value)
  if (resumeHistoricalEvalInput.value.error) {
    return { updates: existing, error: resumeHistoricalEvalInput.value.error }
  }
  return buildContinuationHistoricalEvalSchedule(
    existing,
    resumeHistoricalEvalInput.value.updates,
    Number(selected.value?.current_update) || 0,
    Number(selected.value?.target_updates) || 0,
  )
})
const continuationUpdates = ref(10000)
const continuationHistoricalEvalUpdates = ref('')
const continuationTarget = computed(() => {
  const currentUpdate = Number(selected.value?.current_update) || 0
  const targetUpdates = Number(selected.value?.target_updates) || 0
  const additionalUpdates = Number(continuationUpdates.value)
  if (!Number.isInteger(additionalUpdates) || additionalUpdates < 1) return null
  return Math.max(currentUpdate, targetUpdates) + additionalUpdates
})
const continuationPreviousTarget = computed(() => Math.max(
  Number(selected.value?.current_update) || 0,
  Number(selected.value?.target_updates) || 0,
))
const continuationExistingHistoricalEvalUpdates = computed(() => {
  const updates = savedHistoricalEvalUpdates(selected.value)
  return [...new Set(updates.filter((update) => Number.isSafeInteger(update) && update > 0))]
    .sort((left, right) => left - right)
})
const continuationHistoricalEvalInput = computed(() => (
  parseHistoricalEvalUpdates(continuationHistoricalEvalUpdates.value)
))
const continuationHistoricalEvalSchedule = computed(() => {
  if (continuationHistoricalEvalInput.value.error) {
    return {
      updates: continuationExistingHistoricalEvalUpdates.value,
      error: continuationHistoricalEvalInput.value.error,
    }
  }
  return buildContinuationHistoricalEvalSchedule(
    continuationExistingHistoricalEvalUpdates.value,
    continuationHistoricalEvalInput.value.updates,
    continuationPreviousTarget.value,
    continuationTarget.value,
  )
})
const canContinue = computed(() => (
  selected.value?.status === 'completed'
  && !activeWorker.value
  && continuationTarget.value !== null
  && continuationTarget.value <= 1_000_000
  && !continuationHistoricalEvalSchedule.value.error
))
const canRestart = computed(() => ['paused', 'stopped', 'failed', 'completed'].includes(selected.value?.status)
  && !selected.value?.provenance?.exploiter_experiment)
const restartRequest = ref(null)
const canCheckpoint = computed(() => selected.value?.status === 'running')
const canStop = computed(() => ['starting', 'running', 'pausing'].includes(selected.value?.status))
const provenanceComparison = computed(() => selected.value?.provenance_comparison || null)
const filteredConfigSchema = computed(() => {
  const query = configSearch.value.trim().toLowerCase()
  return configSchema.value.filter((field) => {
    if (field.frozen && !showFrozenConfigs.value) return false
    if (field.internal && !showInternalConfigs.value && !Object.prototype.hasOwnProperty.call(APP_CONFIG_KEYS, field.name)) return false
    return !query || [field.name, field.help, field.category, field.type]
      .some((value) => String(value || '').toLowerCase().includes(query))
  })
})
const pinnedConfigFields = computed(() => pinnedConfigNames.value
  .map((name) => configSchema.value.find((field) => field.name === name))
  .filter(Boolean))
const filteredRunConfig = computed(() => {
  const query = runConfigSearch.value.trim().toLowerCase()
  const fields = selected.value?.resolved_config || []
  if (!query) return fields
  return fields.filter((field) => [
    field.name,
    field.help,
    field.category,
    field.type,
    JSON.stringify(field.value),
  ].some((value) => String(value || '').toLowerCase().includes(query)))
})
const selectableMetrics = computed(() => metricPickerCatalog(availableMetrics.value))
const availableMetricNames = computed(() => new Set(selectableMetrics.value.map((metric) => metric.name)))
const loggedMetricNames = computed(() => new Set(availableMetrics.value.map((metric) => metric.name)))
const showScoringDiagnostics = ref(false)
const addableMetrics = computed(() => selectableMetrics.value.filter((metric) =>
  !selectedMetricNames.value.includes(metric.name) && (showScoringDiagnostics.value ||
    (!isLegacyLayupMetric(metric.name) &&
      !['Roster and opening-possession diagnostics', 'Legacy scoring (schema 1)'].includes(scoringMetricGroup(metric.name))))))
const metricPickerResults = computed(() => {
  const query = metricToAdd.value.trim().toLowerCase()
  return addableMetrics.value
    .filter((metric) => !query || metric.name.toLowerCase().includes(query) || metricLabel(metric.name).toLowerCase().includes(query))
    .slice(0, 60)
})
const metricCards = computed(() => selectedMetricNames.value.map((name) => ({
  name,
  points: metricSeries.value[name] || [],
  available: loggedMetricNames.value.has(name),
})))
const metricCardGroups = computed(() => {
  const order = ['Learner scoring', 'Learner evaluation', 'Self-play behavior', 'Opponent comparisons', 'RL health and other diagnostics', 'Roster and opening-possession diagnostics', 'Legacy scoring (schema 1)']
  return order.map(name => ({ name, metrics: metricCards.value.filter(metric => scoringMetricGroup(metric.name) === name) })).filter(group => group.metrics.length)
})
const eloPoints = computed(() => prepareEloSeries(eloSummary.value))
const eloPlotPoints = computed(() => eloSparklineCoordinates(eloPoints.value))
const latestElo = computed(() => eloPoints.value[eloPoints.value.length - 1] || null)
const nextEloUpdate = computed(() => nextEloEvaluation(eloSummary.value, selected.value))
const eloWarnings = computed(() => eloWarningMessages(eloSummary.value))
const eloLogFit = computed(() => fitLogElo(eloPoints.value))
const recentEloGainPerThousand = computed(() => latestEloGainPerThousandUpdates(eloPoints.value))
const estimatedRemainingSeconds = computed(() => estimateRemainingTrainingSeconds(selected.value))
const estimatedRemainingCaption = computed(() => remainingTrainingTimeCaption(
  selected.value,
  estimatedRemainingSeconds.value,
))

const applicationConfigValues = computed(() => ({
  roster_matchmaking: config.value.roster_matchmaking,
  roster_pfsp_exponent: config.value.roster_pfsp_exponent,
  roster_pfsp_epsilon: config.value.roster_pfsp_epsilon,
  roster_pfsp_half_life_updates: config.value.roster_pfsp_half_life_updates,
  roster_pfsp_max_effective_games: config.value.roster_pfsp_max_effective_games,
  roster_source: config.value.roster_source,
  league_team_probability: config.value.league_team_probability,
  num_updates: config.value.num_updates,
  policy_seed: config.value.policy_seed,
  historical_eval_updates: config.value.historical_eval_updates,
  historical_eval_episodes: config.value.historical_eval_episodes,
  mlflow_run_name: config.value.name,
  mlflow_experiment_name: config.value.mlflow_experiment_name,
  run_train_loop: true,
  log_mlflow: true,
  enable_multi_possession: true,
  multi_possession_limit: config.value.possession_limit_end,
  multi_possession_limit_start: config.value.possession_limit_start,
  multi_possession_limit_end: config.value.possession_limit_end,
  multi_possession_limit_ramp_updates: config.value.possession_limit_ramp_updates,
  multi_possession_use_inbounds: config.value.multi_possession_use_inbounds,
  made_basket_restart_mode: config.value.made_basket_restart_mode,
  check_deadline_steps: config.value.check_deadline_steps,
  check_setup_steps: config.value.check_setup_steps,
  check_clearance: config.value.check_clearance,
  random_check_location: config.value.random_check_location,
  require_all_offense_clear: config.value.require_all_offense_clear,
}))

function formatDate(value) {
  return value ? new Date(value).toLocaleString() : '—'
}

function formatUpdates(updates) {
  return updates.length
    ? updates.map((update) => `U${update.toLocaleString()}`).join(', ')
    : 'None'
}

function formatDuration(totalSeconds) {
  const seconds = Math.max(0, Math.floor(Number(totalSeconds) || 0))
  const days = Math.floor(seconds / 86400)
  const hours = Math.floor((seconds % 86400) / 3600)
  const minutes = Math.floor((seconds % 3600) / 60)
  const remainder = seconds % 60
  const clock = [hours, minutes, remainder].map((value) => String(value).padStart(2, '0')).join(':')
  return days ? `${days}d ${clock}` : clock
}

function shortCommit(provenance) {
  const commit = provenance?.commit_sha
  return typeof commit === 'string' && commit ? commit.slice(0, 12) : 'unavailable'
}

function formatRunConfigValue(value) {
  if (typeof value === 'string') return value || '""'
  const serialized = JSON.stringify(value)
  return serialized === undefined ? String(value) : serialized
}

async function copyMlflowRunId(runId) {
  if (!runId) return
  try {
    if (navigator.clipboard?.writeText) {
      await navigator.clipboard.writeText(runId)
    } else {
      const textarea = document.createElement('textarea')
      textarea.value = runId
      textarea.style.position = 'fixed'
      textarea.style.opacity = '0'
      document.body.appendChild(textarea)
      textarea.select()
      const copied = document.execCommand('copy')
      textarea.remove()
      if (!copied) throw new Error('Clipboard copy was rejected')
    }
    copiedMlflowRunId.value = true
    window.setTimeout(() => { copiedMlflowRunId.value = false }, 1600)
  } catch (cause) {
    error.value = `Could not copy the MLflow run ID: ${cause.message}`
  }
}

function metricLabel(name) {
  return name.replace(/^jax\/(train|eval(?:_deploy|_offense|_defense|_historical)?)\//, '')
    .replaceAll('_esv', '_expected_shot_value').replaceAll('_', ' ')
}

function formatMetricValue(value) {
  if (!Number.isFinite(value)) return '—'
  const absolute = Math.abs(value)
  if ((absolute > 0 && absolute < 0.001) || absolute >= 100000) return value.toExponential(2)
  return value.toLocaleString(undefined, { maximumFractionDigits: absolute < 10 ? 4 : 2 })
}

function formatElo(value) {
  return Number.isFinite(Number(value)) ? Math.round(Number(value)).toLocaleString() : '—'
}

function eloBadgeTitle(badge) {
  if (badge?.status === 'unavailable') return badge.error || 'Historical Elo is unavailable.'
  if (badge?.status !== 'ready') return 'Waiting for completed historical evaluation matchups.'
  return [
    `Latest deterministic historical Elo, measured at update ${badge.update}. Ratings are relative to checkpoints within this run.`,
    ...(badge.warnings || []),
  ].join('\n')
}

function formatEloDelta(value) {
  const numeric = Number(value)
  if (!Number.isFinite(numeric)) return '—'
  return `${numeric >= 0 ? '+' : ''}${Math.round(numeric).toLocaleString()}`
}

function metricStats(points) {
  if (!points.length) return { latest: null, min: null, max: null, step: null }
  const values = points.map((point) => point.value)
  const latest = points[points.length - 1]
  return {
    latest: latest.value,
    min: Math.min(...values),
    max: Math.max(...values),
    step: latest.step,
  }
}

async function downloadMetricChart(event, metric) {
  const stats = metricStats(metric.points)
  try {
    await downloadChartPng(event.currentTarget.closest('.sparkline-card')?.querySelector('svg'), {
      title: metricLabel(metric.name), subtitle: `${selected.value?.name || 'Training run'} · ${metric.name}`,
      footer: `Step ${metric.points[0].step.toLocaleString()}–${stats.step.toLocaleString()} · Latest ${formatMetricValue(stats.latest)} · Min ${formatMetricValue(stats.min)} · Max ${formatMetricValue(stats.max)}`,
      filename: `${selected.value?.name || 'run'}-${metric.name}`,
    })
  } catch (err) { alert(`Could not download graph: ${err.message}`) }
}

async function downloadEloChart(event) {
  const svg = event.currentTarget.closest('.elo-panel')?.querySelector('.elo-sparkline')
  const rect = svg?.getBoundingClientRect()
  try {
    await downloadChartPng(svg, {
      title: 'Deterministic checkpoint Elo', subtitle: selected.value?.name || 'Training run',
      footer: `Updates U${eloPoints.value[0].update.toLocaleString()}–U${latestElo.value.update.toLocaleString()} · Latest Elo ${formatElo(latestElo.value.elo_rating)}`,
      annotations: eloPlotPoints.value.map(point => ({ x: point.x / 420 * rect.width, y: point.y / 112 * rect.height, below: point.y < 34, text: formatElo(point.elo_rating) })),
      filename: `${selected.value?.name || 'run'}-checkpoint-elo`,
    })
  } catch (err) { alert(`Could not download graph: ${err.message}`) }
}

function sparklinePoints(points) {
  if (!points.length) return ''
  const width = 300
  const height = 82
  const padding = 4
  const values = points.map((point) => point.value)
  const min = Math.min(...values)
  const max = Math.max(...values)
  const span = max - min
  return points.map((point, index) => {
    const x = points.length === 1
      ? width / 2
      : padding + (index / (points.length - 1)) * (width - padding * 2)
    const y = span === 0
      ? height / 2
      : padding + (1 - (point.value - min) / span) * (height - padding * 2)
    return `${x.toFixed(2)},${y.toFixed(2)}`
  }).join(' ')
}

function addMetric() {
  const name = metricToAdd.value.trim()
  if (!name || !availableMetricNames.value.has(name) || selectedMetricNames.value.includes(name)) return
  if (selectedMetricNames.value.length >= MAX_SELECTED_METRICS) {
    metricsError.value = `You can pin up to ${MAX_SELECTED_METRICS} metrics.`
    return
  }
  selectedMetricNames.value = [...selectedMetricNames.value, name]
  metricToAdd.value = ''
  metricPickerOpen.value = false
  metricsError.value = ''
}

function chooseMetric(name) {
  metricToAdd.value = name
  addMetric()
  metricPickerOpen.value = false
}

function closeMetricPicker() {
  window.setTimeout(() => {
    metricPickerOpen.value = false
  }, 120)
}

function removeMetric(name) {
  selectedMetricNames.value = selectedMetricNames.value.filter((metric) => metric !== name)
}

async function loadMetrics({ refreshCatalog = false } = {}) {
  const run = selected.value
  if (!run?.id || !run.mlflow_run_id || metricsLoading.value) return
  const runId = run.id
  metricsLoading.value = true
  metricsError.value = ''
  try {
    const shouldRefreshCatalog = (
      refreshCatalog
      || !availableMetrics.value.length
      || Date.now() - lastMetricCatalogAt > 30000
    )
    if (shouldRefreshCatalog) {
      const catalog = await api.getMetricCatalog(runId)
      if (selected.value?.id !== runId) return
      availableMetrics.value = catalog.metrics || []
      lastMetricCatalogAt = Date.now()
    }
    const histories = await api.getMetricHistories(runId, selectedMetricNames.value)
    if (selected.value?.id === runId) metricSeries.value = histories.series || {}
  } catch (cause) {
    if (selected.value?.id === runId) metricsError.value = cause.message
  } finally {
    metricsLoading.value = false
  }
}

async function loadHistoricalElo() {
  const runId = selected.value?.id
  if (!runId || eloLoading.value) return
  eloLoading.value = true
  eloError.value = ''
  try {
    const result = await api.getHistoricalElo(runId)
    if (selected.value?.id === runId) eloSummary.value = result
  } catch (cause) {
    if (selected.value?.id === runId) eloError.value = cause.message
  } finally {
    eloLoading.value = false
  }
}

function progress(run) {
  if (!run?.target_updates) return 0
  return Math.min(100, (run.current_update / run.target_updates) * 100)
}

function configHelp(name, fallback = '') {
  const field = configSchema.value.find((candidate) => candidate.name === name)
  if (!field) return fallback
  const rule = checkRuleNote(name)
  return `${field.help}${rule ? `\n\nRule: ${rule}` : ''}\n\nType: ${field.type}${field.item_type ? ` of ${field.item_type}` : ''}\nParser default: ${JSON.stringify(field.default)}\nPreset default: ${JSON.stringify(field.effective_value)}`
}

function checkRuleNote(name) {
  if (name === 'historical_eval_updates') {
    return 'Milestones beyond the update limit are saved for future copies and extensions. Only milestones within this run’s limit execute.'
  }
  if (name === 'check_clearance') {
    return 'A positive radius requires an eligible outside-arc pickup tile. Its protected disk and one extra inbounds ring must fit on the court. During setup, defenders outside cannot enter it and defenders inside must move outward when an unoccupied outward move exists; the offense may position freely.'
  }
  if (name === 'require_all_offense_clear') {
    return 'Each offensive player must clear the arc once per possession. Early shooting causes a turnover and one opponent point. Clearance survives cuts back inside and offensive rebounds; handling and passing remain allowed.'
  }
  if (name === 'random_check_location') {
    return 'When enabled, each nonzero-clearance check samples uniformly from safe locations. When disabled, every check uses one deterministic safe anchor while retaining the same clearance rule.'
  }
  if (name === 'check_setup_steps') {
    return 'The defense receives this entire setup period to clear the protected disk before pickup starts. A clearance violation is evaluated only after the final setup movement step; the offense may remain in the disk but cannot pick up until setup ends.'
  }
  if (name === 'check_deadline_steps') {
    return 'After valid setup, the offense has this many seconds to collect the ball. Defenders cannot enter the clearance radius until pickup makes play live.'
  }
  return ''
}

function configFieldValue(field) {
  if (Object.prototype.hasOwnProperty.call(applicationConfigValues.value, field.name)) {
    return applicationConfigValues.value[field.name]
  }
  if (Object.prototype.hasOwnProperty.call(config.value.overrides, field.name)) {
    return config.value.overrides[field.name]
  }
  return field.effective_value
}

function fieldLabel(field) {
  const labels = {
    mlflow_run_name: 'Run name',
    mlflow_experiment_name: 'MLflow experiment',
    num_updates: 'Updates',
    policy_seed: 'Policy seed',
    attention_num_layers: 'Attention layers',
    team_action_mode: 'Team action mode',
    offense_action_order: 'Offense action order',
    defense_action_order: 'Defense action order',
    multi_possession_limit_start: 'Start possessions',
    multi_possession_limit_end: 'Final possessions',
    multi_possession_limit_ramp_updates: 'Curriculum updates',
    historical_eval_episodes: 'Historical eval episodes',
    rim_protection_enabled: 'Rim protection',
    contested_shooting_enabled: 'Contested shooting',
    rim_protection_block_distribution_max: 'Sampled block probability upper bound (sampling only)',
    rim_protection_skill_block_reference: 'Rim skill centering reference',
    rim_protection_contest_base: 'Rim contest baseline',
    rim_protection_block_base: 'Block baseline',
    contested_shooting_skill_std: 'Contested shooting skill spread',
    contested_shooting_effect_weight: 'Contested shooting effect weight',
    shot_contest_skill_mean: 'Shot contest mean',
    shot_contest_skill_std: 'Shot contest std',
    shot_contest_skill_effect_weight: 'Shot contest effect weight',
    made_basket_restart_mode: 'Made-basket restart',
    check_deadline_steps: 'Check pickup seconds',
    check_setup_steps: 'Pre-check setup steps',
    check_clearance: 'Check-clearance rings',
    train_opponents: 'Train opponents too',
    random_check_location: 'Randomize check location',
    require_all_offense_clear: 'Require all offense to clear the arc',
    prefer_higher_percentage_shot: 'Prefer higher-percentage layup or dunk',
    multi_possession_use_inbounds: 'Use inbounds for dead-ball restarts',
    episode_end_mode: 'Episode format',
    game_clock_seconds: 'Regulation duration (seconds)',
    overtime_seconds: 'Overtime duration (seconds)',
  }
  return labels[field.name] || field.name.replaceAll('_', ' ')
}

const leagueGenerationFields = new Set([
  'layup_pct', 'layup_std', 'three_pt_pct', 'three_pt_std', 'dunk_pct', 'dunk_std',
  'rebound_skill_std', 'rebound_skill_sampling', 'rebound_skill_sampling_mode', 'rebound_skill_low', 'rebound_skill_high',
  ...['pressure', 'shot_contest', 'steal', 'ball_handling', 'passing', 'contested_shooting'].flatMap(k => [`${k}_skill_mean`, `${k}_skill_std`]),
  'rim_protection_beta_alpha', 'rim_protection_beta_beta', 'rim_protection_block_distribution_max', 'rim_protection_skill_block_reference',
])
function fieldUsesLeagueSkills(field) {
  return config.value.roster_source === 'league' && leagueGenerationFields.has(field.name)
}
function fieldIsEditable(field) {
  if (fieldUsesLeagueSkills(field)) return false
  return field.editable || Object.prototype.hasOwnProperty.call(APP_CONFIG_KEYS, field.name)
}

function isPinned(field) {
  return pinnedConfigNames.value.includes(field.name)
}

function togglePinned(field) {
  pinnedConfigNames.value = isPinned(field)
    ? pinnedConfigNames.value.filter((name) => name !== field.name)
    : [...pinnedConfigNames.value, field.name]
}

function inputValue(field) {
  if (Object.prototype.hasOwnProperty.call(configInputDrafts.value, field.name)) {
    return configInputDrafts.value[field.name]
  }
  const value = configFieldValue(field)
  if (Array.isArray(value)) return value.join(', ')
  return value ?? ''
}

function inputType(field) {
  // Browsers normalize incomplete number input such as `0.` before Vue can
  // render it back. Float settings use text input with a decimal keyboard so
  // the raw draft stays intact until the number is complete.
  return field.type === 'float' ? 'text' : field.type === 'int' ? 'number' : 'text'
}

function parseConfigFieldValue(field, rawValue) {
  let value = rawValue
  if (field.type === 'int') value = rawValue === '' ? null : Number.parseInt(rawValue, 10)
  if (field.type === 'float') value = rawValue === '' ? null : Number.parseFloat(rawValue)
  if (field.type === 'list') {
    value = rawValue.trim() ? rawValue.split(/[\s,]+/).map((item) => {
      if (field.item_type === 'int') return Number.parseInt(item, 10)
      if (field.item_type === 'float') return Number.parseFloat(item)
      return item
    }) : []
  }
  return value
}

function rememberHistoricalEvalSchedule(source) {
  historicalEvalScheduleSource.value = {
    updates: Array.isArray(source.historical_eval_updates)
      ? [...source.historical_eval_updates]
      : source.historical_eval_updates,
    target: source.num_updates,
  }
}

function setConfigField(field, rawValue) {
  // Keep raw list and float input while it is being typed. Formatting the
  // parsed value back into the input would erase list separators or a float's
  // trailing decimal point.
  if (field.type === 'list' || field.type === 'float' || field.name === 'historical_eval_updates') {
    configInputDrafts.value[field.name] = rawValue
  }
  let value = parseConfigFieldValue(field, rawValue)
  const appConfigKey = APP_CONFIG_KEYS[field.name]
  if (appConfigKey) {
    if (field.name === 'historical_eval_updates') {
      const items = Array.isArray(value)
        ? value
        : String(value || '').split(/[\s,]+/).filter(Boolean)
      value = items.length ? items.map((item) => Number.parseInt(item, 10)) : null
    }
    if (field.name === 'num_updates') {
      delete configInputDrafts.value.historical_eval_updates
      const scheduleSource = historicalEvalScheduleSource.value
      config.value = {
        ...config.value,
        num_updates: value,
        historical_eval_updates: historicalEvalUpdatesForTarget(
          scheduleSource.updates,
          scheduleSource.target,
          value,
        ),
      }
      return
    }
    config.value[appConfigKey] = value
    if (field.name === 'historical_eval_updates') {
      rememberHistoricalEvalSchedule(config.value)
    }
    return
  }
  config.value.overrides = { ...config.value.overrides, [field.name]: value }
}

function resetOverride(field) {
  delete configInputDrafts.value[field.name]
  const next = { ...config.value.overrides }
  delete next[field.name]
  config.value.overrides = next
}

function cloneRun(run) {
  configInputDrafts.value = {}
  const source = JSON.parse(JSON.stringify(run.config || {}))
  config.value = {
    ...defaultConfig(),
    ...source,
    name: `${run.name} copy`,
    overrides: {
      ...defaultConfig().overrides,
      ...(source.overrides || {}),
    },
  }
  rememberHistoricalEvalSchedule(config.value)
  activeView.value = 'new'
  loadConfigSchema()
}

async function importFromMlflow() {
  if (!mlflowRunId.value.trim()) return
  importingMlflow.value = true
  importResult.value = null
  error.value = ''
  try {
    const result = await api.importMlflowRun(config.value.mlflow_tracking_uri, mlflowRunId.value.trim())
    configInputDrafts.value = {}
    config.value = {
      ...defaultConfig(),
      ...result.config,
      overrides: {
        ...defaultConfig().overrides,
        ...(result.config.overrides || {}),
      },
    }
    rememberHistoricalEvalSchedule(config.value)
    importResult.value = result
  } catch (cause) {
    error.value = cause.message
  } finally {
    importingMlflow.value = false
  }
}

async function loadRuns({ preserveSelection = true } = {}) {
  if (loadingRuns.value) return
  loadingRuns.value = true
  try {
    const [nextRuns, slot] = await Promise.all([api.listRuns(), api.workerSlot()])
    workerSlot.value = slot
    runs.value = nextRuns
    runsLoaded.value = true
    if (preserveSelection && selected.value) {
      const refreshed = nextRuns.find((run) => run.id === selected.value.id)
      if (refreshed) {
        if (activeView.value === 'detail') {
          const [detail, logText] = await Promise.all([
            api.getRun(refreshed.id),
            api.getLogs(refreshed.id),
          ])
          selected.value = detail
          logs.value = logText
        } else {
          selected.value = refreshed
        }
      }
    }
  } catch (cause) {
    error.value = cause.message
  } finally {
    loadingRuns.value = false
  }
}

async function selectRun(run) {
  try {
    const [detail, logText] = await Promise.all([
      api.getRun(run.id),
      api.getLogs(run.id),
    ])
    selected.value = detail
    continuationUpdates.value = 10000
    continuationHistoricalEvalUpdates.value = ''
    resumeHistoricalEvalUpdates.value = ''
    resumeEntropyCoefficient.value = ''
    logs.value = logText
    eloSummary.value = null
    eloError.value = ''
    activeView.value = 'detail'
    availableMetrics.value = []
    metricSeries.value = {}
    lastMetricCatalogAt = 0
    await Promise.all([
      loadMetrics({ refreshCatalog: true }),
      loadHistoricalElo(),
    ])
  } catch (cause) {
    error.value = cause.message
  }
}

async function loadPreview() {
  const request = ++previewRequest
  try {
    const result = await api.previewRun(config.value)
    if (request !== previewRequest) return
    preview.value = result
    error.value = ''
  } catch (cause) {
    if (request !== previewRequest) return
    preview.value = null
    error.value = cause.message
  }
}

watch(config, () => {
  previewRequest++
  window.clearTimeout(previewTimer)
  previewTimer = window.setTimeout(loadPreview, 250)
}, { deep: true })

watch(pinnedConfigNames, (names) => {
  window.localStorage.setItem(PIN_STORAGE_KEY, JSON.stringify(names))
}, { deep: true })

watch(selectedMetricNames, (names) => {
  window.localStorage.setItem(METRIC_STORAGE_KEY, JSON.stringify(names))
  if (selected.value && activeView.value === 'detail') loadMetrics()
}, { deep: true })

async function launch() {
  launching.value = true
  error.value = ''
  try {
    const run = await api.createRun(config.value, crypto.randomUUID())
    await loadRuns({ preserveSelection: false })
    await selectRun(run)
  } catch (cause) {
    error.value = cause.message
  } finally {
    launching.value = false
  }
}

async function restartRun() {
  if (!selected.value || !canRestart.value || loading.value || activeWorker.value) return
  const sourceId = selected.value.id
  if (restartRequest.value?.sourceId !== sourceId) {
    restartRequest.value = { sourceId, key: crypto.randomUUID() }
  }
  loading.value = true
  error.value = ''
  try {
    const response = await api.restartRun(sourceId, restartRequest.value.key)
    restartRequest.value = null
    await loadRuns({ preserveSelection: false })
    await selectRun(response.run)
  } catch (cause) {
    error.value = cause.message
  } finally {
    loading.value = false
  }
}

async function runAction(action) {
  if (!selected.value) return
  loading.value = true
  error.value = ''
  try {
    const response = await api.action(selected.value.id, action)
    selected.value = response.run
    await loadRuns()
  } catch (cause) {
    error.value = cause.message
  } finally {
    loading.value = false
  }
}

async function withProvenanceConfirmation(requestAction) {
  try {
    return await requestAction(false)
  } catch (cause) {
    const detail = cause?.detail
    if (detail?.code !== 'provenance_confirmation_required') throw cause
    const accepted = window.confirm(
      `${detail.message}\n\nThe trainer will still validate the checkpoint's model, observation, action, and resolved configuration before launch. Continue anyway?`,
    )
    if (!accepted) return null
    return requestAction(true)
  }
}

async function resumeRun() {
  if (activeWorker.value || !selected.value || (!canResume.value && !canRecover.value) || resumeHistoricalEvalSchedule.value.error || resumeEntropyError.value) return
  loading.value = true
  error.value = ''
  try {
    const response = await withProvenanceConfirmation((confirmed) => (
      api.resumeRun(selected.value.id, confirmed, resumeHistoricalEvalInput.value.updates,
        String(resumeEntropyCoefficient.value).trim() === '' ? null : Number(resumeEntropyCoefficient.value))
    ))
    if (response) {
      selected.value = response.run
      resumeHistoricalEvalUpdates.value = ''
      resumeEntropyCoefficient.value = ''
      await loadRuns()
    }
  } catch (cause) {
    error.value = cause.message
  } finally {
    loading.value = false
  }
}

async function continueRun() {
  if (!selected.value || !canContinue.value) return
  loading.value = true
  error.value = ''
  try {
    const response = await withProvenanceConfirmation((confirmed) => (
      api.continueRun(
        selected.value.id,
        Number(continuationUpdates.value),
        continuationHistoricalEvalInput.value.updates,
        confirmed,
      )
    ))
    if (response) {
      selected.value = response.run
      await loadRuns()
    }
  } catch (cause) {
    error.value = cause.message
  } finally {
    loading.value = false
  }
}

async function loadConfigSchema() {
  try {
    configSchema.value = await api.getConfigSchema()
  } catch (cause) {
    error.value = cause.message
  }
}

async function refreshApp() {
  await Promise.all([loadRuns(), loadConfigSchema()])
}

function openNewRun() {
  activeView.value = 'new'
  loadConfigSchema()
}

onMounted(async () => {
  await Promise.all([loadRuns(), loadPreview(), loadConfigSchema()])
  refreshTimer = window.setInterval(() => loadRuns(), 2500)
  metricRefreshTimer = window.setInterval(() => {
    if (activeView.value === 'new') loadConfigSchema()
    if (activeView.value === 'detail') {
      loadMetrics()
      loadHistoricalElo()
    }
  }, 10000)
})

onBeforeUnmount(() => {
  window.clearInterval(refreshTimer)
  window.clearInterval(metricRefreshTimer)
  window.clearTimeout(previewTimer)
})
</script>

<template>
  <div class="app-shell">
    <aside class="sidebar">
      <div class="brand">
        <div class="brand-ball">BW</div>
        <div><strong>BasketWorld</strong><span>Training Control</span></div>
      </div>
      <nav>
        <button :class="{ active: activeView === 'runs' }" @click="activeView = 'runs'">Runs</button>
        <button :class="{ active: activeView === 'new' }" @click="openNewRun">New run</button>
        <button :class="{ active: activeView === 'leagues' }" @click="activeView = 'leagues'">Leagues</button>
        <button :class="{ active: activeView === 'exploiter' }" @click="activeView = 'exploiter'">Exploiter experiment</button>
        <button :disabled="!selected" :class="{ active: activeView === 'detail' }" @click="activeView = 'detail'">Run detail</button>
      </nav>
      <div class="worker-card">
        <span class="eyebrow">CPU WORKER</span>
        <strong>{{ activeWorker ? 'Occupied' : 'Available' }}</strong>
        <small v-if="activeWorker">{{ activeWorker.kind === 'season' ? 'Season: ' : '' }}{{ activeWorker.name }}</small>
        <small v-else>One training or season slot</small>
      </div>
    </aside>

    <main>
      <header>
        <div>
          <p class="eyebrow">STANDALONE CONTROL PLANE</p>
          <h1>{{ activeView === 'leagues' ? 'Leagues' : activeView === 'exploiter' ? 'Exploiter experiment' : activeView === 'new' ? 'Launch training' : activeView === 'detail' ? 'Run detail' : 'Training runs' }}</h1>
        </div>
        <button class="ghost" @click="refreshApp">Refresh</button>
      </header>

      <div v-if="error" class="error-banner">{{ error }}</div>

      <LeagueManager v-show="activeView === 'leagues'" />
      <ExploiterExperiment v-if="activeView === 'exploiter'" />

      <section v-if="activeView === 'runs'" class="panel">
        <div class="panel-heading">
          <div><h2>Experiments</h2><p>Durable workers and their latest persisted state.</p></div>
          <button class="primary" :disabled="Boolean(activeWorker)" @click="openNewRun">New run</button>
        </div>
        <div class="run-filters">
          <label for="run-status-filter">Status
            <select id="run-status-filter" v-model="runStatusFilter">
              <option value="all">All statuses</option>
              <option v-for="status in runStatuses" :key="status" :value="status">{{ status.charAt(0).toUpperCase() + status.slice(1) }}</option>
            </select>
          </label>
          <span>{{ filteredRuns.length }} of {{ runs.length }} experiments</span>
        </div>
        <div v-if="!runsLoaded" class="empty">{{ loadingRuns ? 'Loading training runs…' : 'Unable to load training runs. Use Refresh to retry.' }}</div>
        <div v-else-if="!runs.length" class="empty">No training runs yet.</div>
        <div v-else-if="!filteredRuns.length" class="empty">No {{ runStatusFilter }} experiments.</div>
        <button v-for="run in filteredRuns" :key="run.id" class="run-row" @click="selectRun(run)">
          <span class="status-dot" :class="run.status"></span>
          <span class="run-name">
            <strong>{{ run.name }}</strong>
            <small>{{ formatDate(run.created_at) }}</small>
            <span class="run-elo-badge" :class="run.elo_badge?.status || 'waiting'" :title="eloBadgeTitle(run.elo_badge)">
              <template v-if="run.elo_badge?.status === 'ready'">Elo {{ formatElo(run.elo_badge.rating) }} · U{{ run.elo_badge.update.toLocaleString() }}<span v-if="run.elo_badge.warnings?.length" aria-label="Evaluation warnings"> ⚠</span></template>
              <template v-else>{{ run.elo_badge?.status === 'unavailable' ? 'Elo unavailable' : 'Elo pending' }}</template>
            </span>
          </span>
          <span class="status-pill" :class="run.status">{{ run.status }}</span>
          <span class="run-progress">
            <span>{{ run.current_update.toLocaleString() }} / {{ run.target_updates.toLocaleString() }}</span>
            <span class="progress-track"><i :style="{ width: `${progress(run)}%` }"></i></span>
          </span>
          <span class="run-timing run-elapsed" title="Total active training time across starts and resumes, including evaluation and checkpoint work. Time spent paused is excluded.">
            <small>Training time</small>
            <strong>{{ run.training_elapsed_seconds == null ? 'Unavailable' : formatDuration(run.training_elapsed_seconds) }}</strong>
            <small>active elapsed</small>
          </span>
          <span class="run-timing run-remaining" title="Estimated from average active time per completed update. Future evaluations may change the estimate; paused time is excluded.">
            <small>Est. remaining</small>
            <strong>{{ estimateRemainingTrainingSeconds(run) === null ? 'Calculating' : formatDuration(estimateRemainingTrainingSeconds(run)) }}</strong>
            <small>{{ remainingTrainingTimeCaption(run, estimateRemainingTrainingSeconds(run)) }}</small>
          </span>
          <span class="run-identifiers" @click.stop>
            <span><small>MLflow run ID</small><code>{{ run.mlflow_run_id || 'Unavailable' }}</code></span>
            <span title="Git commit and tracked worktree state recorded for the most recent worker launch."><small>Launch commit · {{ launchWorktreeState(run) }}</small><code>{{ launchGitCommit(run) }}</code></span>
          </span>
        </button>
      </section>

      <section v-else-if="activeView === 'new'" class="new-grid">
        <form class="panel form-panel" @submit.prevent="launch">
          <div class="panel-heading"><div><h2>Experiment</h2><p>Validated halfcourt multi-possession preset.</p></div></div>
          <section class="mlflow-import wide">
            <div>
              <strong>Copy an MLflow run</strong>
              <small>Paste a run ID to populate a new launch configuration.</small>
            </div>
            <div class="mlflow-import-row">
              <input v-model="mlflowRunId" placeholder="MLflow run ID" />
              <button type="button" :disabled="importingMlflow || !mlflowRunId.trim()" @click="importFromMlflow">{{ importingMlflow ? 'Importing…' : 'Import config' }}</button>
            </div>
            <p v-if="importResult" class="import-result" :class="{ exact: importResult.exact }">
              {{ importResult.exact ? 'Exact resolved configuration loaded' : 'Legacy parameter reconstruction loaded' }} from {{ importResult.source_run_name || importResult.source_run_id }} in {{ importResult.experiment_name }}. Matched {{ importResult.matched_fields.length }} of {{ configSchema.length }} settings<span v-if="!importResult.exact">; review the missing settings before launch</span>.
            </p>
          </section>
          <label class="wide"><span class="label-title">MLflow tracking URI <button type="button" class="info-button" :title="'Address of the MLflow tracking server used for parameters, metrics, and artifacts.\n\nType: str\nDefault: http://localhost:5000'">i</button></span><input v-model="config.mlflow_tracking_uri" required maxlength="2048" placeholder="http://localhost:5000" /></label>
          <section class="pinned-configs wide">
            <div class="pinned-heading">
              <div><strong>Pinned configs</strong><small>Keep frequently used settings at the top of the form.</small></div>
              <span>{{ pinnedConfigFields.length }} pinned</span>
            </div>
            <div v-if="pinnedConfigFields.length" class="pinned-grid">
              <article v-for="field in pinnedConfigFields" :key="field.name" class="pinned-field">
                <div class="pinned-field-heading">
                  <span class="label-title">{{ fieldLabel(field) }} <button type="button" class="info-button" :title="configHelp(field.name)">i</button></span>
                  <button type="button" class="pin-button active" :aria-label="`Unpin ${field.name}`" :title="`Unpin ${field.name}`" @click="togglePinned(field)">📌</button>
                </div>
                <span v-if="fieldUsesLeagueSkills(field)" class="field-meta">Uses selected league · see Fresh-team skill distributions below</span>
                <label v-else-if="field.type === 'bool'" class="toggle config-input">
                  <input type="checkbox" :checked="Boolean(configFieldValue(field))" :disabled="!fieldIsEditable(field)" @change="setConfigField(field, $event.target.checked)" />
                  <span>{{ configFieldValue(field) ? 'true' : 'false' }}</span>
                </label>
                <select v-else-if="field.choices" class="config-input" :value="inputValue(field)" :disabled="!fieldIsEditable(field)" @change="setConfigField(field, $event.target.value)">
                  <option v-for="choice in field.choices" :key="choice" :value="choice">{{ choice }}</option>
                </select>
                <input v-else class="config-input" :type="inputType(field)" :inputmode="field.type === 'float' ? 'decimal' : undefined" :value="inputValue(field)" :disabled="!fieldIsEditable(field)" @input="setConfigField(field, $event.target.value)" />
                <small v-if="checkRuleNote(field.name)" class="field-meta">{{ checkRuleNote(field.name) }}</small>
                <small class="field-meta">{{ field.name }} · {{ field.type }}<span v-if="!fieldIsEditable(field)"> · {{ fieldUsesLeagueSkills(field) ? 'league-controlled' : field.frozen ? 'frozen' : 'internal' }}</span></small>
              </article>
            </div>
            <p v-else class="empty-pins">No configs pinned. Pin one from All training configs below.</p>
          </section>
          <details class="config-browser wide">
            <summary>All training configs <span>{{ filteredConfigSchema.length }} shown · {{ configSchema.length }} total</span></summary>
            <div class="config-tools">
              <input v-model="configSearch" placeholder="Search names, help, type, or category…" />
              <div class="config-visibility">
                <label class="toggle"><input v-model="showFrozenConfigs" type="checkbox" />Show frozen</label>
                <label class="toggle"><input v-model="showInternalConfigs" type="checkbox" />Show internal</label>
              </div>
              <small>Pin any setting to keep it at the top. Internal and frozen settings remain visible but read-only.</small>
            </div>
            <div class="config-fields">
              <article v-for="field in filteredConfigSchema" :key="field.name" class="config-field" :class="{ overridden: Object.prototype.hasOwnProperty.call(config.overrides, field.name) }">
                <div class="config-field-label">
                  <strong>{{ field.name }}</strong>
                  <button type="button" class="info-button" :title="configHelp(field.name)">i</button>
                  <span>{{ field.type }}</span>
                  <small>{{ field.category }}</small>
                  <small v-if="checkRuleNote(field.name)">{{ checkRuleNote(field.name) }}</small>
                </div>
                <span v-if="fieldUsesLeagueSkills(field)" class="field-meta">Uses selected league · see Fresh-team skill distributions below</span>
                <label v-else-if="field.type === 'bool'" class="toggle config-input">
                  <input type="checkbox" :checked="Boolean(configFieldValue(field))" :disabled="!fieldIsEditable(field)" @change="setConfigField(field, $event.target.checked)" />
                  <span>{{ configFieldValue(field) ? 'true' : 'false' }}</span>
                </label>
                <select v-else-if="field.choices" class="config-input" :value="inputValue(field)" :disabled="!fieldIsEditable(field)" @change="setConfigField(field, $event.target.value)">
                  <option v-for="choice in field.choices" :key="choice" :value="choice">{{ choice }}</option>
                </select>
                <input v-else class="config-input" :type="inputType(field)" :inputmode="field.type === 'float' ? 'decimal' : undefined" :value="inputValue(field)" :disabled="!fieldIsEditable(field)" @input="setConfigField(field, $event.target.value)" />
                <div class="field-actions">
                  <button type="button" class="pin-button" :class="{ active: isPinned(field) }" :aria-label="`${isPinned(field) ? 'Unpin' : 'Pin'} ${field.name}`" :title="`${isPinned(field) ? 'Unpin' : 'Pin'} ${field.name}`" @click="togglePinned(field)">📌</button>
                  <button v-if="!fieldUsesLeagueSkills(field) && Object.prototype.hasOwnProperty.call(config.overrides, field.name)" type="button" class="reset-button" title="Restore preset default" @click="resetOverride(field)">Reset</button>
                  <span v-else-if="!fieldIsEditable(field)" class="lock-label">{{ fieldUsesLeagueSkills(field) ? 'league-controlled' : field.frozen ? 'frozen' : 'internal' }}</span>
                </div>
              </article>
            </div>
          </details>
          <div class="wide league-roster-controls">
            <label>Roster source<select v-model="config.roster_source" @change="config.league_reference = null; if (config.roster_source === 'random') config.roster_matchmaking = 'uniform'"><option value="random">Random teams</option><option value="league">League + fresh teams</option></select></label>
            <template v-if="config.roster_source === 'league'">
              <label>Roster matchmaking<select aria-label="Roster matchmaking" v-model="config.roster_matchmaking"><option value="uniform">Uniform</option><option value="pfsp">PFSP</option></select></label>
              <details v-if="config.roster_matchmaking === 'pfsp'" class="wide">
                <summary>Advanced roster matchmaking</summary>
                <div class="form-grid">
                  <label>Roster PFSP exponent<input aria-label="Roster PFSP exponent" type="number" min="0" step="any" v-model.number="config.roster_pfsp_exponent" @input="delete configInputDrafts.roster_pfsp_exponent" /><small>roster_pfsp_exponent · 1 preserves existing behavior; 4 favors closer matchups more strongly.</small></label>
                  <label>Uniform exploration (%)<input aria-label="Roster uniform exploration (%)" type="number" min="0" max="100" step="1" :value="config.roster_pfsp_epsilon * 100" @input="config.roster_pfsp_epsilon = Number($event.target.value) / 100" /></label>
                  <label>Evidence half-life (updates)<input aria-label="Roster evidence half-life (updates)" type="number" min="1" v-model.number="config.roster_pfsp_half_life_updates" /></label>
                  <label>Maximum weighted games per pairing<input aria-label="Maximum weighted games per pairing" type="number" min="1" v-model.number="config.roster_pfsp_max_effective_games" /></label>
                </div>
                <p>Learner rosters stay uniformly sampled. Opponent rosters favor competitive matchups using recent results pooled across policies. PFSP applies when both teams come from the league.</p>
                <p v-if="config.league_team_probability === 0">At 0% league probability, no roster PFSP matchups will occur.</p>
              </details>
              <label>League team probability (%)<input aria-label="League team probability (%)" type="number" min="0" max="100" step="1" :value="config.league_team_probability * 100" @input="config.league_team_probability = Number($event.target.value) / 100" /></label>
              <p>Saved players keep the published league's exact skills, and fresh teams use its saved distributions. Copied run skill-distribution settings are inactive in this mode; all other copied settings are retained. Each side chooses its source independently. Roster settings stay fixed through resume and extensions.</p>
              <LeagueSelector v-model="config.league_reference" />
            </template>
          </div>
          <div class="launch-row wide">
            <p v-if="activeWorker">The CPU worker is occupied by {{ activeWorker.name }}.</p>
            <p v-else>Launches as a detached worker; closing this page will not stop it.</p>
            <button class="primary" :disabled="launching || Boolean(activeWorker) || (config.roster_source === 'league' && !config.league_reference)">{{ launching ? 'Launching…' : 'Launch training' }}</button>
          </div>
        </form>
        <aside class="panel command-panel">
          <p class="eyebrow">RESOLVED COMMAND</p>
          <pre>{{ preview?.display_command || 'Waiting for valid configuration…' }}</pre>
          <dl v-if="preview">
            <div><dt>Checkpoints</dt><dd>{{ preview.checkpoint_dir }}</dd></div>
            <div><dt>Logs</dt><dd>{{ preview.log_file }}</dd></div>
          </dl>
        </aside>
      </section>

      <section v-else-if="activeView === 'detail'" class="detail-grid">
        <div v-if="!selected" class="panel empty">Select a run from the Runs page.</div>
        <template v-else>
          <div class="panel hero-panel">
            <div>
              <p class="eyebrow">{{ selected.preset }}</p>
              <h2>{{ selected.name }}</h2>
              <p v-if="selected.provenance?.restart_of">Restarted from
                <button type="button" @click="selectRun({ id: selected.provenance.restart_of.run_id })">{{ selected.provenance.restart_of.name }}</button>
              </p>
              <span class="status-pill" :class="selected.status">{{ selected.status }}</span>
            </div>
            <div class="actions">
              <button @click="cloneRun(selected)">Copy as new run</button>
              <button v-if="canRestart" :disabled="loading || Boolean(activeWorker)" @click="restartRun"
                title="Start a new linked run at U0 with the same settings, league, and seed. The previous run is preserved.">Restart from scratch</button>
              <button :disabled="loading || !canCheckpoint" @click="runAction('checkpoint')">Checkpoint</button>
              <button :disabled="loading || !canPause" @click="runAction('pause')">Pause</button>
              <div v-if="canResume || canRecover" class="continue-control">
                <div class="continuation-inputs">
                  <label class="continuation-checkpoints">
                    <span>Add Elo checkpoints</span>
                    <input v-model="resumeHistoricalEvalUpdates" type="text" inputmode="numeric" placeholder="e.g. 15000, 20000, 25000" :disabled="loading" />
                  </label>
                  <label><span>Fixed entropy coefficient</span><input v-model="resumeEntropyCoefficient" type="number" min="0" step="any" placeholder="Keep current schedule" :disabled="loading" /></label>
                </div>
                <div class="continuation-details">
                  <small>After U{{ selected.current_update.toLocaleString() }}, through U{{ selected.target_updates.toLocaleString() }} · same MLflow run</small>
                  <small>Saved Elo checkpoints: {{ formatUpdates(continuationExistingHistoricalEvalUpdates) }}</small>
                  <small v-if="resumeHistoricalEvalSchedule.error" class="error-text">{{ resumeHistoricalEvalSchedule.error }}</small>
                  <small v-else>Resulting schedule: {{ formatUpdates(resumeHistoricalEvalSchedule.updates) }}</small>
                  <small>Leave blank to keep the current schedule. Changes are saved when resuming.</small>
                  <small>Entropy: leave blank to keep the current schedule, or enter a fixed value (for example, 0.2) for subsequent updates.</small>
                  <small v-if="resumeEntropyError" class="error-text">{{ resumeEntropyError }}</small>
                </div>
                <button class="primary" :disabled="loading || Boolean(activeWorker) || !!resumeHistoricalEvalSchedule.error || !!resumeEntropyError" @click="resumeRun">{{ canResume ? 'Resume' : 'Recover checkpoint' }}</button>
              </div>
              <div v-if="selected.status === 'completed'" class="continue-control">
                <div class="continuation-inputs">
                  <label>
                    <span>More updates</span>
                    <input v-model.number="continuationUpdates" type="number" min="1" max="1000000" step="1000" :disabled="loading" />
                  </label>
                  <label class="continuation-checkpoints">
                    <span>Add Elo checkpoints</span>
                    <input v-model="continuationHistoricalEvalUpdates" type="text" inputmode="numeric" placeholder="e.g. 7500, 10000" :disabled="loading" />
                  </label>
                </div>
                <div class="continuation-details">
                  <small v-if="continuationTarget">New target: U{{ continuationTarget.toLocaleString() }} · same MLflow run</small>
                  <small v-else class="error-text">Enter at least one update.</small>
                  <small v-if="continuationHistoricalEvalSchedule.error" class="error-text">{{ continuationHistoricalEvalSchedule.error }}</small>
                  <template v-else>
                    <small>Saved Elo checkpoints: {{ formatUpdates(continuationExistingHistoricalEvalUpdates) }}</small>
                    <small>Resulting schedule: {{ formatUpdates(continuationHistoricalEvalSchedule.updates) }}</small>
                    <small v-if="continuationTarget">Only checkpoints through U{{ continuationTarget.toLocaleString() }} run in this continuation.</small>
                  </template>
                </div>
                <button class="primary" :disabled="loading || !canContinue" @click="continueRun">Continue</button>
              </div>
              <button class="danger" :disabled="loading || !canStop" @click="runAction('stop')">Stop</button>
            </div>
          </div>
          <div class="stat-grid">
            <article class="panel stat"><span>Update</span><strong>{{ selected.current_update.toLocaleString() }}</strong><small>of {{ selected.target_updates.toLocaleString() }}</small></article>
            <article class="panel stat"><span>Progress</span><strong>{{ progress(selected).toFixed(1) }}%</strong><small>{{ selected.worker_status?.state || selected.status }}</small></article>
            <article class="panel stat"><span>Training time</span><strong class="duration-value">{{ formatDuration(selected.training_elapsed_seconds) }}</strong><small>active elapsed</small></article>
            <article class="panel stat" title="Estimated from the average active training time per completed update. The estimate adjusts as the run progresses and excludes time spent paused.">
              <span>Time left</span>
              <strong class="duration-value">{{ estimatedRemainingSeconds === null ? 'Calculating' : formatDuration(estimatedRemainingSeconds) }}</strong>
              <small>{{ estimatedRemainingCaption }}</small>
            </article>
            <article class="panel stat"><span>Steps / sec</span><strong>{{ Math.round(selected.worker_status?.metrics?.end_to_end_steps_per_sec || 0).toLocaleString() }}</strong><small>end to end</small></article>
            <article class="panel stat" title="Share of rollout plus PPO update time spent collecting the rollout during the latest update.">
              <span>Rollout time</span>
              <strong>{{ Number.isFinite(Number(selected.worker_status?.metrics?.rollout_time_pct)) ? `${Number(selected.worker_status.metrics.rollout_time_pct).toFixed(1)}%` : '—' }}</strong>
              <small>{{ Number.isFinite(Number(selected.worker_status?.metrics?.rollout_elapsed_sec)) ? `${Number(selected.worker_status.metrics.rollout_elapsed_sec).toFixed(2)} s per update` : 'latest update' }}</small>
            </article>
            <article class="panel stat" title="Share of rollout plus PPO update time spent optimizing the policy during the latest update.">
              <span>PPO update time</span>
              <strong>{{ Number.isFinite(Number(selected.worker_status?.metrics?.ppo_update_time_pct)) ? `${Number(selected.worker_status.metrics.ppo_update_time_pct).toFixed(1)}%` : '—' }}</strong>
              <small>{{ Number.isFinite(Number(selected.worker_status?.metrics?.ppo_update_elapsed_sec)) ? `${Number(selected.worker_status.metrics.ppo_update_elapsed_sec).toFixed(2)} s per update` : 'latest update' }}</small>
            </article>
            <article class="panel stat">
              <span>MLflow</span>
              <button
                v-if="selected.mlflow_run_id"
                type="button"
                class="mlflow-run-copy"
                :title="`Copy MLflow run ID ${selected.mlflow_run_id}`"
                :aria-label="`Copy MLflow run ID ${selected.mlflow_run_id}`"
                @click="copyMlflowRunId(selected.mlflow_run_id)"
              >
                <strong class="mono small-value">{{ selected.mlflow_run_id }}</strong>
                <small>{{ copiedMlflowRunId ? 'Copied!' : 'Click to copy run ID' }}</small>
              </button>
              <template v-else><strong class="mono small-value">Pending</strong><small>run ID</small></template>
            </article>
          </div>
          <div class="panel progress-panel"><span class="progress-track large"><i :style="{ width: `${progress(selected)}%` }"></i></span></div>
          <div v-if="provenanceComparison" class="panel provenance-panel" :class="provenanceComparison.status">
            <div>
              <p class="eyebrow">CHECKPOINT COMPATIBILITY</p>
              <h3>Source provenance: {{ provenanceComparison.status }}</h3>
              <p>{{ provenanceComparison.message }}</p>
            </div>
            <dl v-if="provenanceComparison.checkpoint || provenanceComparison.current">
              <div><dt>Checkpoint commit</dt><dd class="mono">{{ shortCommit(provenanceComparison.checkpoint) }}</dd></div>
              <div><dt>Current commit</dt><dd class="mono">{{ shortCommit(provenanceComparison.current) }}</dd></div>
              <div><dt>Tracked diff</dt><dd>{{ provenanceComparison.checkpoint?.worktree_dirty ? 'checkpoint dirty' : 'checkpoint clean' }} · {{ provenanceComparison.current?.worktree_dirty ? 'current dirty' : 'current clean' }}</dd></div>
            </dl>
            <small>Diagnostic only — an exact Git match does not prove runtime or dependency compatibility.</small>
          </div>
          <div class="panel elo-panel">
            <div class="detail-section-heading">
              <div>
                <h3>Deterministic checkpoint Elo</h3>
                <span>Batch fit from completed historical-evaluation episodes</span>
              </div>
              <span v-if="eloSummary?.anchor_update" class="elo-anchor">
                U{{ eloSummary.anchor_update }} = {{ formatElo(eloSummary.anchor_rating) }}
              </span>
              <button v-if="eloSummary?.status === 'ready' && latestElo" type="button" class="chart-download" aria-label="Download Elo graph as PNG" title="Download PNG" @click="downloadEloChart">↓ PNG</button>
            </div>
            <p v-if="eloError" class="metric-error">{{ eloError }}</p>
            <div v-if="eloSummary?.status === 'ready' && latestElo" class="elo-content">
              <div class="elo-stat-strip">
                <div><span>Training update</span><strong>U{{ selected.current_update.toLocaleString() }}</strong></div>
                <div><span>Latest evaluated</span><strong>U{{ latestElo.update.toLocaleString() }}</strong></div>
                <div><span>Elo</span><strong>{{ formatElo(latestElo.elo_rating) }}</strong></div>
                <div><span>Change</span><strong :class="{ positive: latestElo.elo_delta > 0, negative: latestElo.elo_delta < 0 }">{{ formatEloDelta(latestElo.elo_delta) }}</strong></div>
                <div title="R² for an ordinary least-squares fit of Elo against the natural logarithm of training update."><span>Log-fit R²</span><strong>{{ eloLogFit ? eloLogFit.rSquared.toFixed(2) : '—' }}</strong></div>
                <div title="Elo change between the latest two evaluated checkpoints, normalized to 1,000 training updates."><span>Recent / 1k</span><strong :class="{ positive: recentEloGainPerThousand > 0, negative: recentEloGainPerThousand < 0 }">{{ formatEloDelta(recentEloGainPerThousand) }}</strong></div>
                <div><span>Next evaluation</span><strong>{{ nextEloUpdate ? `U${nextEloUpdate.toLocaleString()}` : 'Final milestone' }}</strong></div>
              </div>
              <div class="elo-chart-wrap">
                <div class="elo-chart-stage">
                  <svg class="elo-sparkline" viewBox="0 0 420 112" preserveAspectRatio="none" role="img" aria-label="Deterministic Elo by checkpoint update">
                    <polyline :points="eloSparklinePoints(eloPoints)" />
                    <circle
                      v-for="point in eloPlotPoints"
                      :key="point.update"
                      :cx="point.x"
                      :cy="point.y"
                      r="3.2"
                    >
                      <title>U{{ point.update }} · Elo {{ formatElo(point.elo_rating) }}</title>
                    </circle>
                  </svg>
                  <span
                    v-for="point in eloPlotPoints"
                    :key="`elo-data-label-${point.update}`"
                    class="elo-data-label"
                    :class="{ below: point.y < 34 }"
                    :style="{ left: `${(point.x / 420) * 100}%`, top: `${(point.y / 112) * 100}%` }"
                    :title="`Update ${point.update.toLocaleString()}`"
                  >{{ formatElo(point.elo_rating) }}</span>
                </div>
                <div class="elo-axis-labels">
                  <span>U{{ eloPoints[0].update.toLocaleString() }}</span>
                  <span>U{{ latestElo.update.toLocaleString() }}</span>
                </div>
              </div>
              <div class="elo-checkpoints" aria-label="Elo checkpoint values">
                <span v-for="point in eloPoints" :key="`elo-label-${point.update}`">U{{ point.update }} <strong>{{ formatElo(point.elo_rating) }}</strong></span>
              </div>
              <p v-for="warning in eloWarnings" :key="warning" class="elo-warning">{{ warning }}</p>
            </div>
            <div v-else class="empty-elo">
              {{ eloLoading ? 'Calculating Elo…' : 'Waiting for at least one deterministic cross-checkpoint historical evaluation.' }}
            </div>
          </div>
          <div class="panel metrics-panel">
            <details v-if="eloSummary?.matchup_win_scores?.length">
              <summary>Historical per-opponent win scores (w_eval)</summary>
              <p>Empirical (wins + 0.5 × ties) / completed games. Truncations excluded; not Elo-predicted scores or training PFSP estimates.</p>
              <table>
                <thead><tr><th>Candidate</th><th>Opponent</th><th>Mode</th><th>w_eval</th><th>Games</th><th>W / T / L</th><th>Truncated</th></tr></thead>
                <tbody><tr v-for="(match, index) in eloSummary.matchup_win_scores" :key="index">
                  <td>U{{ match.candidate_update }}</td><td>U{{ match.opponent_update }}</td><td>{{ match.action_mode }}</td>
                  <td>{{ formatMetricValue(match.w_eval) }}</td><td>{{ match.completed_games }}</td>
                  <td>{{ match.wins }} / {{ match.ties }} / {{ match.losses }}</td><td>{{ match.truncated_games }}</td>
                </tr></tbody>
              </table>
            </details>
          <RosterMatchmaking v-if="selected?.config?.roster_source === 'league'" :key="selected.id" :run-id="selected.id" />
            <EvolvingOpponentTable :rows="selected.worker_status?.metrics?.evolving_opponents || []" />
            <OpponentUsageChart :key="selected.id" :metrics="availableMetrics" :run-name="selected.name" @select-metric="chooseMetric" />
            <details v-if="pfspOpponents.length" class="pfsp-details">
              <summary>PFSP scores and sampling details</summary>
              <p class="pfsp-description">{{ metricDefinition('jax/train/pfsp/w') }}</p>
              <div class="pfsp-table-scroll" role="region" aria-label="PFSP opponent details" tabindex="0">
                <table class="pfsp-table" aria-label="PFSP scores and sampling probabilities">
                  <thead>
                    <tr>
                      <th scope="col">Opponent</th>
                      <th scope="col">Mode</th>
                      <th scope="col" class="numeric">w</th>
                      <th scope="col" class="numeric" title="Actual learner wins / tracked completed games. Ties are non-wins; truncations excluded. No smoothing.">Win %</th>
                      <th scope="col" class="numeric" :title="metricDefinition('jax/train/pfsp/ppp_scored')">PPP scored</th>
                      <th scope="col" class="numeric" :title="metricDefinition('jax/train/pfsp/ppp_allowed')">PPP allowed</th>
                      <th scope="col" class="numeric">Games</th>
                      <th scope="col" class="numeric">Effective games</th>
                      <th scope="col" class="numeric">Probability</th>
                    </tr>
                  </thead>
                  <tbody>
                    <tr v-for="opponent in pfspOpponents" :key="opponent.name">
                      <th scope="row">{{ opponent.opponent }} <small v-if="opponent.update !== null">U{{ opponent.update.toLocaleString() }}</small></th>
                      <td>{{ opponent.mode }}</td>
                      <td class="numeric">{{ formatMetricValue(opponent.w) }}<small v-if="opponent.priorOnly">Prior only</small></td>
                      <td class="numeric" :title="opponent.winRate === null ? 'Raw win counts unavailable or no tracked completed games yet.' : `${opponent.wins.toLocaleString()} wins / ${opponent.winRateGames.toLocaleString()} tracked completed games`">
                        {{ opponent.winRate === null ? '—' : `${(opponent.winRate * 100).toFixed(1)}%` }}
                        <small v-if="opponent.winRate !== null && opponent.winRateGames < opponent.games">Partial history</small>
                      </td>
                      <td class="numeric" :title="opponent.pppScored === null ? 'PPP tracking unavailable or no completed offensive possessions yet.' : `${opponent.pointsScored?.toLocaleString() ?? '—'} points / ${opponent.offensivePossessions.toLocaleString()} offensive possessions · tracked since U${opponent.pppStartUpdate?.toLocaleString() ?? '—'}`">
                        {{ opponent.pppScored === null ? '—' : opponent.pppScored.toFixed(2) }}
                      </td>
                      <td class="numeric" :title="opponent.pppAllowed === null ? 'PPP tracking unavailable or no completed defensive possessions yet.' : `${opponent.pointsAllowed?.toLocaleString() ?? '—'} points allowed / ${opponent.defensivePossessions.toLocaleString()} opponent offensive possessions · tracked since U${opponent.pppStartUpdate?.toLocaleString() ?? '—'}`">
                        {{ opponent.pppAllowed === null ? '—' : opponent.pppAllowed.toFixed(2) }}
                      </td>
                      <td class="numeric">{{ opponent.games?.toLocaleString() ?? '—' }}</td>
                      <td class="numeric">{{ formatMetricValue(opponent.effectiveGames) }}</td>
                      <td class="numeric">{{ opponent.probability === null ? '—' : `${(opponent.probability * 100).toFixed(2)}%` }}</td>
                    </tr>
                  </tbody>
                </table>
              </div>
            </details>
            <div class="detail-section-heading metrics-heading">
              <div><h3>MLflow metrics</h3><span>{{ selectedMetricNames.length }} pinned · {{ selectableMetrics.length }} available</span></div>
              <div class="metric-picker">
                <label class="toggle metric-picker-options"><input v-model="showScoringDiagnostics" type="checkbox" /> Include scoring diagnostics and legacy metrics</label>
                <div class="metric-picker-search">
                  <input v-model="metricToAdd" autocomplete="off" aria-label="Metric to add" placeholder="Search or paste a metric name…" @focus="metricPickerOpen = true" @input="metricPickerOpen = true" @blur="closeMetricPicker" @keyup.enter="addMetric" @keydown.esc="metricPickerOpen = false" />
                  <div v-if="metricPickerOpen" class="metric-picker-menu">
                    <button v-for="metric in metricPickerResults" :key="metric.name" type="button" @mousedown.prevent="chooseMetric(metric.name)">
                      <span>{{ metric.name }}</span><small>{{ metric.logged ? formatMetricValue(metric.latest) : 'Not logged yet' }}</small>
                    </button>
                    <p v-if="!metricPickerResults.length">No matching unpinned metrics.</p>
                  </div>
                </div>
                <button type="button" :disabled="!availableMetricNames.has(metricToAdd.trim()) || selectedMetricNames.length >= MAX_SELECTED_METRICS" @click="addMetric">Add</button>
              </div>
            </div>
            <p v-if="metricsError" class="metric-error">{{ metricsError }}</p>
            <div v-if="!selected.mlflow_run_id" class="empty-metrics">Waiting for the MLflow run to start…</div>
            <div v-else-if="metricCards.length">
              <section v-for="group in metricCardGroups" :key="group.name">
                <h3>{{ group.name }}</h3>
                <div class="sparkline-grid">
              <article v-for="metric in group.metrics" :key="metric.name" class="sparkline-card">
                <div class="sparkline-card-heading">
                  <div><strong>{{ metricLabel(metric.name) }}</strong><small :title="metric.name">{{ metric.name }}</small></div>
                  <div class="chart-actions">
                    <button v-if="metric.points.length" type="button" class="chart-download" :aria-label="`Download ${metric.name} graph as PNG`" title="Download PNG" @click="downloadMetricChart($event, metric)">↓ PNG</button>
                    <button type="button" :aria-label="`Unpin ${metric.name}`" :title="`Unpin ${metric.name}`" @click="removeMetric(metric.name)">×</button>
                  </div>
                </div>
                <small v-if="metricDefinition(metric.name)">{{ metricDefinition(metric.name) }}</small>
                <template v-if="metric.points.length">
                  <div class="metric-value">{{ formatMetricValue(metricStats(metric.points).latest) }} <small>step {{ metricStats(metric.points).step.toLocaleString() }}</small></div>
                  <svg class="sparkline" viewBox="0 0 300 82" preserveAspectRatio="none" role="img" :aria-label="`${metric.name} trend`">
                    <polyline :points="sparklinePoints(metric.points)" />
                  </svg>
                  <div class="metric-range"><span>min {{ formatMetricValue(metricStats(metric.points).min) }}</span><span>max {{ formatMetricValue(metricStats(metric.points).max) }}</span></div>
                </template>
                <div v-else class="sparkline-empty">{{ metric.available ? (metricsLoading ? 'Loading…' : 'No history yet') : 'Not logged by this run yet' }}</div>
              </article>
                </div>
              </section>
            </div>
            <div v-else class="empty-metrics">Add a metric to begin monitoring.</div>
          </div>
          <div class="panel metadata">
            <h3>Runtime</h3>
            <dl>
              <div><dt>PID</dt><dd>{{ selected.pid || '—' }}</dd></div>
              <div><dt>Launch Git commit</dt><dd class="mono">{{ launchGitCommit(selected) }}</dd></div>
              <div><dt>Launch worktree</dt><dd>{{ launchWorktreeState(selected) }}</dd></div>
              <div><dt>MLflow tracking URI</dt><dd>{{ selected.config.mlflow_tracking_uri }}</dd></div>
              <div><dt>MLflow experiment</dt><dd>{{ selected.config.mlflow_experiment_name }}</dd></div>
              <div><dt>Started</dt><dd>{{ formatDate(selected.started_at) }}</dd></div>
              <div><dt>Latest checkpoint</dt><dd>{{ selected.checkpoint_path || 'Pending' }}</dd></div>
              <div><dt>Log file</dt><dd>{{ selected.log_file }}</dd></div>
              <div v-if="selected.error_message"><dt>Error</dt><dd class="error-text">{{ selected.error_message }}</dd></div>
            </dl>
          </div>
          <div class="panel run-command-panel">
            <div class="detail-section-heading">
              <div><h3>Launch command</h3><span>Equivalent CLI command for this worker invocation</span></div>
            </div>
            <pre>{{ selected.display_command }}</pre>
          </div>
          <div class="panel run-config-panel">
            <div class="detail-section-heading">
              <div><h3>Resolved configuration</h3><span>{{ selected.resolved_config?.length || 0 }} read-only settings used by this run</span></div>
              <input v-model="runConfigSearch" aria-label="Search run configuration" placeholder="Search config, value, type, or category…" />
            </div>
            <div class="readonly-config-list">
              <article v-for="field in filteredRunConfig" :key="field.name" class="readonly-config-row">
                <div class="readonly-config-name">
                  <strong>{{ field.name }}</strong>
                  <span>{{ field.type }}</span>
                  <span>{{ field.category }}</span>
                  <small>{{ field.help }}</small>
                </div>
                <code>{{ formatRunConfigValue(field.value) }}</code>
              </article>
              <p v-if="!filteredRunConfig.length" class="empty-config-search">No configuration settings match this search.</p>
            </div>
          </div>
          <div class="panel logs-panel">
            <div class="logs-heading"><h3>Worker log</h3><span>Last 100 KB</span></div>
            <pre>{{ logs || 'Waiting for worker output…' }}</pre>
          </div>
        </template>
      </section>
    </main>
  </div>
</template>
