import { createEpisodeExport, createEpisodeGifExport } from '../utils/episodeExport';

// Determine the backend base URL.
// Priority:
//  1. Vite env variable VITE_API_BASE_URL (e.g., set in .env or at build time)
//  2. Default to localhost:8080 (common alternative when 8000 is occupied)
//     You can of course change this to any port that matches your FastAPI server.

const API_BASE_URL = import.meta.env?.VITE_API_BASE_URL || 'http://localhost:8080';
const PLAYABLE_SESSION_HEADER = 'X-Playable-Session-Id';
const PLAYABLE_SESSION_STORAGE_KEY = 'basketworld.playable.session_id';

let playableSessionIdCache = null;

function getPlayableSessionStorage() {
  if (typeof window === 'undefined') return null;
  try {
    return window.sessionStorage;
  } catch {
    return null;
  }
}

function getPlayableSessionId() {
  if (playableSessionIdCache) return playableSessionIdCache;
  const storage = getPlayableSessionStorage();
  if (!storage) return null;
  const fromStorage = String(storage.getItem(PLAYABLE_SESSION_STORAGE_KEY) || '').trim();
  if (!fromStorage) return null;
  playableSessionIdCache = fromStorage;
  return playableSessionIdCache;
}

function setPlayableSessionId(nextSessionId) {
  const normalized = String(nextSessionId || '').trim();
  if (!normalized) return;
  playableSessionIdCache = normalized;
  const storage = getPlayableSessionStorage();
  if (!storage) return;
  storage.setItem(PLAYABLE_SESSION_STORAGE_KEY, normalized);
}

function getPlayableSessionHeaders() {
  const sessionId = getPlayableSessionId();
  if (!sessionId) return {};
  return { [PLAYABLE_SESSION_HEADER]: sessionId };
}

async function parsePlayableJsonResponse(response) {
  const headerSessionId = String(response.headers?.get(PLAYABLE_SESSION_HEADER) || '').trim();
  if (headerSessionId) {
    setPlayableSessionId(headerSessionId);
  }

  const payload = await response.json();
  const bodySessionId = String(payload?.session_id || '').trim();
  if (bodySessionId) {
    setPlayableSessionId(bodySessionId);
  }
  return payload;
}

export async function initGame(options = {}) {
    const {
        runId,
        userTeamName,
        offensePolicyName = null,
        defensePolicyName = null,
        unifiedPolicyName = null,
        opponentUnifiedPolicyName = null,
        multiPossessionLimit = null,
        episodeEndMode = null,
        gameClockSeconds = null,
        overtimeSeconds = null,
    } = options || {};
    const response = await fetch(`${API_BASE_URL}/api/init_game`, {
        method: 'POST',
        headers: {
            'Content-Type': 'application/json',
        },
        body: JSON.stringify({
            run_id: runId,
            user_team_name: userTeamName,
            offense_policy_name: offensePolicyName,
            defense_policy_name: defensePolicyName,
            unified_policy_name: unifiedPolicyName,
            opponent_unified_policy_name: opponentUnifiedPolicyName,
            multi_possession_limit: multiPossessionLimit,
            episode_end_mode: episodeEndMode,
            game_clock_seconds: gameClockSeconds,
            overtime_seconds: overtimeSeconds,
        }),
    });
    if (!response.ok) {
        const errorData = await response.json().catch(() => ({ detail: 'Failed to parse error from initGame' }));
        console.error('[API] initGame failed:', response.status, errorData);
        throw new Error(errorData.detail || 'Failed to initialize game');
    }
    return response.json();
}

export async function initTemplateSandbox(payload = {}) {
    const response = await fetch(`${API_BASE_URL}/api/template_bootstrap`, {
        method: 'POST',
        headers: {
            'Content-Type': 'application/json',
        },
        body: JSON.stringify(payload || {}),
    });
    if (!response.ok) {
        const errorData = await response.json().catch(() => ({ detail: 'Failed to initialize template sandbox' }));
        console.error('[API] initTemplateSandbox failed:', response.status, errorData);
        throw new Error(errorData.detail || 'Failed to initialize template sandbox');
    }
    return response.json();
}

export async function applyStartTemplate(templateId, mirrored = null, applyToState = true, seed = null) {
  const response = await fetch(`${API_BASE_URL}/api/apply_start_template`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      template_id: templateId,
      mirrored,
      apply_to_state: Boolean(applyToState),
      seed,
    }),
  });
  if (!response.ok) {
    const err = await response.json().catch(() => ({}));
    throw new Error(err.detail || 'Failed to apply start template');
  }
  return response.json();
}

export async function loadStartTemplateLibrary(path) {
  const response = await fetch(`${API_BASE_URL}/api/load_start_template_library`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ path }),
  });
  if (!response.ok) {
    const err = await response.json().catch(() => ({}));
    throw new Error(err.detail || 'Failed to load start template library');
  }
  return response.json();
}

export async function importStartTemplateLibrary(filename, contents) {
  const response = await fetch(`${API_BASE_URL}/api/import_start_template_library`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      filename,
      contents,
    }),
  });
  if (!response.ok) {
    const err = await response.json().catch(() => ({}));
    throw new Error(err.detail || 'Failed to import start template library');
  }
  return response.json();
}

export async function setStartTemplateLibrary(library, source = 'session_editor', path = null) {
  const response = await fetch(`${API_BASE_URL}/api/set_start_template_library`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      library,
      source,
      path,
    }),
  });
  if (!response.ok) {
    const err = await response.json().catch(() => ({}));
    throw new Error(err.detail || 'Failed to update start template library');
  }
  return response.json();
}

export async function saveStartTemplateLibrary(path, library) {
  const response = await fetch(`${API_BASE_URL}/api/save_start_template_library`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      path,
      library,
    }),
  });
  if (!response.ok) {
    const err = await response.json().catch(() => ({}));
    throw new Error(err.detail || 'Failed to save start template library');
  }
  return response.json();
}

async function stepGameRequest(actions, playerDeterministic = null, opponentDeterministic = null, mctsOptions = null, fastMode = false, replaySessionId = null) {
    console.log('[API] Sending step request with actions:', actions, 'playerDeterministic:', playerDeterministic, 'opponentDeterministic:', opponentDeterministic, 'mctsOptions:', mctsOptions, 'fastMode:', fastMode);
    const response = await fetch(`${API_BASE_URL}/api/step`, {
        method: 'POST',
        headers: {
            'Content-Type': 'application/json',
        },
        body: JSON.stringify({ 
            actions,
            situation_token: situationToken,
            player_deterministic: playerDeterministic,
            opponent_deterministic: opponentDeterministic,
            replay_session_id: replaySessionId,
            fast_mode: Boolean(fastMode),
            use_mcts: mctsOptions?.use_mcts || false,
            mcts_player_id: mctsOptions?.player_id ?? null,
            mcts_player_ids: mctsOptions?.player_ids ?? null,
            mcts_max_depth: mctsOptions?.max_depth ?? null,
            mcts_time_budget_ms: mctsOptions?.time_budget_ms ?? null,
            mcts_exploration_c: mctsOptions?.exploration_c ?? null,
            mcts_use_priors: mctsOptions?.use_priors ?? null,
        }),
    });
    if (!response.ok) {
        const errorData = await response.json().catch(() => ({ detail: 'Failed to take step' }));
        console.error('[API] stepGame failed:', response.status, errorData);
        throw new Error(errorData.detail || 'Failed to take step');
    }
    return response.json();
}

export async function getReboundPreview(options = {}) {
  const response = await fetch(`${API_BASE_URL}/api/rebound_preview`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(options || {}),
  });
  if (!response.ok) {
    const err = await response.json().catch(() => ({}));
    throw new Error(err.detail || 'Failed to compute rebound preview');
  }
  return response.json();
}

export async function mctsAdvise(options = {}) {
  const response = await fetch(`${API_BASE_URL}/api/mcts_advise`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      player_id: options.player_id ?? null,
      max_depth: options.max_depth ?? null,
      time_budget_ms: options.time_budget_ms ?? null,
      exploration_c: options.exploration_c ?? null,
      use_priors: options.use_priors ?? true,
    }),
  });
  if (!response.ok) {
    const err = await response.json().catch(() => ({}));
    throw new Error(err.detail || 'Failed to get MCTS advice');
  }
  return response.json();
}

export async function getActionValues(playerId) {
    const response = await fetch(`${API_BASE_URL}/api/action_values/${playerId}`);
    if (!response.ok) {
        const errorData = await response.json().catch(() => ({ detail: 'Failed to fetch action values' }));
        console.error('[API] getActionValues failed:', response.status, errorData);
        throw new Error(errorData.detail || 'Failed to fetch action values');
    }
    return response.json();
}

export const getShotProbability = async (playerId) => {
  const url = `${API_BASE_URL}/api/shot_probability/${playerId}`;
  console.log('[API] getShotProbability →', url);
  const response = await fetch(url);
  if (!response.ok) {
    const text = await response.text().catch(() => '');
    console.error('[API] getShotProbability failed:', response.status, response.statusText, text);
    throw new Error(`Failed to get shot probability: ${response.statusText}`);
  }
  const json = await response.json();
  console.log('[API] getShotProbability ←', json);
  return json;
};

export const getPassStealProbabilities = async () => {
  const url = `${API_BASE_URL}/api/pass_steal_probabilities`;
  console.log('[API] getPassStealProbabilities →', url);
  const response = await fetch(url);
  if (!response.ok) {
    const text = await response.text().catch(() => '');
    console.error('[API] getPassStealProbabilities failed:', response.status, response.statusText, text);
    throw new Error(`Failed to get pass steal probabilities: ${response.statusText}`);
  }
  const json = await response.json();
  console.log('[API] getPassStealProbabilities ←', json);
  return json;
};

export const getStateValues = async () => {
  const url = `${API_BASE_URL}/api/state_values`;
  console.log('[API] getStateValues →', url);
  const response = await fetch(url);
  if (!response.ok) {
    const text = await response.text().catch(() => '');
    console.error('[API] getStateValues failed:', response.status, response.statusText, text);
    throw new Error(`Failed to get state values: ${response.statusText}`);
  }
  const json = await response.json();
  console.log('[API] getStateValues ←', json);
  return json;
};

export const getRewards = async () => {
  const response = await fetch(`${API_BASE_URL}/api/rewards`);
  if (!response.ok) {
    throw new Error(`Failed to get rewards: ${response.statusText}`);
  }
  return response.json();
};

export async function saveEpisode() {
    const response = await fetch(`${API_BASE_URL}/api/save_episode`, {
        method: 'POST'
    });
    if (!response.ok) {
        const errorData = await response.json().catch(() => ({ detail: 'Failed to save episode' }));
        console.error('[API] saveEpisode failed:', response.status, errorData);
        throw new Error(errorData.detail || 'Failed to save episode');
    }
    return response.json();
}

export async function saveEpisodeFromPngs(frames, durations, stepDurationMs) {
    const writer = await startEpisodeGifExport();
    try {
        for (let index = 0; index < frames.length; index += 1) {
            await writer.append(frames[index], durations?.[index] ?? (stepDurationMs || 1000) / 1000);
        }
        return await writer.finish();
    } finally {
        await writer.abort().catch((error) => console.warn('Could not clean up GIF export:', error));
    }
}

export function startEpisodeGifExport() {
    return createEpisodeGifExport(API_BASE_URL);
}

export function startEpisodeExport(format = 'mp4', options = {}) {
    return createEpisodeExport(API_BASE_URL, format, fetch, options);
}

export async function renderGifFromPngs(frames, durations, stepDurationMs) {
    const payload = { frames };
    if (Array.isArray(durations)) {
        payload.durations = durations;
    }
    if (typeof stepDurationMs === 'number') {
        payload.step_duration_ms = stepDurationMs;
    }
    const response = await fetch(`${API_BASE_URL}/api/render_gif_from_pngs`, {
        method: 'POST',
        headers: {
            'Content-Type': 'application/json',
        },
        body: JSON.stringify(payload),
    });
    if (!response.ok) {
        const errorData = await response.json().catch(() => ({ detail: 'Failed to render GIF from PNGs' }));
        console.error('[API] renderGifFromPngs failed:', response.status, errorData);
        throw new Error(errorData.detail || 'Failed to render GIF from PNGs');
    }
    return response.blob();
}

export async function getTrainingLeagueRosters() {
    const response = await fetch(`${API_BASE_URL}/api/training_league_rosters`);
    if (!response.ok) throw new Error('Could not load the checkpoint’s training league.');
    return response.json();
}

export async function loadLeagueRosters(payload) {
    const response = await fetch(`${API_BASE_URL}/api/load_league_rosters`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || 'Could not load league rosters.');
    return data;
}

async function startSelfPlayRequest(options = null, fastMode = false) {
    const payload = options && typeof options === 'object'
        ? {
            template_id: options.templateId || null,
            template_mirrored: options.mirrored ?? null,
            template_seed: options.seed ?? null,
        }
        : {};
    payload.fast_mode = Boolean(fastMode);
    payload.situation_token = situationToken;
    const response = await fetch(`${API_BASE_URL}/api/start_self_play`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
    });
    if (!response.ok) {
        const errorData = await response.json().catch(() => ({ detail: 'Failed to start self-play' }));
        console.error('[API] startSelfPlay failed:', response.status, errorData);
        throw new Error(errorData.detail || 'Failed to start self-play');
    }
    return response.json();
}

export async function prepareFastSelfPlay() {
    const response = await fetch(`${API_BASE_URL}/api/prepare_fast_self_play`, {
        method: 'POST',
    });
    if (!response.ok) {
        const errorData = await response.json().catch(() => ({ detail: 'Failed to prepare Fast Mode' }));
        throw new Error(errorData.detail || 'Failed to prepare Fast Mode');
    }
    return response.json();
}

export async function setMultiPossessionLimit(
    multiPossessionLimit,
    madeBasketRestartMode = null,
    checkDeadlineSteps = null,
    checkSetupSteps = null,
) {
    const payload = { multi_possession_limit: multiPossessionLimit };
    if (madeBasketRestartMode) payload.made_basket_restart_mode = madeBasketRestartMode;
    if (checkDeadlineSteps !== null && checkDeadlineSteps !== undefined) {
        payload.check_deadline_steps = checkDeadlineSteps;
    }
    if (checkSetupSteps !== null && checkSetupSteps !== undefined) {
        payload.check_setup_steps = checkSetupSteps;
    }
    const response = await fetch(`${API_BASE_URL}/api/set_multi_possession_limit`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
    });
    if (!response.ok) {
        const errorData = await response.json().catch(() => ({ detail: 'Failed to restart multi-possession game' }));
        const message = response.status === 404
            ? 'Backend restart required: the running backend does not yet provide in-place possession restarts.'
            : (errorData.detail || 'Failed to restart multi-possession game');
        const error = new Error(message);
        error.status = response.status;
        throw error;
    }
    return response.json();
}

export async function replayLastEpisode() {
    const response = await fetch(`${API_BASE_URL}/api/replay_last_episode`, {
        method: 'POST'
    });
    if (!response.ok) {
        const errorData = await response.json().catch(() => ({ detail: 'Failed to replay last episode' }));
        console.error('[API] replayLastEpisode failed:', response.status, errorData);
        throw new Error(errorData.detail || 'Failed to replay last episode');
    }
    return response.json();
}

export async function listPolicies(runId) {
    const response = await fetch(`${API_BASE_URL}/api/list_policies`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ run_id: runId }),
    });
    if (!response.ok) {
        const errorData = await response.json().catch(() => ({ detail: 'Failed to list policies' }));
        console.error('[API] listPolicies failed:', response.status, errorData);
        throw new Error(errorData.detail || 'Failed to list policies');
    }
    return response.json();
} 

export async function listRecentTrainingRuns(limit = 8) {
    const params = new URLSearchParams({ limit: String(limit) });
    const response = await fetch(`${API_BASE_URL}/api/training/runs?${params.toString()}`);
    if (!response.ok) {
        const errorData = await response.json().catch(() => ({ detail: 'Failed to list training runs' }));
        throw new Error(errorData.detail || 'Failed to list training runs');
    }
    return response.json();
}

// --- Phi Shaping API ---
export async function getPhiParams() {
  const response = await fetch(`${API_BASE_URL}/api/phi_params`);
  if (!response.ok) throw new Error('Failed to get phi params');
  return response.json();
}

export async function setPhiParams(payload) {
  const response = await fetch(`${API_BASE_URL}/api/phi_params`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload || {}),
  });
  if (!response.ok) {
    const err = await response.json().catch(() => ({}));
    throw new Error(err.detail || 'Failed to set phi params');
  }
  return response.json();
}

export async function getPhiLog() {
  const response = await fetch(`${API_BASE_URL}/api/phi_log`);
  if (!response.ok) throw new Error('Failed to get phi log');
  return response.json();
}

export async function runEvaluation(
  numEpisodes = 100,
  playerDeterministic = false,
  opponentDeterministic = true,
  customSetup = null,
  randomizeOffensePermutation = false,
  intentSelectionMode = 'learned_sample',
  startTemplateOptions = null,
  envOverrides = null,
  actionModeMatrix = false,
  evalSeed = null,
) {
  const templateOptions = startTemplateOptions || {};
  const response = await fetch(`${API_BASE_URL}/api/run_evaluation`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ 
      num_episodes: numEpisodes, 
      player_deterministic: playerDeterministic,
      opponent_deterministic: opponentDeterministic,
      action_mode_matrix: Boolean(actionModeMatrix),
      eval_seed: (
        evalSeed !== null
        && evalSeed !== undefined
        && Number.isFinite(Number(evalSeed))
      ) ? Number(evalSeed) : null,
      custom_setup: customSetup || null,
      randomize_offense_permutation: Boolean(randomizeOffensePermutation),
      intent_selection_mode: String(intentSelectionMode || 'learned_sample'),
      start_template_mode: String(templateOptions.mode || 'checkpoint'),
      start_template_prob: templateOptions.prob ?? null,
      start_template_jitter_scale: templateOptions.jitterScale ?? null,
      start_template_mirror_prob: templateOptions.mirrorProb ?? null,
      env_overrides: envOverrides && typeof envOverrides === 'object' ? envOverrides : null,
    }),
  });
  if (!response.ok) {
    const err = await response.json().catch(() => ({}));
    throw new Error(err.detail || 'Failed to run evaluation');
  }
  return response.json();
}

export async function getEvaluationProgress() {
  const response = await fetch(`${API_BASE_URL}/api/evaluation_progress`);
  if (!response.ok) {
    const err = await response.json().catch(() => ({}));
    throw new Error(err.detail || 'Failed to get evaluation progress');
  }
  return response.json();
}

export async function sampleEvalPlayerSkills(seed = null) {
  const query = (
    seed !== null
    && seed !== undefined
    && Number.isFinite(Number(seed))
  ) ? `?seed=${encodeURIComponent(Number(seed))}` : '';
  const response = await fetch(`${API_BASE_URL}/api/sample_eval_player_skills${query}`, {
    method: 'POST',
  });
  if (!response.ok) {
    const err = await response.json().catch(() => ({}));
    throw new Error(err.detail || 'Failed to sample evaluation roster');
  }
  return response.json();
}

export async function previewPassSteal(positions, ballHolder) {
  const response = await fetch(`${API_BASE_URL}/api/pass_steal_preview`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      positions,
      ball_holder: ballHolder,
    }),
  });
  if (!response.ok) {
    const err = await response.json().catch(() => ({}));
    throw new Error(err.detail || 'Failed to preview pass steal probabilities');
  }
  return response.json();
}

export async function updatePlayerPosition(playerId, q, r) {
  const response = await fetch(`${API_BASE_URL}/api/update_player_position`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ player_id: playerId, q, r }),
  });
  if (!response.ok) {
    const err = await response.json().catch(() => ({}));
    throw new Error(err.detail || 'Failed to update player position');
  }
  return response.json();
}

export async function batchUpdatePlayerPositions(updates) {
  const response = await fetch(`${API_BASE_URL}/api/batch_update_player_positions`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ updates }),
  });
  if (!response.ok) {
    const err = await response.json().catch(() => ({}));
    throw new Error(err.detail || 'Failed to batch update player positions');
  }
  return response.json();
}

export async function setShotClock(delta) {
  const response = await fetch(`${API_BASE_URL}/api/set_shot_clock`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ delta }),
  });
  if (!response.ok) {
    const err = await response.json().catch(() => ({}));
    throw new Error(err.detail || 'Failed to set shot clock');
  }
  return response.json();
}

export async function setBallHolder(playerId) {
  const response = await fetch(`${API_BASE_URL}/api/set_ball_holder`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ player_id: playerId }),
  });
  if (!response.ok) {
    const err = await response.json().catch(() => ({}));
    throw new Error(err.detail || 'Failed to set ball holder');
  }
  return response.json();
}

export async function setIntentState(payload = {}) {
  const response = await fetch(`${API_BASE_URL}/api/set_intent_state`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  if (!response.ok) {
    const err = await response.json().catch(() => ({}));
    throw new Error(err.detail || 'Failed to set intent state');
  }
  return response.json();
}

export async function captureCounterfactualSnapshot() {
  const response = await fetch(`${API_BASE_URL}/api/capture_counterfactual_snapshot`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
  });
  if (!response.ok) {
    const err = await response.json().catch(() => ({}));
    throw new Error(err.detail || 'Failed to capture snapshot');
  }
  return response.json();
}

export async function restoreCounterfactualSnapshot() {
  const response = await fetch(`${API_BASE_URL}/api/restore_counterfactual_snapshot`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
  });
  if (!response.ok) {
    const err = await response.json().catch(() => ({}));
    throw new Error(err.detail || 'Failed to restore snapshot');
  }
  return response.json();
}

export async function replayCounterfactualSnapshot(payload = {}) {
  const response = await fetch(`${API_BASE_URL}/api/replay_counterfactual_snapshot`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      player_deterministic: payload.player_deterministic ?? true,
      opponent_deterministic: payload.opponent_deterministic ?? true,
      max_steps: payload.max_steps ?? 256,
    }),
  });
  if (!response.ok) {
    const err = await response.json().catch(() => ({}));
    throw new Error(err.detail || 'Failed to replay counterfactual snapshot');
  }
  return response.json();
}

export async function setCurrentReboundSkills(payload = {}) {
  const response = await fetch(`${API_BASE_URL}/api/set_current_rebound_skills`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      rebound_skills: Array.isArray(payload.rebound_skills) ? payload.rebound_skills : [],
      rebound_skill_specialists: Array.isArray(payload.rebound_skill_specialists)
        ? payload.rebound_skill_specialists
        : undefined,
    }),
  });
  if (!response.ok) {
    const err = await response.json().catch(() => ({}));
    throw new Error(err.detail || 'Failed to set current rebound skills');
  }
  return response.json();
}

export async function runPlaybookAnalysis(payload = {}) {
  const response = await fetch(`${API_BASE_URL}/api/playbook_analysis`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      intent_indices: Array.isArray(payload.intent_indices) ? payload.intent_indices : [],
      num_rollouts: payload.num_rollouts ?? 16,
      max_steps: payload.max_steps ?? 8,
      run_to_end: payload.run_to_end ?? false,
      use_snapshot: payload.use_snapshot ?? true,
      player_deterministic: payload.player_deterministic ?? false,
      opponent_deterministic: payload.opponent_deterministic ?? true,
    }),
  });
  if (!response.ok) {
    const err = await response.json().catch(() => ({}));
    throw new Error(err.detail || 'Failed to run playbook analysis');
  }
  return response.json();
}

export async function getPlaybookProgress() {
  const response = await fetch(`${API_BASE_URL}/api/playbook_progress`);
  if (!response.ok) {
    const err = await response.json().catch(() => ({}));
    throw new Error(err.detail || 'Failed to fetch playbook progress');
  }
  return response.json();
}

export async function cancelPlaybookAnalysis() {
  const response = await fetch(`${API_BASE_URL}/api/cancel_playbook_analysis`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
  });
  if (!response.ok) {
    const err = await response.json().catch(() => ({}));
    throw new Error(err.detail || 'Failed to cancel playbook analysis');
  }
  return response.json();
}

export async function resetTurnState() {
  const response = await fetch(`${API_BASE_URL}/api/reset_turn_state`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
  });
  if (!response.ok) {
    const err = await response.json().catch(() => ({}));
    throw new Error(err.detail || 'Failed to reset turn state');
  }
  return response.json();
}

export async function swapPolicies(payload = {}) {
  const response = await fetch(`${API_BASE_URL}/api/swap_policies`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  if (!response.ok) {
    const err = await response.json().catch(() => ({}));
    const error = new Error(err.detail || 'Failed to swap policies');
    error.status = response.status;
    throw error;
  }
  return response.json();
}

export async function setOffenseSkills(payload = {}) {
  const response = await fetch(`${API_BASE_URL}/api/offense_skills`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  if (!response.ok) {
    const err = await response.json().catch(() => ({}));
    throw new Error(err.detail || 'Failed to update offense skills');
  }
  return response.json();
}

export async function setPassTargetStrategy(strategy) {
  const response = await fetch(`${API_BASE_URL}/api/set_pass_target_strategy`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ strategy }),
  });
  if (!response.ok) {
    const err = await response.json().catch(() => ({}));
    throw new Error(err.detail || 'Failed to update pass target strategy');
  }
  return response.json();
}

export async function setPassLogitBias(bias) {
  const response = await fetch(`${API_BASE_URL}/api/set_pass_logit_bias`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ bias }),
  });
  if (!response.ok) {
    const err = await response.json().catch(() => ({}));
    throw new Error(err.detail || 'Failed to update pass logit bias');
  }
  return response.json();
}

export async function setShotPressureParams(payload = {}) {
  const response = await fetch(`${API_BASE_URL}/api/set_shot_pressure_params`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  if (!response.ok) {
    const err = await response.json().catch(() => ({}));
    throw new Error(err.detail || 'Failed to update shot pressure parameters');
  }
  return response.json();
}

export async function setPassInterceptionParams(payload = {}) {
  const response = await fetch(`${API_BASE_URL}/api/set_pass_interception_params`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  if (!response.ok) {
    const err = await response.json().catch(() => ({}));
    throw new Error(err.detail || 'Failed to update pass interception parameters');
  }
  return response.json();
}

export async function setDefenderPressureParams(payload = {}) {
  const response = await fetch(`${API_BASE_URL}/api/set_defender_pressure_params`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  if (!response.ok) {
    const err = await response.json().catch(() => ({}));
    throw new Error(err.detail || 'Failed to update defender pressure parameters');
  }
  return response.json();
}

export async function setReboundParams(payload = {}) {
  const response = await fetch(`${API_BASE_URL}/api/set_rebound_params`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  if (!response.ok) {
    const err = await response.json().catch(() => ({}));
    throw new Error(err.detail || 'Failed to update rebound parameters');
  }
  return response.json();
}

export async function getPlayableOptions() {
  const response = await fetch(`${API_BASE_URL}/api/playable/options`);
  if (!response.ok) {
    const err = await response.json().catch(() => ({}));
    throw new Error(err.detail || 'Failed to fetch playable options');
  }
  return response.json();
}

export async function startPlayableGame(playersPerSide, difficulty, periodMode = 'period', periodLengthMinutes = 5) {
  const response = await fetch(`${API_BASE_URL}/api/playable/start`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      ...getPlayableSessionHeaders(),
    },
    body: JSON.stringify({
      players_per_side: Number(playersPerSide),
      difficulty: String(difficulty || '').toLowerCase(),
      period_mode: String(periodMode || 'period').toLowerCase(),
      period_length_minutes: Number(periodLengthMinutes),
    }),
  });
  if (!response.ok) {
    const err = await response.json().catch(() => ({}));
    throw new Error(err.detail || 'Failed to start playable game');
  }
  return parsePlayableJsonResponse(response);
}

export async function startPlayableDemoGame() {
  const response = await fetch(`${API_BASE_URL}/api/playable/demo/start`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      ...getPlayableSessionHeaders(),
    },
  });
  if (!response.ok) {
    const err = await response.json().catch(() => ({}));
    throw new Error(err.detail || 'Failed to start playable demo');
  }
  return parsePlayableJsonResponse(response);
}

export async function takeOverPlayableDemoGame(periodMode = 'period', periodLengthMinutes = 5) {
  const response = await fetch(`${API_BASE_URL}/api/playable/demo/takeover`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      ...getPlayableSessionHeaders(),
    },
    body: JSON.stringify({
      period_mode: String(periodMode || 'period').toLowerCase(),
      period_length_minutes: Number(periodLengthMinutes),
    }),
  });
  if (!response.ok) {
    const err = await response.json().catch(() => ({}));
    throw new Error(err.detail || 'Failed to start playable game from demo');
  }
  return parsePlayableJsonResponse(response);
}

export async function newPlayableGame() {
  const response = await fetch(`${API_BASE_URL}/api/playable/new_game`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      ...getPlayableSessionHeaders(),
    },
  });
  if (!response.ok) {
    const err = await response.json().catch(() => ({}));
    throw new Error(err.detail || 'Failed to start a new playable game');
  }
  return parsePlayableJsonResponse(response);
}

export async function stepPlayableGame(actions = {}, options = {}) {
  const response = await fetch(`${API_BASE_URL}/api/playable/step`, {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      ...getPlayableSessionHeaders(),
    },
    body: JSON.stringify({
      actions,
      auto_user_actions: Boolean(options?.autoUserActions),
    }),
  });
  if (!response.ok) {
    const err = await response.json().catch(() => ({}));
    throw new Error(err.detail || 'Failed to process playable step');
  }
  return parsePlayableJsonResponse(response);
}

export async function getPlayableState() {
  const response = await fetch(`${API_BASE_URL}/api/playable/state`, {
    headers: {
      ...getPlayableSessionHeaders(),
    },
  });
  if (!response.ok) {
    const err = await response.json().catch(() => ({}));
    throw new Error(err.detail || 'Failed to fetch playable state');
  }
  return parsePlayableJsonResponse(response);
}

async function parseSkillRatingsResponse(response, fallbackMessage) {
  if (!response.ok) {
    const error = await response.json().catch(() => ({}));
    throw new Error(error.detail || fallbackMessage);
  }
  return response.json();
}

export async function launchSkillRatingsStudy(payload) {
  const response = await fetch(`${API_BASE_URL}/api/skill-ratings/jobs`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  return parseSkillRatingsResponse(response, 'Failed to launch Skill Ratings study');
}

export async function extendSkillRatingsStudy(payload) {
  const response = await fetch(`${API_BASE_URL}/api/skill-ratings/extensions`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  return parseSkillRatingsResponse(response, 'Failed to extend Skill Ratings study');
}

export async function getSkillRatingsJob(jobId) {
  const response = await fetch(`${API_BASE_URL}/api/skill-ratings/jobs/${encodeURIComponent(jobId)}`);
  return parseSkillRatingsResponse(response, 'Failed to fetch Skill Ratings progress');
}

export async function getActiveSkillRatingsJob() {
  const response = await fetch(`${API_BASE_URL}/api/skill-ratings/jobs/active`);
  return parseSkillRatingsResponse(response, 'Failed to find the active Skill Ratings study');
}

export async function listSkillRatingsReports(artifactDir) {
  const query = new URLSearchParams({ artifact_dir: artifactDir });
  const response = await fetch(`${API_BASE_URL}/api/skill-ratings/reports?${query.toString()}`);
  return parseSkillRatingsResponse(response, 'Failed to list Skill Ratings reports');
}

export async function getSkillRatingsReport(path) {
  const query = new URLSearchParams({ path });
  const response = await fetch(`${API_BASE_URL}/api/skill-ratings/report?${query.toString()}`);
  return parseSkillRatingsResponse(response, 'Failed to load Skill Ratings report');
}

// All state-changing playback requests are drained before a situation boundary.
let situationToken = null;
const pendingGameRequests = new Set();
export function setSituationToken(value) { situationToken = value || null; }
function trackGameRequest(promise) {
    pendingGameRequests.add(promise);
    promise.then(() => pendingGameRequests.delete(promise), () => pendingGameRequests.delete(promise));
    return promise;
}
export function stepGame(...args) { return trackGameRequest(stepGameRequest(...args)); }
export function startSelfPlay(...args) { return trackGameRequest(startSelfPlayRequest(...args)); }
export async function waitForGameRequests() {
    while (pendingGameRequests.size) await Promise.allSettled([...pendingGameRequests]);
}
export async function getRecordedAttention(frameId) {
    const response = await fetch(`${API_BASE_URL}/api/recorded_attention`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ frame_id: frameId }),
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || 'Could not inspect recorded attention');
    return data.obs_tokens;
}
export async function editSituation(command, token = null, draft = null, frameId = null) {
    const response = await fetch(`${API_BASE_URL}/api/situation`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ command, token, draft, frame_id: frameId }),
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || 'Situation operation failed');
    if (command !== 'preview') setSituationToken(data.state?.situation?.token);
    return data;
}

export async function situationAnalysisRequest(path = '', payload = undefined) {
    const response = await fetch(`${API_BASE_URL}/api/situation/analyses${path}`, payload === undefined ? {} : {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload),
    });
    const data = await response.json();
    if (!response.ok) throw new Error(typeof data.detail === 'string' ? data.detail : 'Action comparison request failed');
    return data;
}
