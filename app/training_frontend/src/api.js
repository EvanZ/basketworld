const API_ROOT = import.meta.env?.VITE_TRAINING_API_URL || '/api/v1'

export function responseErrorMessage(payload, status) {
  const detail = payload?.detail
  if (typeof detail === 'string') return detail
  if (typeof detail?.message === 'string') return detail.message
  if (Array.isArray(detail)) {
    const messages = detail
      .map((item) => item?.msg)
      .filter((message) => typeof message === 'string' && message.trim())
      .map((message) => message.replace(/^Value error,\s*/i, ''))
    if (messages.length) return [...new Set(messages)].join(' ')
  }
  return `Request failed (${status})`
}

async function request(path, options = {}) {
  const response = await fetch(`${API_ROOT}${path}`, {
    headers: { 'Content-Type': 'application/json', ...(options.headers || {}) },
    ...options,
  })
  if (!response.ok) {
    const payload = await response.json().catch(() => ({}))
    const detail = payload.detail
    const message = responseErrorMessage(payload, response.status)
    const error = new Error(message)
    error.status = response.status
    error.detail = detail
    throw error
  }
  return response.json()
}

async function requestText(path) {
  const response = await fetch(`${API_ROOT}${path}`)
  if (!response.ok) throw new Error(`Request failed (${response.status})`)
  return response.text()
}

export const api = {
  createExploiter: (sourceRunId, checkpointPath, additionalUpdates = 1000, entropyCoefficient = null) => request('/exploiter-experiments', {
    method: 'POST', body: JSON.stringify({source_run_id: sourceRunId, checkpoint_path: checkpointPath,
      additional_updates: additionalUpdates, entropy_coefficient: entropyCoefficient}),
  }),
  exploiterReport: id => request(`/exploiter-experiments/${id}`),
  stopExploiter: id => request(`/exploiter-experiments/${id}/stop`, {method:'POST'}),
  workerSlot: () => request('/worker-slot'),
  listSeasons: id => request(`/leagues/${id}/seasons`),
  getSeason: id => request(`/seasons/${id}`),
  seasonCheckpoints: id => request(`/runs/${id}/season-checkpoints`),
  previewSeason: payload => request('/seasons/preview', {method:'POST', body:JSON.stringify(payload)}),
  createSeason: payload => request('/seasons', {method:'POST', body:JSON.stringify(payload)}),
  seasonAction: (id, action) => request(`/seasons/${id}/${action}`, {method:'POST'}),
  deleteSeason: (id, name) => request(`/seasons/${id}`, {method:'DELETE', body:JSON.stringify({name})}),
  seasonGame: (id, gameId) => request(`/seasons/${id}/games/${encodeURIComponent(gameId)}`),
  leagueOptions: () => request('/leagues/options'),
  listLeagues: (includeArchived = false) => request(`/leagues?include_archived=${includeArchived}`),
  getLeague: (id) => request(`/leagues/${id}`),
  deleteLeague: (id, revision, name) => request(`/leagues/${id}`, { method: 'DELETE', body: JSON.stringify({revision, name}) }),
  createLeague: (payload) => request('/leagues', { method: 'POST', body: JSON.stringify(payload) }),
  saveLeagueDraft: (id, payload) => request(`/leagues/${id}/draft`, { method: 'PUT', body: JSON.stringify(payload) }),
  publishLeague: (id, revision) => request(`/leagues/${id}/versions`, { method: 'POST', body: JSON.stringify({revision}) }),
  getLeagueVersion: (id, version) => request(`/leagues/${id}/versions/${version}`),
  archiveLeague: (id, archived, version = null) => request(`/leagues/${id}${version === null ? '' : `/versions/${version}`}/archive`, { method: 'POST', body: JSON.stringify({archived}) }),
  getConfigSchema: () => request('/config-schema'),
  importMlflowRun: (trackingUri, runId) => request('/mlflow/import-run', {
    method: 'POST',
    body: JSON.stringify({ tracking_uri: trackingUri, run_id: runId }),
  }),
  listRuns: () => request('/runs'),
  getRun: (id) => request(`/runs/${id}`),
  rosterMatchmaking: (id) => request(`/runs/${id}/roster-matchmaking`),
  getLogs: (id) => requestText(`/runs/${id}/logs`),
  getMetricCatalog: (id) => request(`/runs/${id}/metrics/catalog`),
  getHistoricalElo: (id) => request(`/runs/${id}/elo`),
  getMetricHistories: (id, names) => {
    const params = new URLSearchParams()
    names.forEach((name) => params.append('names', name))
    params.set('max_points', '240')
    return request(`/runs/${id}/metrics?${params.toString()}`)
  },
  previewRun: (config) => request('/runs/preview', {
    method: 'POST',
    body: JSON.stringify(config),
  }),
  createRun: (config, idempotencyKey) => request('/runs', {
    method: 'POST',
    body: JSON.stringify({ config, idempotency_key: idempotencyKey }),
  }),
  restartRun: (id, idempotencyKey) => request(`/runs/${id}/restart`, {
    method: 'POST',
    body: JSON.stringify({ idempotency_key: idempotencyKey }),
  }),
  resumeRun: (id, confirmProvenanceMismatch = false, additionalHistoricalEvalUpdates = [], entropyCoefficient = null) => request(`/runs/${id}/resume`, {
    method: 'POST',
    body: JSON.stringify({
      confirm_provenance_mismatch: confirmProvenanceMismatch,
      additional_historical_eval_updates: additionalHistoricalEvalUpdates,
      entropy_coefficient: entropyCoefficient,
    }),
  }),
  continueRun: (
    id,
    additionalUpdates,
    additionalHistoricalEvalUpdates = [],
    confirmProvenanceMismatch = false,
  ) => request(`/runs/${id}/continue`, {
    method: 'POST',
    body: JSON.stringify({
      additional_updates: additionalUpdates,
      additional_historical_eval_updates: additionalHistoricalEvalUpdates,
      confirm_provenance_mismatch: confirmProvenanceMismatch,
    }),
  }),
  action: (id, action) => request(`/runs/${id}/${action}`, { method: 'POST' }),
}
