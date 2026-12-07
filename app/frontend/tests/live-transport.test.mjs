import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { createRequire } from 'node:module';
import vm from 'node:vm';

const require = createRequire(new URL('../package.json', import.meta.url));
const { parse } = require('@babel/parser');
const app = await readFile(new URL('../src/App.vue', import.meta.url), 'utf8');
const source = app.match(/<script setup>([\s\S]*?)<\/script>/)[1];
const names = new Set(['stepForward', 'stepBackward', 'togglePlayback', 'applyReplayStateAtIndex', 'handleSituation']);
const functions = parse(source, { sourceType: 'module' }).program.body
  .filter(node => node.type === 'FunctionDeclaration' && names.has(node.id.name))
  .map(node => source.slice(node.start, node.end)).join('\n');

function setup() {
  const frames = [{ step: 0 }, { step: 1, result: 'made shot' }, { step: 2, result: 'turnover' }];
  const calls = { advance: 0, start: 0, load: 0, replay: [] };
  const c = { cloneState: structuredClone, syncPolicyProbsFromState() {}, calls, gameSessionId: 1 };
  for (const key of ['transportBusy', 'situationDraft', 'situationBusy', 'situationActive', 'isStepRunning',
    'isSelfPlaying', 'selfPlayStarting', 'isReplaying', 'isReplayPaused', 'isManualStepping', 'liveReplay',
    'isLoading', 'isBallHolderUpdating', 'isPolicySwapping', 'isEvaluating', 'templateSandboxMode', 'liveButtonsDisabled', 'fastSelfPlayMode']) c[key] = { value: false };
  Object.assign(c, { replayStates: { value: frames }, currentStepIndex: { value: 2 },
    gameHistory: { value: frames }, gameState: { value: frames[2] }, error: { value: null },
    stopSelfPlay() { c.isSelfPlaying.value = false; c.selfPlayStarting.value = false; },
    cancelReplayAnimation() { c.isReplaying.value = false; c.isReplayPaused.value = false; },
    toggleReplayPause() { c.isReplayPaused.value = !c.isReplayPaused.value; },
    async waitForGameRequests() {},
    async handleManualReplay() { calls.load++; c.isManualStepping.value = true; c.liveReplay.value = true; c.currentStepIndex.value = 2; },
    async handleActionsSubmitted(actions, options) { assert.equal(c.isManualStepping.value, false); calls.advance++; calls.stepOptions = options; },
    handleSelfPlayButton(resuming) { calls.start++; calls.resuming = resuming; },
    async animateReplayStates(states, start, live) { calls.replay.push({ states, start, live }); },
  });
  vm.createContext(c); vm.runInContext(functions, c);
  return c;
}

const c = setup();
c.isSelfPlaying.value = true;
await c.stepBackward();
assert.equal(c.isSelfPlaying.value, false);
assert.equal(c.calls.load, 1);
assert.equal(c.currentStepIndex.value, 1);
assert.equal(c.gameState.value.result, 'made shot');
await c.stepBackward();
assert.equal(c.currentStepIndex.value, 0);
assert.equal(c.calls.load, 1);
await c.stepForward();
assert.equal(c.currentStepIndex.value, 1);
assert.equal(c.gameState.value.result, 'made shot');
assert.equal(c.calls.advance, 0, 'Recorded forward steps must never reroll outcomes');
await c.togglePlayback();
assert.equal(c.calls.replay[0].start, 2);
assert.equal(c.calls.replay[0].live, true);
assert.equal(c.calls.start, 0, 'Play from the past must replay, not simulate');
await c.stepForward();
assert.equal(c.gameState.value.result, 'turnover');
await c.stepForward();
assert.equal(c.calls.advance, 1, 'Forward at the live edge may advance one new step');
c.isManualStepping.value = true;
await c.togglePlayback();
assert.equal(c.calls.start, 1, 'Play at the live edge may resume self-play');
assert.equal(c.calls.resuming, true);

function actualFunction(name, context) {
  const node = parse(source, { sourceType: 'module' }).program.body.find(n => n.type === 'FunctionDeclaration' && n.id.name === name);
  vm.runInContext(source.slice(node.start, node.end), context);
}
function replaySetup() {
  const r = setup();
  Object.assign(r, {
    replayAnimationRunId: 0, hydrateEpisodeSkillMetadata: states => states,
    selfPlayStepIntervalMs: { value: 0 }, gifStepDurationMs: { value: 200 }, BASE_STEP_DURATION_MS: 200,
    async waitForReplayStep() { assert.equal(r.calls.start, 0, 'Saved outcomes must finish before live play starts'); return true; },
    async waitForCourtAnimation() {}, setTimeout,
  });
  actualFunction('animateReplayStates', r);
  return r;
}
const continuation = replaySetup();
await continuation.animateReplayStates(continuation.replayStates.value, 1, true);
assert.equal(continuation.gameState.value.result, 'turnover');
assert.equal(continuation.calls.start, 1, 'Playback must continue automatically at the original pause point');
assert.equal(continuation.calls.resuming, true);
assert.equal(continuation.isManualStepping.value, false);
for (const finished of [false, true]) {
  const replayOnly = replaySetup();
  replayOnly.replayStates.value.at(-1).done = finished;
  await replayOnly.animateReplayStates(replayOnly.replayStates.value, 1, finished);
  assert.equal(replayOnly.calls.start, 0, 'Imported recordings and finished games must not start live play');
}
for (const interrupt of ['cancel', 'new game']) {
  const r = replaySetup();
  r.waitForCourtAnimation = async () => {
    if (interrupt === 'cancel') r.replayAnimationRunId++;
    else r.gameSessionId++;
  };
  await r.animateReplayStates(r.replayStates.value, 2, true);
  assert.equal(r.calls.start, 0, 'Interrupted playback must not start live play');
}
const finalPause = replaySetup();
finalPause.waitForCourtAnimation = async () => { finalPause.isReplayPaused.value = true; };
finalPause.setTimeout = resume => {
  assert.equal(finalPause.calls.start, 0, 'Pause on the final frame must prevent the handoff');
  finalPause.isReplayPaused.value = false;
  resume();
};
await finalPause.animateReplayStates(finalPause.replayStates.value, 2, true);
assert.equal(finalPause.calls.start, 1);
const resumeOptions = setup();
Object.assign(resumeOptions, {
  activeControlsTab: { value: 'controls' }, fastSelfPlayWarming: { value: false },
  getRandomStartTemplateOptionsFromControls() { assert.fail('Resume must not reset to a template'); },
  controlsRef: { value: { getSelectedActions() { assert.fail('Resume must not force stale actions'); } } },
  handleSelfPlay(selections, template) { assert.equal(selections, null); assert.equal(template, null); resumeOptions.calls.start++; },
});
actualFunction('handleSelfPlayButton', resumeOptions);
resumeOptions.handleSelfPlayButton(true);
assert.equal(resumeOptions.calls.start, 1);

const scrub = setup();
scrub.timelineTarget = null;
actualFunction('scrubTimeline', scrub);
scrub.isSelfPlaying.value = true;
await scrub.scrubTimeline(0);
assert.equal(scrub.isSelfPlaying.value, false);
assert.equal(scrub.currentStepIndex.value, 0);
assert.equal(scrub.calls.advance, 0, 'Scrubbing must never simulate');
await scrub.scrubTimeline(2);
assert.equal(scrub.gameState.value.result, 'turnover');
assert.equal(scrub.calls.start, 0, 'Jumping to the end stays paused');
const rapid = setup();
rapid.timelineTarget = null;
let releaseScrub;
rapid.waitForGameRequests = () => new Promise(resolve => { releaseScrub = resolve; });
actualFunction('scrubTimeline', rapid);
const loading = rapid.scrubTimeline(0);
await rapid.scrubTimeline(1);
releaseScrub();
await loading;
assert.equal(rapid.currentStepIndex.value, 1, 'The latest drag position wins while loading');
const eventClick = setup();
eventClick.transportPlaying = { value: true };
eventClick.timelineTarget = null;
actualFunction('scrubTimeline', eventClick);
actualFunction('jumpToTimelineEvent', eventClick);
eventClick.jumpToTimelineEvent(0);
assert.equal(eventClick.calls.load, 0, 'Events cannot be selected during playback');
eventClick.transportPlaying.value = false;
eventClick.jumpToTimelineEvent(0);
await new Promise(resolve => setImmediate(resolve));
assert.equal(eventClick.currentStepIndex.value, 0, 'A paused event opens its recorded state');
assert.equal(eventClick.calls.advance, 0);

const legacy = setup();
legacy.isManualStepping.value = true;
await legacy.stepForward();
assert.equal(legacy.calls.advance, 0, 'An imported replay cannot advance the live game');
await legacy.togglePlayback();
assert.equal(legacy.calls.replay[0].start, 0);
const ended = setup();
ended.liveReplay.value = ended.isManualStepping.value = true;
ended.gameState.value = { done: true };
await ended.togglePlayback();
assert.equal(ended.calls.replay[0].start, 0, 'Play at a finished recording restarts replay');
assert.equal(ended.calls.start, 0);
const paused = setup();
paused.isReplaying.value = true;
await paused.togglePlayback();
assert.equal(paused.isReplayPaused.value, true);
assert.equal(paused.calls.start, 0);
const stale = setup();
let release;
stale.waitForGameRequests = () => new Promise(resolve => { release = resolve; });
const advancing = stale.stepForward();
stale.gameSessionId++;
release();
await advancing;
assert.equal(stale.calls.advance, 0, 'A delayed step must not advance a newly loaded game');

const fast = setup();
fast.fastSelfPlayMode.value = true;
await fast.stepForward();
assert.equal(fast.calls.stepOptions.fastMode, true, 'Forward must honor Fast Mode rather than invoke slow diagnostic stepping');
fast.situationActive.value = true;
await fast.stepForward();
assert.equal(fast.calls.stepOptions.fastMode, false, 'Situation steps retain full diagnostics');

// Exercise the actual submit handler as well: the old test mocked away the
// request path that accidentally switched Fast Mode off.
const submit = parse(source, { sourceType: 'module' }).program.body.find(node => node.type === 'FunctionDeclaration' && node.id.name === 'handleActionsSubmitted');
const request = setup();
let sent;
Object.assign(request, {
  aiMode: { value: true }, isMctsStepRunning: { value: false }, mctsOptionsForStep: { value: { use_mcts: true } },
  playerDeterministic: { value: false }, opponentDeterministic: { value: true },
  lastMctsResults: { value: null }, moveHistory: { value: [] },
  usesBackendJointPolicyActions: () => true,
  async stepGame(...args) { sent = args; return { status: 'success', state: { step: 3, fast_mode: true } }; },
  controlsRef: { value: { $refs: { phiRef: { refresh() { assert.fail('Fast stepping must not request slow diagnostics'); } } } } },
  console,
});
request.gameState.value = { step: 2, replay_session_id: 'recording', player_episode_skills: { 0: { dunk: 1 } }, policy_probabilities: { 0: [1] } };
vm.runInContext(source.slice(submit.start, submit.end), request);
await request.handleActionsSubmitted({}, { fastMode: true });
assert.equal(sent[4], true);
assert.equal(sent[3], null);
assert.equal(sent[5], 'recording');
assert.equal(request.gameState.value.step, 3);
assert.equal(request.gameState.value.player_episode_skills[0].dunk, 1);
assert.equal(request.gameState.value.policy_probabilities, null);
assert.equal(request.isStepRunning.value, false);

const historical = setup();
historical.isManualStepping.value = historical.liveReplay.value = true;
historical.applyReplayStateAtIndex(1);
historical.gameState.value.situation_frame_id = 'saved-frame';
Object.assign(historical, {
  preSituationView: null, historicalSituationView: null, situationPreviewRequest: null,
  situationError: { value: '' }, situationSession: { value: {} }, situationSelected: { value: null },
  moveHistory: { value: ['original moves'] }, setSituationToken() {},
  situationDraftFromState: structuredClone,
  async editSituation(command, token, draft, frameId) {
    if (command === 'begin' && !historical.situationActive.value) assert.equal(frameId, 'saved-frame');
    const active = command !== 'exit';
    historical.situationActive.value = active;
    return { state: { step: 1, ball_holder: 0, situation: { active, token: 'token' }, replay_session_id: 'new-session' },
      history_reset: false, returned_to_recording: command === 'exit' };
  },
});
await historical.handleSituation('begin');
await historical.handleSituation('apply');
historical.moveHistory.value = ['branch moves'];
await historical.handleSituation('begin');
await historical.handleSituation('cancel');
await historical.handleSituation('exit');
assert.equal(historical.situationError.value, '');
assert.equal(historical.isManualStepping.value, true);
assert.equal(historical.currentStepIndex.value, 1, 'Re-editing must preserve the original replay cursor');
assert.equal(historical.replayStates.value.length, 3, 'Exit preserves the recorded future');
assert.equal(historical.moveHistory.value[0], 'original moves');
console.log('Live transport preserves recorded outcomes and advances only at the live edge');
