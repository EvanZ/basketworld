import { nonShotOutcomeBannerPayload, reboundOutcomeBannerPayload } from '../utils/outcomeBanners.js';

// The thresholds are the same beats at which sampleTransition reaches the
// rim/block, attaches a rebound, or transfers possession on a steal.
export function viewportOutcomeBanner(plan, progress) {
  if (!plan) return null;
  const t = Math.max(0, Math.min(1, Number(progress) || 0));
  const results = plan.state?.last_action_results;
  const rebound = reboundOutcomeBannerPayload(results);
  if (plan.shot) {
    if (rebound && plan.rebound?.winner != null && t >= .76) return rebound;
    if (t < .52) return null;
    const shot = plan.shot;
    if (shot.blocked) return { kind: 'blocked', text: 'Blocked', playerId: shot.blocker };
    const shotLabel = { dunk: 'Dunk', layup: 'Layup' }[shot.kind]
      ?? ((shot.is_three ?? shot.isThree) ? '3PT' : '2PT');
    return {
      kind: shot.success ? 'made' : 'missed',
      text: `${shot.success ? 'Made' : 'Missed'} ${shotLabel}`,
      playerId: shot.shooter,
    };
  }
  const nonShot = nonShotOutcomeBannerPayload(results);
  if (plan.pass?.stolen && nonShot?.kind === 'steal') return t >= .7 ? nonShot : null;
  if (rebound && plan.rebound?.winner != null) return t >= .6 ? rebound : null;
  const check = (results?.checks || []).find(event => event?.completed && !event?.violation);
  if (check) return t >= (plan.checkStart ? .7 : .85)
    ? { kind: 'check', text: 'Ball checked', playerId: check.pickup_player ?? null } : null;
  if (results?.clearance?.achieved) return t >= .85 ? { kind: 'clearance', text: 'Ball cleared' } : null;
  return null;
}
