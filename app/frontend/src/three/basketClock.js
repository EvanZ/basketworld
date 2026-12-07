import { clockPresentation } from '../utils/gameClockPresentation.js';

export function backboardShotEstimate(state) {
  const holder = state?.ball_holder;
  if (holder == null || !state?.positions?.[holder]) return null;
  const value = state?.ep_by_player?.[holder];
  return value != null && value !== '' && Number.isFinite(Number(value)) && Number(value) >= 0 ? Number(value) : null;
}

export function paintBackboardEstimate(canvas, estimate) {
  const ctx = canvas.getContext('2d');
  ctx.fillStyle = '#091522'; ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.strokeStyle = '#7fa5ba'; ctx.lineWidth = 4; ctx.strokeRect(2, 2, canvas.width - 4, canvas.height - 4);
  ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
  ctx.fillStyle = '#b6d8e9'; ctx.font = 'bold 42px sans-serif'; ctx.fillText('EST. PPS', 165, 66);
  ctx.fillStyle = '#ffffff'; ctx.font = 'bold 110px sans-serif';
  ctx.fillText(estimate == null ? '—' : estimate.toFixed(2), 520, 69, 400);
}

export function basketClockValues(state) {
  const clock = clockPresentation(state);
  const setup = state?.game_phase === 'check_setup';
  const check = state?.game_phase === 'awaiting_check';
  const value = setup ? state?.check_setup_steps_remaining : check ? state?.check_steps_remaining : state?.shot_clock;
  const shot = Number(value);
  return { game: clock.gameClockMode ? clock.gameClock : '--:--',
    shot: value == null || !Number.isFinite(shot) ? '--' : String(Math.max(0, Math.floor(shot))),
    shotLabel: setup ? 'SETUP' : check ? 'CHECK' : 'SHOT',
    period: clock.gameClockMode ? clock.periodLabel : 'GAME', running: clock.clockRunning };
}

const segments = ['abcdef', 'bc', 'abdeg', 'abcdg', 'bcfg', 'acdfg', 'acdefg', 'abc', 'abcdefg', 'abcdfg'];
// Draw LED segments directly so first render and video exports never wait for a font.
export function digits(ctx, text, center, y, height, color, maxWidth) {
  const widths = [...text].map(char => char === ':' ? .25 : .62);
  const natural = widths.reduce((sum, width) => sum + width, 0) * height;
  const scale = Math.min(1, maxWidth / natural), h = height * scale;
  let x = center - natural * scale / 2;
  ctx.fillStyle = color; ctx.shadowColor = color; ctx.shadowBlur = 7;
  for (let i = 0; i < text.length; i++) {
    const char = text[i], w = .5 * h, thickness = .075 * h;
    if (char === ':') {
      for (const dy of [.32,.68]) ctx.fillRect(x + .07*h,y+dy*h,thickness,thickness);
    } else {
      const active = char === '-' ? 'g' : segments[Number(char)] || '';
      const bars = {
        a:[thickness,0,w-2*thickness,thickness], d:[thickness,h-thickness,w-2*thickness,thickness],
        g:[thickness,(h-thickness)/2,w-2*thickness,thickness],
        f:[0,thickness,thickness,h/2-1.5*thickness], b:[w-thickness,thickness,thickness,h/2-1.5*thickness],
        e:[0,(h+thickness)/2,thickness,h/2-1.5*thickness], c:[w-thickness,(h+thickness)/2,thickness,h/2-1.5*thickness],
      };
      for (const key of active) { const rect=bars[key];ctx.fillRect(x+rect[0],y+rect[1],rect[2],rect[3]); }
    }
    x += widths[i] * h;
  }
  ctx.shadowBlur = 0;
}

export function paintBasketClock(canvas, values) {
  const ctx=canvas.getContext('2d');
  ctx.fillStyle='#06090b';ctx.fillRect(0,0,512,512);
  ctx.strokeStyle='#303b41';ctx.lineWidth=8;ctx.strokeRect(4,4,504,504);
  ctx.textAlign='center';ctx.textBaseline='middle';ctx.fillStyle='#aab7bf';ctx.font='bold 24px sans-serif';
  ctx.fillText(values.period,256,34);
  digits(ctx,values.game,256,65,125,'#ffd36b',448);
  ctx.fillStyle='#303b41';ctx.fillRect(30,214,452,3);
  ctx.fillStyle='#aab7bf';ctx.font='bold 24px sans-serif';ctx.fillText(values.shotLabel || 'SHOT',256,248);
  digits(ctx,values.shot,256,285,195,'#ff493b',400);
}
