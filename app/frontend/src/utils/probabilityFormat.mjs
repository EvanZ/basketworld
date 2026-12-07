// Keep policy percentages compact without rounding a positive value to zero.
export function formatPolicyPercent(value) {
  if (value == null || value === '' || !Number.isFinite(Number(value))) return '—';
  const percent = Number(value) * 100;
  if (percent === 0 || percent >= 0.1) return `${percent.toFixed(1)}%`;
  if (percent >= 0.001) return `${Number(percent.toPrecision(2))}%`;
  return `${percent.toExponential(1)}%`;
}
