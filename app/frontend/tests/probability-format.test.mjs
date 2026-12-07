import assert from 'node:assert/strict';
import { formatPolicyPercent } from '../src/utils/probabilityFormat.mjs';

assert.equal(formatPolicyPercent(.123), '12.3%');
assert.equal(formatPolicyPercent(.0003), '0.03%');
assert.equal(formatPolicyPercent(.0000012), '1.2e-4%');
assert.equal(formatPolicyPercent(0), '0.0%');
assert.equal(formatPolicyPercent(null), '—');
for (const p of [Number.MIN_VALUE, 1e-30, .000009999, .00001, .0009999, .001]) {
  assert.ok(parseFloat(formatPolicyPercent(p)) > 0, `${p} must not display as zero`);
}
console.log('Policy percentage precision checks passed');
