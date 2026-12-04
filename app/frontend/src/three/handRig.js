import * as THREE from 'three';

// Local +Y runs from wrist to fingertips, +Z points out of the palm.
// The same low-poly primitives are instanced across every player.
export function createHand(mesh, parent, material, length, side) {
  const hand = new THREE.Group(); parent.add(hand);
  const thumbSide = side === 0 ? 1 : -1;
  mesh('body:handPalm', material, hand, [0, -.2 * length, 0], [.235 * length, .28 * length, .095 * length]);
  const digit = (x, y, total, width) => {
    const base = new THREE.Group(); base.position.set(x, y, 0); hand.add(base);
    const tip = new THREE.Group(); tip.position.y = total * .55; base.add(tip);
    mesh('body:handJoint', material, base, [0, 0, 0], [width * .5, width * .5, width * .5]);
    mesh('body:handJoint', material, tip, [0, 0, 0], [width * .48, width * .48, width * .48]);
    mesh('body:handDigit', material, base, [0, total * .275, 0], [width, total * .55, width]);
    mesh('body:handDigit', material, tip, [0, total * .225, 0], [width * .9, total * .45, width * .9]);
    return { base, tip };
  };
  const fingers = [.42, .46, .42, .34].map((size, i) => digit(
    thumbSide * (.17 - i * .115) * length, .035 * length,
    size * length, (i === 3 ? .073 : .085) * length));
  const thumb = digit(thumbSide * .18 * length, -.28 * length, .43 * length, .11 * length);
  hand.userData.rig = { fingers, thumb, thumbSide };
  poseHand(hand);
  return hand;
}

export function poseHand(hand, style = 'relaxed', openness = 0) {
  const { fingers, thumb, thumbSide } = hand.userData.rig;
  const open = style === 'open' ? 1 : THREE.MathUtils.clamp(openness, 0, 1);
  const grip = style === 'grip';
  fingers.forEach(({ base, tip }, i) => {
    base.rotation.set(grip ? .6 : THREE.MathUtils.lerp(.32, .07, open), 0,
      -thumbSide * (1.5 - i) * (grip ? .025 : THREE.MathUtils.lerp(.045, .14, open)));
    tip.rotation.x = grip ? .72 : THREE.MathUtils.lerp(.58, .1, open);
  });
  thumb.base.rotation.set(grip ? .65 : .22, 0, -thumbSide * (grip ? .65 : .95));
  thumb.tip.rotation.x = grip ? .7 : THREE.MathUtils.lerp(.35, .1, open);
  hand.userData.style = grip ? 'grip' : open > .5 ? 'open' : 'relaxed';
}

export function orientHand(hand, direction, palmDirection) {
  // Keep the palm facing the ball or court instead of letting a shortest-arc
  // wrist rotation flip its facing when an arm points downward.
  const normal = palmDirection.clone().addScaledVector(direction, -palmDirection.dot(direction));
  if (normal.lengthSq() < 1e-6) {
    normal.set(0, 0, 1).addScaledVector(direction, -direction.z);
    if (normal.lengthSq() < 1e-6) normal.set(1, 0, 0).addScaledVector(direction, -direction.x);
  }
  normal.normalize();
  const across = new THREE.Vector3().crossVectors(direction, normal).normalize();
  hand.quaternion.setFromRotationMatrix(new THREE.Matrix4().makeBasis(across, direction, normal));
}
