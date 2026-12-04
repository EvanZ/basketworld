import * as THREE from 'three';

export function createBasketNet(hoop) {
  const points = [];
  // Crossed cords form diamonds, with every top knot fixed to the rim.
  for (let cord = 0; cord < 12; cord++) for (const direction of [-1, 1]) {
    for (let row = 0; row < 8; row++) for (const end of [row, row + 1]) {
      const depth = end / 8, angle = cord * Math.PI / 6 + direction * depth * Math.PI / 3;
      const radius = .27 - .12 * depth;
      points.push(radius * Math.cos(angle), -.42 * depth, radius * Math.sin(angle));
    }
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(points, 3).setUsage(THREE.DynamicDrawUsage));
  const mesh = new THREE.LineSegments(geometry, new THREE.LineBasicMaterial({ color: '#ede9d6', transparent: true, opacity: .85 }));
  mesh.position.set(hoop[0], 2.65, hoop[2]);
  // Deformation is small; avoid recomputing bounds for every animation frame.
  mesh.frustumCulled = false;
  return { mesh, rest: new Float32Array(points) };
}

export function updateBasketNet(net, shot, progress) {
  const positions = net.mesh.geometry.attributes.position, rest = net.rest;
  const made = shot?.success && !shot.blocked;
  const missed = shot && !shot.success && !shot.blocked;
  const impactTime = Math.max(0, Math.min(1, (progress - .52) / .28));
  const shake = missed ? Math.sin(impactTime * Math.PI * 8) * (1 - impactTime) ** 2 : 0;
  for (let i = 0; i < positions.count; i++) {
    const x = rest[i * 3], y = rest[i * 3 + 1], z = rest[i * 3 + 2];
    const depth = -y / .42;
    // The ball reaches the rim at .52. Carry the tug down through the net,
    // then let it recoil and settle before the transition finishes.
    const elapsed = progress - .52 - depth * .035;
    const t = Math.max(0, Math.min(1, elapsed / .34));
    const wave = made && elapsed > 0 ? Math.sin(t * Math.PI * 4) * (1 - t) ** 2 : 0;
    const pull = made && elapsed > 0 ? Math.sin(t * Math.PI) * (1 - t) ** 2 : 0;
    const radius = 1 + depth * wave * .32;
    positions.setXYZ(i, x * radius + depth * (wave * .025 + shake * .045),
      y - depth * (pull * .24 + wave * .055), z * radius + depth * shake * .02);
  }
  positions.needsUpdate = true;
  // Move the top knots with the rim; only the free cords sway relative to it.
  net.mesh.rotation.z = shake * .045;
  net.mesh.position.y = 2.65 + shake * .012;
  return shake;
}
