import * as THREE from 'three';

export const BODY_GEOMETRY_VERSION = 11;
export const WAIST_PROFILE = { width: .8, depth: .82 };

// Cross-sections along the existing bones. Limb profiles run from the
// proximal joint (-Y) to the distal joint (+Y); no bone lengths are changed.
const profiles = {
  upperArm: [[0,.83],[.15,1.08],[.42,1],[.72,.83],[1,.68]],
  forearm: [[0,.84],[.22,1],[.48,.9],[.8,.65],[1,.54]],
  thigh: [[0,1.1],[.25,1.16],[.55,1],[.82,.8],[1,.67]],
  calf: [[0,.99],[.22,1.05],[.43,.94],[.72,.64],[1,.5]],
  shorts: [[0,1],[1,1]],
  waistband: [[0,1],[1,1]],
  pelvis: [[0,1],[1,1]],
};
function interpolate(profile, t) {
  const index = Math.max(1, profile.findIndex(point => point[0] >= t));
  const a = profile[index - 1], b = profile[index];
  const u = THREE.MathUtils.smoothstep(t, a[0], b[0]);
  return THREE.MathUtils.lerp(a[1], b[1], u);
}

export function bodyGeometry(kind) {
  if (kind === 'jerseyShoulders') {
    // A continuous fabric shoulder panel: outer edge meets the torso's top
    // ellipse, inner edge leaves an open collar around the neck.
    const geometry = new THREE.CylinderGeometry(1, 1, 1, 24, 6, true);
    const positions = geometry.attributes.position;
    for (let i = 0; i < positions.count; i++) {
      const t = positions.getY(i) + .5;
      positions.setX(i, positions.getX(i) * THREE.MathUtils.lerp(.84, .3, t));
      positions.setZ(i, positions.getZ(i) * THREE.MathUtils.lerp(.65, .55, t));
      positions.setY(i, Math.sin(t * Math.PI / 2) - .5);
    }
    geometry.computeVertexNormals(); return geometry;
  }
  if (kind === 'shoe') {
    const geometry = new THREE.SphereGeometry(.5, 16, 10);
    const positions = geometry.attributes.position;
    for (let i = 0; i < positions.count; i++) {
      // A flatter sole and a low rounded toe, not a spherical foot.
      const z = positions.getZ(i), y = positions.getY(i);
      positions.setY(i, Math.max(-.32, y * (z > 0 ? .65 : 1)));
    }
    geometry.computeVertexNormals(); return geometry;
  }
  const jointedLimb = ['upperArm', 'forearm', 'thigh', 'calf'].includes(kind);
  const geometry = new THREE.CylinderGeometry(1, 1, 1, ['torso', 'pelvis', 'waistband'].includes(kind) ? 24 : 16, kind === 'torso' ? 16 : 10, jointedLimb);
  const positions = geometry.attributes.position;
  for (let i = 0; i < positions.count; i++) {
    const t = positions.getY(i) + .5;
    if (kind === 'torso') {
      const width = interpolate([[0,WAIST_PROFILE.width],[.2,.76],[.55,.94],[.8,1],[1,.84]], t);
      const depth = interpolate([[0,WAIST_PROFILE.depth],[.2,.78],[.6,1.05],[.82,.96],[1,.65]], t);
      // The jersey UV seam is rotated to the side when the torso is created.
      positions.setX(i, positions.getX(i) * depth);
      positions.setZ(i, positions.getZ(i) * width);
    } else {
      const radius = interpolate(profiles[kind], t);
      positions.setX(i, positions.getX(i) * radius);
      positions.setZ(i, positions.getZ(i) * radius);
    }
  }
  geometry.computeVertexNormals(); return geometry;
}
