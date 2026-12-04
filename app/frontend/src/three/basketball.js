import * as THREE from 'three';

export const BASKETBALL_APPEARANCE_VERSION = 1;

// Generate once per scene. Sampling on the sphere keeps the leather grain
// continuous across the texture wrap and avoids stretching it near the poles.
function leatherMaps() {
  const width = 1024, height = 512;
  const color = document.createElement('canvas'), relief = document.createElement('canvas');
  color.width = relief.width = width; color.height = relief.height = height;
  const colorContext = color.getContext('2d'), reliefContext = relief.getContext('2d');
  const pixels = colorContext.createImageData(width, height), bumps = reliefContext.createImageData(width, height);
  const hash = (x, y, z) => {
    let h = Math.imul(x, 374761393) ^ Math.imul(y, 668265263) ^ Math.imul(z, 2147483647);
    h = Math.imul(h ^ (h >>> 13), 1274126177);
    return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
  };
  for (let row = 0; row < height; row++) {
    const theta = (row + .5) / height * Math.PI;
    for (let col = 0; col < width; col++) {
      const phi = (col + .5) / width * Math.PI * 2;
      const x = -Math.cos(phi) * Math.sin(theta), y = Math.cos(theta), z = Math.sin(phi) * Math.sin(theta);
      const gx = x * 82, gy = y * 82, gz = z * 82;
      const ix = Math.floor(gx), iy = Math.floor(gy), iz = Math.floor(gz);
      let nearest = 4;
      for (let dx = -1; dx <= 1; dx++) for (let dy = -1; dy <= 1; dy++) for (let dz = -1; dz <= 1; dz++) {
        const a = ix + dx, b = iy + dy, c = iz + dz;
        const seed = hash(a, b, c);
        const px = a + .2 + seed * .6 - gx;
        const py = b + .2 + hash(b, c, a) * .6 - gy;
        const pz = c + .2 + hash(c, a, b) * .6 - gz;
        nearest = Math.min(nearest, px * px + py * py + pz * pz);
      }
      const pebble = Math.max(0, 1 - nearest / .55);
      // Two main channels and a bowed channel divide the leather panels.
      // All lines are part of the surface, rather than floating rubber rings.
      const curved = Math.abs(z - .62 * (x * x - y * y)) / 1.4;
      const distance = Math.min(Math.abs(x), Math.abs(y), curved);
      const seam = Math.max(0, Math.min(1, (distance - .012) / .006));
      const edge = Math.max(0, 1 - Math.abs(distance - .022) / .007) * 9;
      const grain = hash(ix, iy, iz) * 4;
      const leather = [176 + pebble * 37 + edge + grain, 57 + pebble * 23 + edge * .4, 7 + pebble * 9];
      const index = (row * width + col) * 4;
      for (let k = 0; k < 3; k++) {
        pixels.data[index + k] = [24, 16, 11][k] * (1 - seam) + leather[k] * seam;
        bumps.data[index + k] = (85 + pebble * 100) * seam + 20 * (1 - seam);
      }
      pixels.data[index + 3] = bumps.data[index + 3] = 255;
    }
  }
  colorContext.putImageData(pixels, 0, 0); reliefContext.putImageData(bumps, 0, 0);
  const map = new THREE.CanvasTexture(color), bumpMap = new THREE.CanvasTexture(relief);
  map.colorSpace = THREE.SRGBColorSpace;
  for (const texture of [map, bumpMap]) texture.wrapS = THREE.RepeatWrapping;
  return { map, bumpMap };
}

export function createBasketball() {
  const material = new THREE.MeshStandardMaterial({ ...leatherMaps(), roughness: .9, metalness: 0, bumpScale: .008 });
  const ball = new THREE.Mesh(new THREE.SphereGeometry(1, 48, 32), material);
  ball.scale.setScalar(.14); ball.position.y = 1;
  ball.castShadow = ball.receiveShadow = true;
  ball.userData.appearanceVersion = BASKETBALL_APPEARANCE_VERSION;
  return ball;
}
