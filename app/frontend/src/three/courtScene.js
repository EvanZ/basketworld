import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { axial, courtCells, HEX_RADIUS, sampleTransition, blendInterruptedFrame, applyDribble, applyGuarding } from './presentation.js';
import { bodyMeasurements, BODY_UNIT } from './physique.js';
import { paintPolicyOverlay } from './policyOverlay.js';
import { basketClockValues, paintBasketClock, backboardShotEstimate, paintBackboardEstimate } from './basketClock.js';
import { createJumbotron, updateJumbotron } from './jumbotron.js';
import { createCourtScoreboard, updateCourtScoreboard } from './courtScoreboard.js';
import { createBasketNet, updateBasketNet } from './basketNet.js';
import { bodyGeometry, BODY_GEOMETRY_VERSION, WAIST_PROFILE } from './bodyGeometry.js';
import { createHand, poseHand, orientHand } from './handRig.js';
import { createBasketball, BASKETBALL_APPEARANCE_VERSION } from './basketball.js';
import logoUrl from '../assets/basketworld-logo.jpg';
import { createSkillBoard, updateSkillBoard } from './skillBoard.js';

const v3 = (p) => new THREE.Vector3(...p);
const FLOOR_FG_STYLE = { fill: '#ffffff', stroke: '#000000', lineWidth: 5, font: 'bold 144px sans-serif' };
const skins = ['#b77a52', '#704830', '#d8a079', '#986141', '#e6bb98'];
const hairColors = ['#27211d', '#27211d', '#d9b45c', '#27211d', '#805c36'];
// Match the scoreboard's player-blue and opponent-red team colors.
const colors = ['#007bff', '#dc3545'];

// All geometry, materials and textures belong to this scene and are released on
// unmount. Shared primitive geometries keep both allocation and draw cost small.
export class CourtScene {
  constructor(canvas, { onSelect, onPlace, onChange, onError, policyCanvas } = {}) {
    this.canvas = canvas;
    this.policyCanvas = policyCanvas; this.policyLabels = [];
    this.onChange = onChange;
    this.onError = onError;
    this.geometry = new Map(); this.materials = new Map();
    this.scene = new THREE.Scene(); this.scene.background = new THREE.Color('#1b2e39');
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: false, alpha: false, preserveDrawingBuffer: true });
    const gl = this.renderer.getContext();
    const info = gl.getExtension('WEBGL_debug_renderer_info');
    const device = info ? gl.getParameter(info.UNMASKED_RENDERER_WEBGL) : '';
    this.softwareGraphics = /swiftshader|llvmpipe|software|lavapipe/i.test(device);
    this.renderer.setPixelRatio(this.softwareGraphics ? .85 : Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.2;
    this.renderer.shadowMap.enabled = !this.softwareGraphics;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    this.camera = new THREE.OrthographicCamera(-12, 12, 10, -10, .1, 180);
    this.controls = new OrbitControls(this.camera, canvas);
    this.setCameraTool('orbit'); this.controls.enableDamping = false;
    this.controls.minPolarAngle = 0.02; this.controls.maxPolarAngle = Math.PI * 0.47;
    this.controls.addEventListener('change', this.changed = () => { this.render(); this.onChange?.(); });
    this.scene.add(new THREE.HemisphereLight('#e2f2ff', '#635241', 2.5));
    this.sun = new THREE.DirectionalLight('#ffeed6', 4);
    this.sun.castShadow = true; this.sun.shadow.mapSize.set(1024, 1024);
    this.sun.shadow.bias = -.0004; this.sun.shadow.normalBias = .025;
    this.scene.add(this.sun, this.sun.target);
    const fill = new THREE.DirectionalLight('#9edbea', 1.5); fill.position.set(-5, 8, 8); this.scene.add(fill);
    this.court = new THREE.Group(); this.scene.add(this.court);
    this.avatars = new THREE.Group(); this.scene.add(this.avatars); this.players = [];
    this.instances = new THREE.Group(); this.scene.add(this.instances); this.batches = [];
    const fgCanvas = document.createElement('canvas'); fgCanvas.width = 512; fgCanvas.height = 192;
    const fgTexture = new THREE.CanvasTexture(fgCanvas); fgTexture.colorSpace = THREE.SRGBColorSpace;
    fgTexture.anisotropy = this.renderer.capabilities.getMaxAnisotropy();
    this.floorFg = new THREE.Mesh(new THREE.PlaneGeometry(.9, .45), new THREE.MeshBasicMaterial({
      map: fgTexture, transparent: true, depthWrite: false, toneMapped: false,
    }));
    // A real horizontal surface: its perspective comes from the court camera,
    // not a screen-facing sprite. Keep lettering aligned with court markings.
    this.floorFg.rotation.set(-Math.PI / 2, Math.PI / 2, 0, 'YXZ');
    this.floorFg.visible = false; this.scene.add(this.floorFg);
    this.ball = createBasketball(); this.scene.add(this.ball);
    this.raycaster = new THREE.Raycaster(); this.pointer = new THREE.Vector2();
    this.bindPointerHandlers({ onSelect, onPlace });
    canvas.addEventListener('webglcontextlost', this.contextLost = (event) => { event.preventDefault(); onError?.(new Error('3D graphics context was lost.')); });
    this.resizeObserver = new ResizeObserver(() => this.resize()); this.resizeObserver.observe(canvas);
  }
  // Rebind on renderer hot updates as well: replacing the prototype alone
  // leaves constructor closures (and their old picking rules) on a live court.
  bindPointerHandlers({ onSelect, onPlace }) {
    const canvas = this.canvas;
    canvas.removeEventListener('pointerdown', this.down);
    canvas.removeEventListener('pointerup', this.up);
    canvas.removeEventListener('pointermove', this.situationHover);
    canvas.addEventListener('pointerdown', this.down = (event) => {
      this.downPoint = [event.clientX, event.clientY]; this.pointerDragged = false;
    });
    canvas.addEventListener('pointerup', this.up = (event) => {
      if (!this.controls.enabled || event.button !== 0 || event.ctrlKey || event.metaKey || event.shiftKey) return;
      if (!this.downPoint || this.pointerDragged || Math.hypot(event.clientX - this.downPoint[0], event.clientY - this.downPoint[1]) > 5) return;
      const rect = canvas.getBoundingClientRect();
      this.pointer.set(2 * (event.clientX - rect.left) / rect.width - 1, 1 - 2 * (event.clientY - rect.top) / rect.height);
      this.raycaster.setFromCamera(this.pointer, this.camera);
      const hit = this.raycaster.intersectObjects(this.avatars.children, true).find((item) => !item.object.isSprite);
      const boardHit = this.skillBoard?.mesh.visible
        ? this.raycaster.intersectObjects([this.skillBoard.mesh, this.skillBoard.roll], true)[0] : null;
      // The transparent board can project behind a player. Pick whichever
      // surface the pointer ray reaches first, rather than stealing the click.
      if (boardHit && (!hit || boardHit.distance < hit.distance)) {
        this.toggleSkillBoardRoll(); return;
      }
      if (hit) { let node = hit.object; while (node && node.userData.playerId === undefined) node = node.parent; if (node) onSelect?.(node.userData.playerId); }
      else if (this.situationEditing) { const placement = this.pickSituationHex(); if (placement) onPlace?.(placement); }
    });
    if (!this.situationMarker) {
      this.situationMarker = new THREE.LineLoop(new THREE.BufferGeometry().setFromPoints(
        Array.from({ length: 6 }, (_, i) => new THREE.Vector3(HEX_RADIUS * Math.cos(Math.PI / 6 + i * Math.PI / 3), .045, HEX_RADIUS * Math.sin(Math.PI / 6 + i * Math.PI / 3)))
      ), new THREE.LineBasicMaterial({ color: '#ffdd44', depthTest: false }));
      this.situationMarker.visible = false; this.situationMarker.renderOrder = 100; this.scene.add(this.situationMarker);
    }
    canvas.addEventListener('pointermove', this.situationHover = event => {
      if (event.buttons && this.downPoint && Math.hypot(event.clientX - this.downPoint[0], event.clientY - this.downPoint[1]) > 5) this.pointerDragged = true;
      if (!this.situationEditing || event.buttons) return;
      const rect = canvas.getBoundingClientRect();
      this.pointer.set(2 * (event.clientX - rect.left) / rect.width - 1, 1 - 2 * (event.clientY - rect.top) / rect.height);
      this.raycaster.setFromCamera(this.pointer, this.camera);
      const placement = this.pickSituationHex();
      this.situationMarker.visible = Boolean(placement);
      if (placement) { this.situationMarker.position.set(...axial(placement.cell)); this.situationMarker.material.color.set(placement.valid ? '#ffdd44' : '#ff3344'); }
      this.render();
    });
  }
  pickSituationHex() {
    if (!this.plan) return null;
    const point = this.raycaster.ray.intersectPlane(new THREE.Plane(new THREE.Vector3(0, 1, 0), 0), new THREE.Vector3());
    if (!point) return null;
    let closest = null, distance = Infinity;
    for (const cell of courtCells(this.plan.state)) {
      const center = cell.position, d = Math.hypot(center[0] - point.x, center[2] - point.z);
      if (d < distance) { closest = [cell.q, cell.r]; distance = d; }
    }
    if (!closest) return null;
    const occupied = this.plan.state.positions.some((p, i) => i !== this.situationSelected && p[0] === closest[0] && p[1] === closest[1]);
    return { cell: closest, valid: distance <= HEX_RADIUS && !occupied };
  }
  updateSituationSelection(playerId) {
    const player = this.situationEditing && this.players[playerId];
    if (!player) { if (this.situationArrow) this.situationArrow.visible = false; return; }
    if (!this.situationArrow) {
      const canvas = document.createElement('canvas'); canvas.width = 96; canvas.height = 128;
      const ctx = canvas.getContext('2d');
      ctx.beginPath(); ctx.moveTo(31, 8); ctx.lineTo(65, 8); ctx.lineTo(65, 67);
      ctx.lineTo(88, 67); ctx.lineTo(48, 120); ctx.lineTo(8, 67); ctx.lineTo(31, 67); ctx.closePath();
      ctx.fillStyle = '#ffdd44'; ctx.strokeStyle = '#13202c'; ctx.lineWidth = 7; ctx.lineJoin = 'round'; ctx.fill(); ctx.stroke();
      const texture = new THREE.CanvasTexture(canvas); texture.colorSpace = THREE.SRGBColorSpace;
      this.situationArrow = new THREE.Sprite(new THREE.SpriteMaterial({ map: texture, depthTest: false, depthWrite: false, toneMapped: false }));
      // Anchor the tip at the head. A screen-facing arrow stays legible from
      // the overhead view too, where a vertical 3D cone would be foreshortened.
      this.situationArrow.center.set(.5, 0); this.situationArrow.scale.set(.45, .6, 1);
      this.situationArrow.renderOrder = 101; this.scene.add(this.situationArrow);
    }
    this.situationArrow.visible = true; this.situationArrow.userData.playerId = playerId;
    player.head.getWorldPosition(this.situationArrow.position);
    this.situationArrow.position.y += player.dimensions.headHeight / 2 + .07;
  }
  setCameraTool(tool = 'orbit') {
    this.cameraTool = tool === 'pan' ? 'pan' : 'orbit';
    this.controls.enablePan = true;
    // Translate in the viewport plane so dragging vertically moves the whole
    // court vertically, including from the overhead view.
    this.controls.screenSpacePanning = true;
    this.controls.mouseButtons.LEFT = this.cameraTool === 'pan' ? THREE.MOUSE.PAN : THREE.MOUSE.ROTATE;
    this.controls.mouseButtons.RIGHT = THREE.MOUSE.PAN;
    this.controls.touches.ONE = this.cameraTool === 'pan' ? THREE.TOUCH.PAN : THREE.TOUCH.ROTATE;
  }
  mat(color) {
    if (!this.materials.has(color)) this.materials.set(color, this.litMaterial({ color, roughness: .75 }));
    return this.materials.get(color);
  }
  litMaterial({ roughness, ...options }) {
    // Vertex lighting preserves the palette and light direction on CPU-only
    // renderers without paying for physically based shading at every pixel.
    return this.softwareGraphics ? new THREE.MeshLambertMaterial(options) : new THREE.MeshStandardMaterial({ ...options, roughness });
  }
  mesh(kind, material, parent, position = [0, 0, 0], scale = [1, 1, 1]) {
    const key = kind.startsWith('body:') ? `${kind}:${BODY_GEOMETRY_VERSION}` : kind;
    if (!this.geometry.has(key)) this.geometry.set(key, kind.startsWith('body:') ? bodyGeometry(kind.slice(5)) : kind === 'ball' ? new THREE.SphereGeometry(1, 20, 12)
      : kind === 'torso' ? new THREE.CylinderGeometry(1, .82, 1, 12)
      : kind === 'rod' ? new THREE.CylinderGeometry(1, 1, 1, 12) : new THREE.BoxGeometry(1, 1, 1));
    const m = new THREE.Mesh(this.geometry.get(key), material); m.position.set(...position); m.scale.set(...scale);
    m.castShadow = true; m.receiveShadow = true; parent.add(m); return m;
  }
  rod(parent, a, b, radius, material) {
    const m = this.mesh('rod', material, parent); this.segment(m, v3(a), v3(b), radius); return m;
  }
  segment(mesh, a, b, radius = 0.065) {
    const delta = b.clone().sub(a); mesh.position.copy(a).add(b).multiplyScalar(0.5);
    mesh.scale.set(radius, Math.max(0.001, delta.length()), radius);
    mesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), delta.normalize());
  }
  label(text, parent, position, size, background = null) {
    const canvas = document.createElement('canvas'); canvas.width = 512; canvas.height = 128;
    const ctx = canvas.getContext('2d');
    if (background) { ctx.fillStyle = background; ctx.beginPath(); ctx.roundRect(0, 0, 512, 128, 24); ctx.fill(); }
    ctx.fillStyle = '#fff9e8'; ctx.font = 'bold 54px sans-serif'; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
    ctx.strokeStyle = '#000'; ctx.lineWidth = 4; ctx.lineJoin = 'round';
    ctx.strokeText(String(text), 256, 68, 490);
    ctx.fillText(String(text), 256, 68, 490);
    const texture = new THREE.CanvasTexture(canvas); texture.colorSpace = THREE.SRGBColorSpace;
    texture.anisotropy = this.renderer.capabilities.getMaxAnisotropy();
    const label = new THREE.Mesh(new THREE.PlaneGeometry(size[0], size[1]),
      new THREE.MeshBasicMaterial({ map: texture, transparent: true, opacity: .7, depthWrite: false, toneMapped: false }));
    label.position.set(...position); label.rotation.set(-Math.PI / 2, Math.PI, 0, 'YXZ');
    label.renderOrder = 5; label.raycast = () => {};
    parent.add(label); return label;
  }
  line(points, parent, color = '#fff1cd', opacity = 1) {
    const geometry = new THREE.BufferGeometry().setFromPoints(points.map(v3));
    const line = new THREE.Line(geometry, new THREE.LineBasicMaterial({ color, transparent: opacity < 1, opacity })); parent.add(line); return line;
  }
  courtStripe(points, width, color) {
    // A flat ribbon has reliable thickness in WebGL, unlike native line widths.
    const vertices = [], indices = [];
    points.forEach((p, i) => {
      const a = points[Math.max(0, i - 1)], b = points[Math.min(points.length - 1, i + 1)];
      const dx = b[0] - a[0], dz = b[2] - a[2], scale = width / (2 * Math.hypot(dx, dz));
      for (const side of [-1, 1]) vertices.push(p[0] - side * dz * scale, .05, p[2] + side * dx * scale);
      if (i) { const j = i * 2; indices.push(j - 2, j - 1, j, j - 1, j + 1, j); }
    });
    const geometry = new THREE.BufferGeometry(); geometry.setAttribute('position', new THREE.Float32BufferAttribute(vertices, 3)); geometry.setIndex(indices);
    this.court.add(new THREE.Mesh(geometry, new THREE.MeshBasicMaterial({ color, side: THREE.DoubleSide, toneMapped: false })));
  }
  setState(plan, names = {}, numbers = {}, physiques = []) {
    this.plan = plan;
    this.playerNames = names;
    this.physiques = physiques;
    const state = plan.state;
    const layoutKey = JSON.stringify(['court-skill-board-v15', state.court_width, state.court_height, state.basket_position, state.three_point_distance, state.three_point_short_distance]);
    this.playerNumbers = numbers;
    if (layoutKey !== this.layoutKey) { this.layoutKey = layoutKey; this.createCourt(state); }
    const teamA = new Set(state.playable_user_ids || state.user_player_ids || state.team_a_ids || state.offense_ids || []);
    const locations = plan.end.map((_, id) => {
      const key = ['team_a', 'team_b'].find(key => state[`${key}_ids`]?.includes(id));
      const team = state.league_rosters?.teams?.[key];
      // League names end with a single-word nickname; keep the full place name.
      return team?.location || String(team?.name || '').trim().split(/\s+/).slice(0, -1).join(' ');
    });
    const rosterKey = JSON.stringify(['anatomy', BODY_GEOMETRY_VERSION, plan.end.length, [...teamA], names, numbers, locations, physiques]);
    if (rosterKey !== this.rosterKey) {
      this.rosterKey = rosterKey; this.clearGroup(this.avatars); this.clearGroup(this.instances);
      this.players = plan.end.map((_, i) => this.createPlayer(i, teamA.has(i) ? 0 : 1, String(names[i] || '').trim().split(/\s+/).at(-1) || `P${i}`, numbers[i] ?? i, locations[i], physiques[i]));
      // Keep the articulated transform hierarchy for posing and picking, but
      // draw shared body primitives in batches instead of hundreds of calls.
      const groups = new Map();
      this.avatars.traverse((node) => {
        if (!node.isMesh || ![...this.geometry.values()].includes(node.geometry)) return;
        const key = `${node.geometry.uuid}:${node.material.uuid}`;
        if (!groups.has(key)) groups.set(key, []);
        groups.get(key).push(node); node.visible = false;
      });
      this.batches = [...groups.values()].map((nodes) => {
        const mesh = new THREE.InstancedMesh(nodes[0].geometry, nodes[0].material, nodes.length);
        mesh.castShadow = true; mesh.receiveShadow = true;
        mesh.instanceMatrix.setUsage(THREE.DynamicDrawUsage); mesh.frustumCulled = false;
        this.instances.add(mesh); return { nodes, mesh };
      });
    }
  }
  createCourt(state) {
    this.clearGroup(this.court);
    this.lastSkillBoardPlayer = null;
    this.hoopClock = null;
    const cells = courtCells(state);
    const minX = Math.min(...cells.map((h) => h.position[0])) - HEX_RADIUS * 0.9;
    const maxX = Math.max(...cells.map((h) => h.position[0])) + HEX_RADIUS * 0.9;
    const minZ = Math.min(...cells.map((h) => h.position[2])) - HEX_RADIUS;
    const maxZ = Math.max(...cells.map((h) => h.position[2])) + HEX_RADIUS;
    const width = maxX - minX, depth = maxZ - minZ;
    this.center = [(minX + maxX) / 2, 0, (minZ + maxZ) / 2]; this.span = Math.max(width, depth);
    this.bounds = { minX, maxX, minZ, maxZ };
    this.courtScoreboard = createCourtScoreboard(maxX - .65, this.center[2]);
    this.court.add(this.courtScoreboard.mesh);
    this.skillBoard = createSkillBoard(minX - .25, axial(state.basket_position || [0, 0])[2] + 2.3);
    this.skillBoard.mesh.rotation.y = Math.PI / 2;
    this.skillBoard.roll.rotation.y = Math.PI / 2;
    this.court.add(this.skillBoard.mesh, this.skillBoard.roll);
    this.sun.position.set(this.center[0] + 7, 16, this.center[2] + 7);
    this.sun.target.position.set(...this.center);
    Object.assign(this.sun.shadow.camera, { left: -this.span, right: this.span, top: this.span, bottom: -this.span, far: 60 });
    this.sun.shadow.camera.updateProjectionMatrix();
    // The demo's seeded parquet texture replaces dozens of separate planks.
    const wood = document.createElement('canvas'); wood.width = wood.height = 1024;
    const ctx = wood.getContext('2d'); let seed = 72;
    const random = () => { seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0; return seed / 4294967296; };
    for (let y = 0; y < 1024; y += 32) {
      for (let x = -256; x < 1024; x += 256) {
        const xx = x + (y % 64 ? 100 : 0);
        ctx.fillStyle = `hsl(33,${42 + random() * 14}%,${53 + random() * 8}%)`; ctx.fillRect(xx, y, 255, 31);
        ctx.strokeStyle = '#694a2415';
        for (let j = 0; j < 9; j++) { ctx.beginPath(); ctx.moveTo(xx, y + j * 3.5); ctx.lineTo(xx + 256, y + j * 3.5 + random() * 2); ctx.stroke(); }
      }
    }
    const texture = new THREE.CanvasTexture(wood); texture.colorSpace = THREE.SRGBColorSpace;
    texture.anisotropy = Math.min(8, this.renderer.capabilities.getMaxAnisotropy());
    this.mesh('box', this.mat('#142b35'), this.court, [this.center[0], -.20, this.center[2]], [width + .4, .32, depth + .4]);
    const floor = new THREE.Mesh(new THREE.PlaneGeometry(width, depth), this.litMaterial({ map: texture, roughness: .56 }));
    floor.rotation.x = -Math.PI / 2; floor.position.set(...this.center); floor.receiveShadow = true; this.court.add(floor);
    // Paint the logo onto the hardwood, removing only the dark background
    // connected to the image edge so the black outlines inside it remain.
    const logoCanvas = document.createElement('canvas'); logoCanvas.width = logoCanvas.height = 512;
    const logoTexture = new THREE.CanvasTexture(logoCanvas); logoTexture.colorSpace = THREE.SRGBColorSpace;
    logoTexture.anisotropy = Math.min(8, this.renderer.capabilities.getMaxAnisotropy());
    const hoop = axial(state.basket_position || [0, 0]);
    // The ball spans approximately 67% of the source image; fit its diameter
    // to the free-throw circle while retaining the surrounding lettering.
    const logoSize = 1.7 / (860 / 1280);
    const logo = new THREE.Mesh(new THREE.PlaneGeometry(logoSize, logoSize),
      new THREE.MeshBasicMaterial({ map: logoTexture, transparent: true, opacity: .4, depthWrite: false, toneMapped: false }));
    logo.rotation.x = -Math.PI / 2;
    logo.rotateZ(Math.PI / 2);
    logo.position.set(hoop[0] + 2.7, .033, hoop[2]);
    this.court.add(logo);
    const image = new Image();
    image.onload = () => {
      if (this.disposed || !logo.parent) return;
      const c = logoCanvas.getContext('2d'); c.drawImage(image, 0, 0, 512, 512);
      const pixels = c.getImageData(0, 0, 512, 512), data = pixels.data;
      const visited = new Uint8Array(512 * 512), queue = new Int32Array(512 * 512);
      let head = 0, tail = 0;
      const enqueue = i => {
        if (visited[i]) return;
        visited[i] = 1;
        const p = i * 4;
        if (Math.max(data[p], data[p + 1], data[p + 2]) < 35) queue[tail++] = i;
      };
      for (let i = 0; i < 512; i++) { enqueue(i); enqueue(511 * 512 + i); enqueue(i * 512); enqueue(i * 512 + 511); }
      while (head < tail) {
        const i = queue[head++]; data[i * 4 + 3] = 0;
        if (i % 512) enqueue(i - 1); if (i % 512 < 511) enqueue(i + 1);
        if (i >= 512) enqueue(i - 512); if (i < 511 * 512) enqueue(i + 512);
      }
      c.putImageData(pixels, 0, 0); logoTexture.needsUpdate = true; this.render();
    };
    image.src = logoUrl;
    this.line([[minX, .03, minZ], [maxX, .03, minZ], [maxX, .03, maxZ], [minX, .03, maxZ], [minX, .03, minZ]], this.court);
    // BasketWorld's half court opens along +q/+x, just like the 2D board.
    const laneWidth = HEX_RADIUS * 4;
    this.mesh('box', this.mat('#216263'), this.court, [hoop[0] + 1.35, .022, hoop[2]], [2.7, .012, laneWidth]);
    this.line([[hoop[0], .04, hoop[2] - laneWidth / 2], [hoop[0] + 2.7, .04, hoop[2] - laneWidth / 2], [hoop[0] + 2.7, .04, hoop[2] + laneWidth / 2], [hoop[0], .04, hoop[2] + laneWidth / 2]], this.court);
    this.line(Array.from({ length: 65 }, (_, i) => { const a = i * Math.PI / 32; return [hoop[0] + 2.7 + .85 * Math.cos(a), .04, hoop[2] + .85 * Math.sin(a)]; }), this.court);
    const radius = (state.three_point_distance ?? 5) * HEX_RADIUS * Math.sqrt(3);
    const short = Math.min(radius * .999, (state.three_point_short_distance ?? state.three_point_distance ?? 5) * HEX_RADIUS * Math.sqrt(3));
    const theta = Math.asin(short / radius), arc = [];
    arc.push([hoop[0], .04, hoop[2] - short]);
    for (let i = 0; i <= 80; i++) { const a = -theta + 2 * theta * i / 80; arc.push([hoop[0] + radius * Math.cos(a), .04, hoop[2] + radius * Math.sin(a)]); }
    arc.push([hoop[0], .04, hoop[2] + short]); this.courtStripe(arc, .075, '#b34220');
    this.grid = new THREE.Group(); this.court.add(this.grid);
    const gridPoints = [], gridColors = [];
    const woodGrid = new THREE.Color('#5c6857'), paintGrid = new THREE.Color('#a6d1c5');
    for (const cell of cells) {
      for (let i = 0; i < 6; i++) {
        for (const j of [i, i + 1]) {
          const a = Math.PI / 3 * j - Math.PI / 6, x = cell.position[0] + HEX_RADIUS * Math.cos(a), z = cell.position[2] + HEX_RADIUS * Math.sin(a);
          gridPoints.push(x, .045, z);
          const color = x >= hoop[0] && x <= hoop[0] + 2.7 && Math.abs(z - hoop[2]) <= laneWidth / 2 ? paintGrid : woodGrid;
          gridColors.push(color.r, color.g, color.b);
        }
      }
    }
    const gridGeometry = new THREE.BufferGeometry(); gridGeometry.setAttribute('position', new THREE.Float32BufferAttribute(gridPoints, 3));
    gridGeometry.setAttribute('color', new THREE.Float32BufferAttribute(gridColors, 3));
    this.grid.add(new THREE.LineSegments(gridGeometry, new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, opacity: .6 })));
    this.rod(this.court, [hoop[0] - .65, 0, hoop[2]], [hoop[0] - .65, 3.2, hoop[2]], .065, this.mat('#283a43'));
    this.rod(this.court, [hoop[0] - .65, 3.2, hoop[2]], [hoop[0] - .42, 3.2, hoop[2]], .055, this.mat('#283a43'));
    this.mesh('box', this.litMaterial({ color: '#c9e0dc', transparent: true, opacity: .3, roughness: .1 }), this.court, [hoop[0] - .42, 2.95, hoop[2]], [.06, .7, 1.35]);
    const boardOutline = (y, h, halfWidth) => this.line([[hoop[0] - .38, y, hoop[2] - halfWidth], [hoop[0] - .38, y + h, hoop[2] - halfWidth], [hoop[0] - .38, y + h, hoop[2] + halfWidth], [hoop[0] - .38, y, hoop[2] + halfWidth], [hoop[0] - .38, y, hoop[2] - halfWidth]], this.court);
    boardOutline(2.6, .7, .675); boardOutline(2.7, .33, .25);
    this.createBackboardEstimate(hoop);
    this.createBasketFlash(hoop);
    this.createBasketClock(hoop);
    const rim = new THREE.Mesh(new THREE.TorusGeometry(.28, .028, 8, 32), this.mat('#e25f2b')); rim.rotation.x = Math.PI / 2; rim.position.set(hoop[0], 2.65, hoop[2]); this.court.add(rim);
    this.rim = rim;
    this.basketNet = createBasketNet(hoop); this.court.add(this.basketNet.mesh);
    // +x is the halfcourt side. Keep the entire 2.7-wide display beyond
    // the playing surface, with clearance from every on-court shot path.
    this.jumbotron = createJumbotron([maxX + 1.65, 0, this.center[2]]);
    this.court.add(this.jumbotron.group);
    this.resetCamera();
  }
  createBasketFlash(hoop) {
    this.basketFlash = new THREE.Group(); this.court.add(this.basketFlash);
    for (const side of [1, -1]) {
      const canvas = document.createElement('canvas'); canvas.width = canvas.height = 256;
      const texture = new THREE.CanvasTexture(canvas); texture.colorSpace = THREE.SRGBColorSpace;
      const panel = new THREE.Mesh(new THREE.PlaneGeometry(.48, .31), new THREE.MeshBasicMaterial({
        map: texture, transparent: true, depthWrite: false, toneMapped: false,
      }));
      panel.rotation.y = side * Math.PI / 2;
      panel.position.set(hoop[0] - .42 + side * .045, 2.865, hoop[2]);
      this.basketFlash.add(panel);
    }
    this.basketFlash.visible = false;
  }
  updateBasketFlash(flash) {
    if (!this.basketFlash) return;
    this.basketFlash.visible = Boolean(flash);
    if (!flash) return;
    for (const panel of this.basketFlash.children) {
      panel.material.opacity = flash.opacity;
      if (panel.userData.points === flash.points) continue;
      const texture = panel.material.map, ctx = texture.image.getContext('2d');
      ctx.fillStyle = '#ffdc73'; ctx.fillRect(0, 0, 256, 256);
      ctx.textAlign = 'center'; ctx.textBaseline = 'middle'; ctx.font = 'bold 230px sans-serif';
      ctx.fillStyle = '#101820';
      ctx.fillText(String(flash.points), 128, 140);
      texture.needsUpdate = true; panel.userData.points = flash.points;
    }
  }
  createBackboardEstimate(hoop) {
    const panels = [];
    for (const side of [1, -1]) {
      const canvas = document.createElement('canvas'); canvas.width = 768; canvas.height = 128;
      const texture = new THREE.CanvasTexture(canvas); texture.colorSpace = THREE.SRGBColorSpace;
      texture.anisotropy = Math.min(8, this.renderer.capabilities.getMaxAnisotropy());
      const panel = new THREE.Mesh(new THREE.PlaneGeometry(1.25, .22), new THREE.MeshBasicMaterial({ map: texture, toneMapped: false }));
      panel.rotation.y = side * Math.PI / 2;
      panel.position.set(hoop[0] - .42 + side * .041, 3.16, hoop[2]);
      this.court.add(panel); panels.push(panel);
    }
    this.backboardEstimate = { panels, key: undefined, value: null };
  }
  updateBackboardEstimate() {
    if (!this.backboardEstimate) return;
    const value = backboardShotEstimate(this.plan.state), key = value == null ? '—' : value.toFixed(2);
    this.backboardEstimate.value = value;
    if (key === this.backboardEstimate.key) return;
    for (const panel of this.backboardEstimate.panels) {
      paintBackboardEstimate(panel.material.map.image, value); panel.material.map.needsUpdate = true;
    }
    this.backboardEstimate.key = key;
  }
  createBasketClock(hoop) {
    const mountX = hoop[0] - .42, centerY = 3.97;
    this.rod(this.court, [mountX,3.3,hoop[2]], [mountX,3.54,hoop[2]], .045, this.mat('#283a43'));
    this.mesh('box',this.mat('#141b20'),this.court,[mountX,centerY,hoop[2]],[.26,1.02,1.22]);
    const panels=[];
    for (const side of [1,-1]) {
      const canvas=document.createElement('canvas');canvas.width=canvas.height=512;
      const texture=new THREE.CanvasTexture(canvas);texture.colorSpace=THREE.SRGBColorSpace;
      texture.anisotropy=Math.min(8,this.renderer.capabilities.getMaxAnisotropy());
      const panel=new THREE.Mesh(new THREE.PlaneGeometry(1.14,.94),new THREE.MeshBasicMaterial({map:texture,toneMapped:false}));
      panel.rotation.y=side*Math.PI/2;panel.position.set(mountX+side*.135,centerY,hoop[2]);
      this.court.add(panel);panels.push(panel);
    }
    this.hoopClock={panels,key:null,values:null};
  }
  updateBasketClock() {
    if (!this.hoopClock) return;
    const values=basketClockValues(this.plan.state),key=JSON.stringify(values);
    if(this.hoopClock.key===key)return;
    for(const panel of this.hoopClock.panels){
      paintBasketClock(panel.material.map.image,values);panel.material.map.needsUpdate=true;
    }
    this.hoopClock.key=key;this.hoopClock.values=values;
  }
  toggleSkillBoardRoll() {
    const board = this.skillBoard;
    if (!board) return;
    board.target = board.target === 1 ? 0 : 1;
    if (board.animating) return;
    board.animating = true;
    let previous = null;
    const animate = time => {
      if (this.disposed || !board.mesh.parent) { board.animating = false; return; }
      const delta = previous === null ? 0 : Math.min(100, time - previous) / 400;
      previous = time;
      board.openness = board.target > board.openness ? Math.min(board.target, board.openness + delta) : Math.max(board.target, board.openness - delta);
      const height = Math.max(.001, board.openness) * board.height;
      board.mesh.scale.y = height / board.height;
      board.mesh.position.y = board.baseY + height / 2;
      board.roll.position.y = board.baseY + height + .03;
      this.render();
      if (board.openness !== board.target) requestAnimationFrame(animate);
      else board.animating = false;
    };
    requestAnimationFrame(animate);
  }
  createPlayer(id, team, name, number, location = '', physique = {}, official = false) {
    const root = new THREE.Group(); root.userData.playerId = id; this.avatars.add(root);
    const body = new THREE.Group(); root.add(body);
    const dimensions = physique.body || bodyMeasurements(78, 220, 82).body;
    const d = dimensions;
    const jersey = this.mat(official ? '#e9e9e5' : colors[team]), skin = this.mat(skins[id % skins.length]), white = this.mat('#f7f0df');
    const torso = this.mesh('body:torso', jersey, body, [0, d.hipHeight + d.torsoHeight / 2, 0], [d.shoulderWidth / 2, d.torsoHeight, d.torsoDepth / 2]);
    this.mesh('body:jerseyShoulders', jersey, body, [0, d.shoulderHeight + .03, 0], [d.shoulderWidth / 2, .06, d.torsoDepth / 2]);
    // The pelvis top and jersey bottom share the same height and ellipse.
    const shortsYokeHeight = d.pelvisOffset * .65;
    this.mesh('body:pelvis', jersey, body, [0, d.hipHeight - shortsYokeHeight / 2, 0], [d.shoulderWidth / 2 * WAIST_PROFILE.width, shortsYokeHeight, d.torsoDepth / 2 * WAIST_PROFILE.depth]);
    this.mesh('body:waistband', white, body, [0, d.hipHeight - .018, 0], [d.shoulderWidth / 2 * WAIST_PROFILE.width + .004, .036, d.torsoDepth / 2 * WAIST_PROFILE.depth + .004]);
    this.rod(body, [0, d.shoulderHeight, 0], [0, d.shoulderHeight + d.neckHeight + .02, 0], .06, skin);
    const head = new THREE.Group(); head.position.set(0, d.height - d.headHeight / 2, 0); body.add(head);
    this.mesh('ball', skin, head, [0, 0, 0], [3.75 * BODY_UNIT, d.headHeight / 2, 4 * BODY_UNIT]);
    const hairColor = hairColors[id % hairColors.length], blond = hairColor === '#d9b45c';
    this.mesh('body:hair', this.mat(hairColor), head, [0, 0, 0], [3.75 * BODY_UNIT, d.headHeight / 2, 4 * BODY_UNIT]);
    for (const sign of [-1, 1]) {
      if (blond) {
        this.mesh('ball', this.mat('#3d8fe8'), head, [sign * .035, .015, .087], [.014, .014, .012]);
        this.mesh('ball', this.mat('#201b18'), head, [sign * .035, .015, .099], [.005, .006, .003]);
      } else {
        this.mesh('ball', this.mat('#f1eee5'), head, [sign * .035, .015, .087], [.016, .011, .009]);
        this.mesh('ball', this.mat('#56331d'), head, [sign * .035, .015, .0955], [.0075, .0085, .003]);
        this.mesh('ball', this.mat('#120f0d'), head, [sign * .035, .015, .0985], [.0035, .0045, .0015]);
      }
    }
    // Small facial features sit on the head surface and turn with the gaze.
    this.mesh('ball', skin, head, [0, -.009, .096], [.013, .023, .019]);
    const lipColor = new THREE.Color(skins[id % skins.length]).multiplyScalar(.42).getHex();
    this.mesh('ball', this.mat(lipColor), head, [0, -.046, .088], [.026, .0045, .008]);
    const earInner = this.mat(new THREE.Color(skins[id % skins.length]).multiplyScalar(.7).getHex());
    for (const sign of [-1, 1]) {
      this.mesh('ball', skin, head, [sign * .089, -.003, 0], [.016, .029, .015]);
      this.mesh('ball', earInner, head, [sign * .101, -.003, .004], [.005, .017, .009]);
    }
    if (id % 2 === 1) {
      const facialHair = this.mat(hairColors[id % hairColors.length]);
      this.mesh('body:beard', facialHair, head, [0, 0, 0], [3.75 * BODY_UNIT, d.headHeight / 2, 4 * BODY_UNIT]);
      this.mesh('ball', facialHair, head, [0, -.035, .091], [.025, .005, .008]);
    }
    const arms = [], legs = [];
    for (const sign of [-1, 1]) {
      this.mesh('ball', skin, body, [sign * d.shoulderWidth / 2, d.shoulderHeight - .035, 0], [.078, .065, .078]);
      arms.push({ shoulder: new THREE.Vector3(sign * d.shoulderWidth / 2, d.shoulderHeight, 0), upper: this.mesh('body:upperArm', skin, body), fore: this.mesh('body:forearm', skin, body), elbow: this.mesh('ball', skin, body, [0, 0, 0], [.052, .052, .052]), wrist: this.mesh('ball', skin, body, [0, 0, 0], [.036, .036, .036]), hand: createHand(this.mesh.bind(this), body, skin, d.handLength, arms.length) });
      legs.push({ hip: new THREE.Vector3(sign * d.shoulderWidth * .2, d.hipHeight, 0), upper: this.mesh('body:thigh', skin, body), lower: this.mesh('body:calf', skin, body), shorts: this.mesh('body:shorts', jersey, body), hem: this.mesh('rod', white, body), knee: this.mesh('ball', skin, body, [0, 0, 0], [.065, .065, .065]), sock: this.mesh('rod', white, body), shoe: this.mesh('body:shoe', white, body, [0, 0, 0], [.17, d.ankleHeight * 1.25, .31]) });
    }
    const jerseyCanvas = document.createElement('canvas'); jerseyCanvas.width = 2048; jerseyCanvas.height = 1024;
    const jerseyContext = jerseyCanvas.getContext('2d');
    jerseyContext.fillStyle = official ? '#e9e9e5' : colors[team]; jerseyContext.fillRect(0, 0, 2048, 1024);
    if (official) {
      jerseyContext.fillStyle = '#181b21';
      for (let x = 0; x < 2048; x += 256) jerseyContext.fillRect(x, 0, 128, 1024);
    }
    for (const sign of official ? [] : [-1, 1]) {
      const back = sign < 0;
      const canvas = document.createElement('canvas'); canvas.width = canvas.height = 512;
      const ctx = canvas.getContext('2d'); ctx.fillStyle = '#fff9e9'; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
      if (back) {
        ctx.font = '900 112px sans-serif'; ctx.fillText(name.toUpperCase(), 256, 99, 490);
        ctx.font = 'bold 220px sans-serif'; ctx.fillText(String(number), 256, 342, 390);
      } else {
        const lines = location.toUpperCase().split(/\s+/).filter(Boolean);
        const lineHeight = Math.min(120, 360 / Math.max(1, lines.length));
        ctx.font = `900 ${Math.min(112, lineHeight)}px sans-serif`;
        lines.forEach((line, i) => ctx.fillText(line, 256, 256 + (i - (lines.length - 1) / 2) * lineHeight, 490));
      }
      jerseyContext.drawImage(canvas, back ? 1152 : 128, 52, 768, 840);
    }
    // Print directly on the tapered torso so lettering shares its curvature,
    // lighting and silhouette. Put the texture seam along the avatar's side.
    torso.geometry = torso.geometry.clone().rotateY(-Math.PI / 2);
    const uv = torso.geometry.attributes.uv;
    for (const group of torso.geometry.groups.filter(group => group.materialIndex !== 0)) {
      for (let i = group.start; i < group.start + group.count; i++) uv.setXY(torso.geometry.index.getX(i), 0, 0);
    }
    uv.needsUpdate = true;
    const jerseyMap = new THREE.CanvasTexture(jerseyCanvas); jerseyMap.colorSpace = THREE.SRGBColorSpace;
    torso.material = this.litMaterial({ map: jerseyMap, roughness: .75 });
    const label = this.label(`${name.toUpperCase()}  ${number}`, root, [0, .06, -.53], [1.55, .40, 1]);
    const ring = new THREE.Mesh(new THREE.RingGeometry(.28, .34, 24), new THREE.MeshBasicMaterial({ color: colors[team], side: THREE.DoubleSide })); ring.rotation.x = -Math.PI / 2; ring.position.y = .055; root.add(ring);
    // A soft contact shadow also keeps figures grounded on CPU WebGL, where
    // rendering a full dynamic shadow map every frame is too expensive.
    const shadowCanvas = document.createElement('canvas'); shadowCanvas.width = shadowCanvas.height = 64;
    const shadowCtx = shadowCanvas.getContext('2d'); const gradient = shadowCtx.createRadialGradient(32, 32, 4, 32, 32, 32);
    gradient.addColorStop(0, '#10252c77'); gradient.addColorStop(1, '#10252c00'); shadowCtx.fillStyle = gradient; shadowCtx.fillRect(0, 0, 64, 64);
    const shadow = new THREE.Mesh(new THREE.PlaneGeometry(1.1, .8), new THREE.MeshBasicMaterial({ map: new THREE.CanvasTexture(shadowCanvas), transparent: true, depthWrite: false }));
    shadow.rotation.x = -Math.PI / 2; shadow.position.set(.12, .049, -.05); root.add(shadow);
    return { root, body, head, label, ring, arms, legs, shadow, dimensions };
  }
  updateReferee(frame) {
    if (!frame.referee) { if (this.referee) this.referee.root.visible = false; return; }
    if (!this.referee) {
      const p = this.createPlayer(4, 0, '', '', '', { body: bodyMeasurements(74, 185, 78).body }, true);
      this.scene.add(p.root); delete p.root.userData.playerId;
      p.label.visible = p.ring.visible = false;
      const black = this.mat('#181b21'), d = p.dimensions;
      // Reuse the avatar anatomy, with trousers and short sleeves for the official.
      for (const child of p.body.children) {
        if (child.geometry === this.geometry.get(`body:pelvis:${BODY_GEOMETRY_VERSION}`)
          || child.geometry === this.geometry.get(`body:waistband:${BODY_GEOMETRY_VERSION}`)) child.material = black;
      }
      for (const leg of p.legs) {
        const knee = new THREE.Vector3(leg.hip.x, d.ankleHeight + d.lowerLeg, .025);
        const foot = new THREE.Vector3(leg.hip.x, d.ankleHeight, 0);
        leg.upper.material = leg.lower.material = leg.knee.material = leg.shoe.material = black;
        this.segment(leg.upper, leg.hip, knee, .09); this.segment(leg.lower, knee, foot, .085);
        leg.knee.position.copy(knee); leg.knee.scale.setScalar(.08);
        leg.shorts.visible = leg.hem.visible = leg.sock.visible = false;
        leg.shoe.position.copy(foot).add(new THREE.Vector3(0, -d.ankleHeight / 2, .07));
      }
      for (const arm of p.arms) arm.upper.material = this.mat('#e9e9e5');
      this.referee = p;
    }
    const p = this.referee, pose = frame.referee;
    p.root.visible = true; p.root.position.set(...pose.position); p.body.rotation.y = pose.facing;
    p.root.updateMatrixWorld(true);
    const ball = p.body.worldToLocal(v3(pose.ball));
    for (let hand = 0; hand < 2; hand++) this.handTo(p, hand,
      ball.clone().add(new THREE.Vector3(hand ? .13 : -.13, 0, 0)),
      { style: frame.phase === 'check' && frame.progress > .2 ? 'open' : 'grip', palmTarget: ball });
  }
  solveLimb(start, target, upper, lower, bend) {
    const direction = target.clone().sub(start);
    const length = Math.min(upper + lower - .00001, Math.max(Math.abs(upper - lower) + .00001, direction.length()));
    if (direction.lengthSq() < 1e-12) direction.set(0, -1, 0); else direction.normalize();
    const end = start.clone().addScaledVector(direction, length);
    bend.addScaledVector(direction, -bend.dot(direction));
    if (bend.lengthSq() < .001) {
      bend.set(Math.abs(direction.x) < .9 ? 1 : 0, Math.abs(direction.x) < .9 ? 0 : 1, 0);
      bend.addScaledVector(direction, -bend.dot(direction));
    }
    bend.normalize();
    const along = (upper * upper - lower * lower + length * length) / (2 * length);
    const joint = start.clone().addScaledVector(direction, along).addScaledVector(bend, Math.sqrt(Math.max(0, upper * upper - along * along)));
    return { joint, end };
  }
  handTo(player, index, target, { style = 'relaxed', openness = 0, palmTarget = null } = {}) {
    const arm = player.arms[index], d = player.dimensions;
    const { joint: elbow, end: hand } = this.solveLimb(arm.shoulder, target, d.upperArm, d.forearm + d.handLength / 2, new THREE.Vector3(index === 0 ? -.4 : .4, -1, -.2));
    const direction = hand.clone().sub(elbow).normalize();
    const wrist = elbow.clone().addScaledVector(direction, d.forearm);
    this.segment(arm.upper, arm.shoulder, elbow, .075); this.segment(arm.fore, elbow, wrist, .061);
    arm.elbow.position.copy(elbow); arm.wrist.position.copy(wrist); arm.hand.position.copy(hand);
    const palmDirection = palmTarget ? palmTarget.clone().sub(hand)
      : new THREE.Vector3(style === 'open' || openness > .5 ? 0 : index === 0 ? 1 : -1, 0, 1);
    orientHand(arm.hand, direction, palmDirection);
    poseHand(arm.hand, style, openness);
  }
  draw(progress, { grid = true, names = true, jumbotron = true, activePlayerId = null, origin = null, timeMs = 0 } = {}) {
    if (!this.plan || this.disposed) return;
    if (this.ball.userData.appearanceVersion !== BASKETBALL_APPEARANCE_VERSION) {
      const old = this.ball, retired = new THREE.Group(); retired.add(old);
      this.ball = createBasketball(); this.ball.position.copy(old.position); this.ball.rotation.copy(old.rotation);
      this.scene.add(this.ball); this.clearGroup(retired);
    }
    this.updateBasketClock();
    if (this.skillBoard) {
      this.skillBoard.mesh.visible = this.skillBoardVisible !== false;
      this.skillBoard.roll.visible = this.skillBoardVisible !== false;
      // A renderer can be hot-reloaded into an already-mounted component that
      // does not yet supply the new selection prop. Always fall back to the
      // actual holder, and keep the last player visible during a check/inbound.
      const candidate = this.skillBoardPlayer ?? this.plan.state.ball_holder;
      if (Number.isInteger(candidate) && candidate >= 0 && candidate < this.plan.state.positions.length) this.lastSkillBoardPlayer = candidate;
      updateSkillBoard(this.skillBoard, { ...this.plan.state, ...this.skillBoardMetadata }, this.lastSkillBoardPlayer, this.playerNames, this.playerNumbers);
    }
    this.updateBackboardEstimate();
    this.showJumbotron = jumbotron;
    if (this.jumbotron) updateJumbotron(this.jumbotron, this.plan.state, this.playerNames);
    if (this.courtScoreboard) {
      this.courtScoreboard.mesh.visible = this.courtScoreVisible === true;
      if (this.courtScoreVisible) updateCourtScoreboard(this.courtScoreboard, this.plan.state);
    }
    const frame = applyGuarding(applyDribble(blendInterruptedFrame(sampleTransition(this.plan, progress, this.physiques), origin, origin ? sampleTransition(this.plan, 0, this.physiques) : null), this.plan, timeMs, this.physiques), this.plan, timeMs);
    this.updateReferee(frame);
    this.updateBasketFlash(frame.basketFlash);
    if (this.basketNet) {
      const shake = updateBasketNet(this.basketNet, this.plan.shot, frame.progress);
      this.rim.rotation.z = shake * .045;
      this.rim.position.y = 2.65 + shake * .012;
    }
    frame.physiques = this.physiques; frame.policyLabels = this.policyLabels; frame.basketClock = this.hoopClock?.values; this.frame = frame;
    frame.jumbotron = this.jumbotron?.values;
    frame.backboardPps = this.backboardEstimate?.value;
    const fg = this.policyLabels.find(label => label.floor);
    const fgPose = fg && frame.poses[fg.playerId];
    this.floorFg.visible = Boolean(fgPose);
    if (fgPose) {
      const paintKey = JSON.stringify([fg.title, FLOOR_FG_STYLE]);
      if (this.floorFg.userData.paintKey !== paintKey) {
        const texture = this.floorFg.material.map, ctx = texture.image.getContext('2d');
        ctx.clearRect(0, 0, 512, 192);
        ctx.font = FLOOR_FG_STYLE.font; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
        ctx.lineJoin = 'round'; ctx.lineWidth = FLOOR_FG_STYLE.lineWidth; ctx.strokeStyle = FLOOR_FG_STYLE.stroke; ctx.fillStyle = FLOOR_FG_STYLE.fill;
        ctx.strokeText(fg.title, 256, 100, 490); ctx.fillText(fg.title, 256, 100, 490);
        texture.needsUpdate = true; this.floorFg.userData.text = fg.title; this.floorFg.userData.paintKey = paintKey;
      }
      // Offset along the player's facing direction, beyond the shoes/ring.
      this.floorFg.position.set(fgPose.position[0] + Math.sin(fgPose.facing) * .65, .058,
        fgPose.position[2] + Math.cos(fgPose.facing) * .65);
    }
    this.grid.visible = grid;
    for (let i = 0; i < this.players.length; i++) {
      const p = this.players[i], pose = frame.poses[i], d = p.dimensions;
      const cos = Math.cos(pose.facing), sin = Math.sin(pose.facing);
      const footTargets = pose.feet.map(([dx, lift, dz, yaw], side) => {
        const stance = p.legs[side].hip.x;
        const x = dx + Math.cos(yaw) * stance;
        const z = dz - Math.sin(yaw) * stance;
        return new THREE.Vector3(x * cos - z * sin, d.ankleHeight + lift, x * sin + z * cos);
      });
      // Lower the hips enough for the supporting foot to stay on the court
      // as the torso moves over it, keeping the avatar's leg lengths fixed.
      const reach = d.upperLeg + d.lowerLeg - .00002;
      const crouch = Math.max(0, ...footTargets.map((foot, side) => {
        const horizontal = Math.hypot(foot.x - p.legs[side].hip.x, foot.z);
        return d.hipHeight - foot.y - Math.sqrt(Math.max(0, reach ** 2 - horizontal ** 2));
      }));
      p.root.position.set(...pose.position); p.body.position.y = pose.jump - crouch;
      p.body.rotation.set(0, pose.facing, 0);
      p.shadow.material.opacity = 1 - Math.min(.65, pose.jump * .55);
      p.shadow.scale.setScalar(1 + pose.jump * .25);
      p.head.rotation.y = pose.headYaw;
      p.label.visible = names;
      p.label.position.set(-Math.sin(pose.facing) * .53, .06, -Math.cos(pose.facing) * .53);
      p.label.rotation.set(-Math.PI / 2, pose.facing + Math.PI, 0, 'YXZ');
      p.ring.scale.setScalar(i === activePlayerId ? 1.3 : 1);
      p.ring.userData.teamColor ??= p.ring.material.color.getHex();
      p.ring.material.color.set(this.situationEditing && i === activePlayerId ? '#ffdd44' : p.ring.userData.teamColor);
      const handTargets = [];
      for (let side = 0; side < 2; side++) {
        const sign = side === 0 ? -1 : 1, leg = p.legs[side];
        const target = footTargets[side];
        target.y += crouch;
        const { joint: knee, end: foot } = this.solveLimb(leg.hip, target, d.upperLeg, d.lowerLeg, new THREE.Vector3(0, 0, 1));
        const hem = leg.hip.clone().lerp(knee, .62);
        // Only draw the exposed thigh below the shorts. The hidden upper thigh
        // otherwise pokes through the narrower fabric at the hips.
        this.segment(leg.upper, hem, knee, .064); this.segment(leg.lower, knee, foot, .064);
        this.segment(leg.shorts, leg.hip.clone().lerp(knee, .12), hem, .104);
        this.segment(leg.hem, leg.hip.clone().lerp(knee, .59), hem, .111);
        leg.knee.position.copy(knee);
        this.segment(leg.sock, foot, foot.clone().add(new THREE.Vector3(0, .16, 0)), .052);
        const shoeYaw = pose.feet[side][3] - pose.facing;
        leg.shoe.rotation.y = shoeYaw;
        leg.shoe.position.copy(foot).add(new THREE.Vector3(.07 * Math.sin(shoeYaw), -d.ankleHeight / 2, .07 * Math.cos(shoeYaw)));
        const resting = new THREE.Vector3(sign * (d.shoulderWidth / 2 + .06), d.shoulderHeight - d.palmReach * .92, .1 - target.z * .25);
        const spread = new THREE.Vector3(sign * (d.shoulderWidth / 2 + d.palmReach * .94), d.shoulderHeight - d.palmReach * .08, .12);
        const raised = new THREE.Vector3(sign * (d.shoulderWidth / 2 + d.palmReach * .18), d.shoulderHeight + d.palmReach * .96, .12);
        const contest = Math.max(pose.contest || 0, pose.contestArms?.[side] || 0);
        handTargets[side] = resting.lerp(spread, pose.guard || 0).lerp(raised, contest);
        this.handTo(p, side, handTargets[side], { openness: Math.max(pose.guard || 0, contest) });
      }
      p.root.updateMatrixWorld(true);
      const localBall = p.body.worldToLocal(v3(frame.ball));
      if (pose.gesture) {
        let hands = [0, 1];
        if (pose.gesture === 'layup') {
          const basket = p.body.worldToLocal(v3(this.plan.basket)); hands = [basket.x < 0 ? 0 : 1];
        }
        if (pose.gesture === 'block' || pose.gesture === 'steal') hands = [localBall.x < 0 ? 0 : 1];
        for (const hand of hands) {
          let target;
          if (pose.gesture === 'steal') target = localBall.clone();
          else if (['pass', 'catch'].includes(pose.gesture)) target = new THREE.Vector3((hand ? 1 : -1) * d.shoulderWidth * .25, d.chestHeight, d.forwardReach);
          else target = new THREE.Vector3((hand ? 1 : -1) * d.shoulderWidth * .3, d.raisedHeight, .12);
          const nearBall = localBall.distanceTo(p.arms[hand].shoulder) < d.palmReach + .14;
          const touchingBall = nearBall && (pose.gesture !== 'jump' || progress < .25);
          if (touchingBall) target.copy(localBall).add(new THREE.Vector3(hand ? .13 : -.13, 0, 0));
          this.handTo(p, hand, target, { style: touchingBall && !['block', 'steal'].includes(pose.gesture) ? 'grip' : 'open', palmTarget: localBall });
        }
      } else if (frame.attachment === i) {
        // The hand follows the top of the bounce and releases the ball below
        // waist height, rather than reaching all the way down to the floor.
        const target = localBall.clone(), hand = frame.dribbleHand ?? 0;
        if (frame.dribbler === i) target.y = Math.max(d.shoulderHeight - d.palmReach * .9, localBall.y + .12);
        else target.x += hand ? .13 : -.13;
        this.handTo(p, hand, target, { style: frame.dribbler === i ? 'open' : 'grip', palmTarget: localBall });
      } else if (pose.swipe > 0) {
        const hand = localBall.x < 0 ? 0 : 1;
        // Reach with the near hand, keeping the other arm spread. IK limits
        // the reach to this player's actual arm length, including long arms.
        const target = localBall.clone();
        target.y = Math.max(d.shoulderHeight - d.palmReach * .65, target.y);
        this.handTo(p, hand, handTargets[hand].clone().lerp(target, pose.swipe), { style: 'open', palmTarget: localBall });
      }
    }
    this.ball.position.set(...frame.ball); this.ball.rotation.set(progress * 8, progress * 5, 0);
    this.avatars.updateMatrixWorld(true);
    this.updateSituationSelection(activePlayerId);
    for (const { nodes, mesh } of this.batches) {
      nodes.forEach((node, index) => mesh.setMatrixAt(index, node.matrixWorld));
      mesh.instanceMatrix.needsUpdate = true;
    }
    this.render(); return frame;
  }
  resetCamera(overhead = false) {
    if (!this.center) return;
    this.camera.zoom = 1;
    this.controls.target.set(this.center[0], .4, this.center[2]);
    // Same shallow tabletop angle as the demo, rotated to the real +x court.
    const elevation = overhead ? 1.55 : .83, yaw = .30, radius = this.span * 2;
    this.camera.position.set(this.center[0] + radius * Math.cos(elevation) * Math.cos(yaw), radius * Math.sin(elevation), this.center[2] - radius * Math.cos(elevation) * Math.sin(yaw));
    this.controls.minZoom = .65; this.controls.maxZoom = 2.5;
    this.camera.lookAt(this.controls.target); this.camera.updateMatrixWorld(true);
    const { minX, maxX, minZ, maxZ } = this.bounds;
    const points = [];
    for (const x of [minX - .25, maxX + .25]) for (const z of [minZ - .25, maxZ + .25]) points.push(new THREE.Vector3(x, 0, z));
    const hoop = axial(this.plan.state.basket_position || [0, 0]);
    points.push(new THREE.Vector3(hoop[0] - .7, 4.5, hoop[2] - .7), new THREE.Vector3(hoop[0], 4.5, hoop[2] + .7));
    if (!overhead && this.showJumbotron !== false && this.jumbotron) points.push(...this.jumbotron.bounds.map(p => p.clone()));
    points.forEach(p => p.applyMatrix4(this.camera.matrixWorldInverse));
    this.framing = [Math.max(...points.map(p => Math.abs(p.x))) * 1.12, Math.max(...points.map(p => Math.abs(p.y))) * 1.12];
    this.controls.update(); this.resize();
  }
  resize() {
    if (this.disposed) return;
    const rect = this.canvas.getBoundingClientRect(); if (!rect.width || !rect.height) return;
    const aspect = rect.width / rect.height;
    // Give taller viewports a closer default framing while preserving the
    // user's camera angle, pan, and zoom. Very wide layouts keep their fit.
    const fill = Math.max(.88, Math.min(1, aspect / 1.5));
    const half = (this.framing ? Math.max(this.framing[1], this.framing[0] / aspect) : 10) * fill;
    Object.assign(this.camera, { left: -half * aspect, right: half * aspect, top: half, bottom: -half });
    this.renderer.setSize(rect.width, rect.height, false); this.camera.updateProjectionMatrix(); this.render();
  }
  updateMoveArrows() {
    // Lazy initialization also supports updating an already-mounted court.
    this.moveArrows ??= new Map();
    for (const mesh of this.moveArrows.values()) mesh.visible = false;
    if (!this.frame) return;
    for (const label of this.policyLabels.filter(label => label.move)) {
      const pose = this.frame.poses[label.playerId];
      if (!pose) continue;
      let mesh = this.moveArrows.get(label.key);
      if (!mesh) {
        const canvas = document.createElement('canvas'); canvas.width = 512; canvas.height = 256;
        const texture = new THREE.CanvasTexture(canvas); texture.colorSpace = THREE.SRGBColorSpace;
        texture.anisotropy = this.renderer.capabilities.getMaxAnisotropy();
        mesh = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), new THREE.MeshBasicMaterial({
          map: texture, transparent: true, depthWrite: false, toneMapped: false,
        }));
        this.moveArrows.set(label.key, mesh); this.scene.add(mesh);
      }
      const [dx, , dz] = axial(label.direction), distance = Math.hypot(dx, dz);
      // Leave the location ring visible; the tip reaches into the neighbor tile.
      const start = .34, end = distance * .97, center = (start + end) / 2;
      mesh.position.set(pose.position[0] + dx / distance * center, .061,
        pose.position[2] + dz / distance * center);
      mesh.rotation.set(-Math.PI / 2, 0, -Math.atan2(dz, dx));
      mesh.scale.set(end - start, .39, 1); mesh.visible = true;
      // Rotate only the lettering when an arrow points screen-left. The arrow
      // itself always points toward the legal neighboring move cell.
      const flip = dx * this.camera.matrixWorld.elements[0] + dz * this.camera.matrixWorld.elements[2] < 0;
      const probability = Math.max(0, Math.min(1, label.moveProbability ?? 0));
      const key = `probability-color-v1:${probability}:${label.percentage}:${flip}`;
      if (mesh.userData.paintKey === key) continue;
      const texture = mesh.material.map, ctx = texture.image.getContext('2d');
      ctx.clearRect(0, 0, 512, 256);
      ctx.beginPath(); ctx.moveTo(12, 64); ctx.lineTo(322, 64); ctx.lineTo(322, 14);
      ctx.lineTo(498, 128); ctx.lineTo(322, 242); ctx.lineTo(322, 192); ctx.lineTo(12, 192); ctx.closePath();
      // Use the absolute probability, so colors remain comparable across players.
      ctx.fillStyle = new THREE.Color('#65776b').lerp(new THREE.Color('#27ed55'), probability).getStyle();
      ctx.strokeStyle = '#13202c'; ctx.lineWidth = 10; ctx.lineJoin = 'round'; ctx.fill(); ctx.stroke();
      ctx.save(); ctx.translate(180, 128); if (flip) ctx.rotate(Math.PI);
      ctx.font = 'bold 104px sans-serif'; ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
      ctx.fillStyle = '#ffffff'; ctx.strokeStyle = '#000000'; ctx.lineWidth = 10;
      ctx.strokeText(label.percentage, 0, 3, 288); ctx.fillText(label.percentage, 0, 3, 288); ctx.restore();
      texture.needsUpdate = true; mesh.userData.paintKey = key;
    }
  }
  render() {
    if (this.disposed) return;
    this.updateMoveArrows();
    // A suspended screen would cover players in a top-down view. Hide it
    // automatically there; the user's toggle remains selected when orbiting back.
    if (this.jumbotron) this.jumbotron.group.visible = this.showJumbotron !== false && this.controls.getPolarAngle() > .25;
    this.renderer.render(this.scene, this.camera);
    if (!this.policyCanvas || !this.frame) return;
    const rect = this.canvas.getBoundingClientRect();
    const project = point => {
      const v = point.clone().project(this.camera);
      return v.z >= -1 && v.z <= 1 ? [(v.x + 1) * rect.width / 2, (1 - v.y) * rect.height / 2] : null;
    };
    const obstacles = this.players.flatMap((p, i) => {
      const pose = this.frame.poses[i]; if (!pose) return [];
      const base = v3(pose.position), top = project(base.clone().add(new THREE.Vector3(0, p.dimensions.height + pose.jump, 0))), foot = project(base);
      if (!top || !foot) return [];
      return [{ x: Math.min(top[0], foot[0]) - 13, y: Math.min(top[1], foot[1]), width: Math.abs(top[0] - foot[0]) + 26, height: Math.abs(foot[1] - top[1]) }];
    });
    // The selection pointer is a camera-facing sprite, so reserve its projected
    // rectangle as the camera moves rather than a fixed offset above the player.
    if (this.situationArrow?.visible) {
      const arrow = this.situationArrow;
      const position = arrow.getWorldPosition(new THREE.Vector3());
      const scale = arrow.getWorldScale(new THREE.Vector3());
      const corners = [[0, 0], [1, 0], [1, 1], [0, 1]].map(([x, y]) => project(
        new THREE.Vector3((x - arrow.center.x) * scale.x, (y - arrow.center.y) * scale.y, 0)
          .applyQuaternion(this.camera.quaternion).add(position)));
      if (corners.every(Boolean)) {
        const xs = corners.map(point => point[0]), ys = corners.map(point => point[1]);
        obstacles.push({ x: Math.min(...xs) - 6, y: Math.min(...ys) - 6,
          width: Math.max(...xs) - Math.min(...xs) + 12, height: Math.max(...ys) - Math.min(...ys) + 12 });
      }
    }
    // Keep screen-space badges clear of the shot percentage painted on the floor.
    if (this.floorFg.visible) {
      const corners = [[-.45, -.225], [.45, -.225], [.45, .225], [-.45, .225]]
        .map(([x, y]) => project(this.floorFg.localToWorld(new THREE.Vector3(x, y, 0))));
      if (corners.every(Boolean)) {
        const xs = corners.map(point => point[0]), ys = corners.map(point => point[1]);
        obstacles.push({ x: Math.min(...xs) - 5, y: Math.min(...ys) - 5,
          width: Math.max(...xs) - Math.min(...xs) + 10, height: Math.max(...ys) - Math.min(...ys) + 10 });
      }
    }
    // Policy badges must not cover the percentages printed on the move arrows.
    for (const mesh of this.moveArrows.values()) {
      if (!mesh.visible) continue;
      const corners = [[-.5, -.5], [.5, -.5], [.5, .5], [-.5, .5]]
        .map(([x, y]) => project(mesh.localToWorld(new THREE.Vector3(x, y, 0))));
      if (!corners.every(Boolean)) continue;
      const xs = corners.map(point => point[0]), ys = corners.map(point => point[1]);
      obstacles.push({ x: Math.min(...xs), y: Math.min(...ys),
        width: Math.max(...xs) - Math.min(...xs), height: Math.max(...ys) - Math.min(...ys) });
    }
    paintPolicyOverlay(this.policyCanvas, this.policyLabels.filter(label => !label.floor && !label.move), (label, endpoint) => {
      const pose = this.frame.poses[label.playerId], p = this.players[label.playerId];
      if (!pose || !p) return null;
      const point = v3(pose.position);
      if (label.shoot) {
        // Project a world-space arc so it follows camera orbit, pan, and export framing.
        point.y += p.dimensions.height + pose.jump;
        const target = v3(axial(this.plan.state.basket_position || [0, 0])); target.y = 3.05;
        const t = typeof endpoint === 'number' ? endpoint : .5;
        const rise = Math.max(1, point.distanceTo(target) * .2);
        point.lerp(target, t); point.y += 4 * t * (1 - t) * rise;
        return project(point);
      }
      if (label.pass && label.receiverId !== null) {
        const receiver = this.frame.poses[label.receiverId];
        if (!receiver) return null;
        const target = v3(receiver.position);
        if (endpoint === 'target') point.copy(target);
        else if (endpoint !== 'source') point.lerp(target, .55);
        point.y += .8;
        return project(point);
      }
      if (label.direction) point.add(v3(axial(label.direction))).y = .12;
      else point.y += p.dimensions.height + pose.jump + .25;
      return project(point);
    }, obstacles, this.renderer.getPixelRatio());
  }
  clearGroup(group) {
    group.traverse((node) => {
      if (node.isInstancedMesh) node.dispose();
      if (node.geometry && ![...this.geometry.values()].includes(node.geometry)) node.geometry.dispose();
      for (const mat of Array.isArray(node.material) ? node.material : [node.material]) {
        if (mat && ![...this.materials.values()].includes(mat)) { mat.map?.dispose(); mat.bumpMap?.dispose(); mat.dispose(); }
      }
    }); group.clear();
  }
  dispose() {
    if (this.disposed) return; this.disposed = true;
    this.resizeObserver.disconnect(); this.controls.removeEventListener('change', this.changed); this.controls.dispose();
    this.canvas.removeEventListener('pointerdown', this.down); this.canvas.removeEventListener('pointerup', this.up);
    this.canvas.removeEventListener('pointermove', this.situationHover); this.canvas.removeEventListener('webglcontextlost', this.contextLost);
    this.clearGroup(this.scene); for (const g of this.geometry.values()) g.dispose(); for (const m of this.materials.values()) m.dispose(); this.renderer.dispose(); this.renderer.forceContextLoss();
  }
}
