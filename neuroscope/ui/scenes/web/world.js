/*
 * The 3D world: a laboratory that you fly through, with an electrode array in
 * the middle and a place for every page of the app around it.
 *
 * Results: columns, spike flashes, links, traces, spectra, the head and the
 * game. Drawn for atmosphere: the laboratory, its screens, the cells, the
 * particles and the character. Nothing is computed here. Everything is served
 * by the app, so it needs no internet.
 *
 * The picture goes straight to the screen, without passes for effects. On
 * built-in graphics such a pass can cost ten times as much as the world
 * itself, so the glow is painted with sprites instead.
 */
(() => {
  "use strict";
  const T = THREE;
  const SKINS = {
    lab: { INK: "#05070B", MAIN: "#3F93FF", PALE: "#BFDCFF", SECOND: "#8496AE", THIRD: "#2B5FC4", BODY: "#10151D", EDGE: "#4A6284", LOW: "#1B3A68" },
    living: { INK: "#020D0C", MAIN: "#1FE0A8", PALE: "#9FFFE8", SECOND: "#A55CFF", THIRD: "#22C7D6", BODY: "#0A2A27", EDGE: "#2FCFA3", LOW: "#0A6B58" },
  };
  let { INK, MAIN, PALE, SECOND, THIRD, BODY, EDGE, LOW } = SKINS.lab;
  const GOLD = "#E3B25A", AMBER = "#FFB454", RED = "#EB6263", BLUE = "#4C9DF5", MARK = "#FF8A4C";
  const RING = 74, HALF = 32, TALL = 15, WALL = 156, FOG = 0.0046;
  const SHARP = [2, 1.25, 1, 0.8, 0.6];    // pixels per point, from finest to fastest
  const V = (x, y, z) => new T.Vector3(x, y, z);
  const clamp = (v, a, b) => Math.min(b, Math.max(a, v));
  const { textSprite, short } = window.NeuroKit;

  // The same drawing every time, so that places can be recognised.
  function dice(seed) {
    return () => {
      seed = (seed + 0x6D2B79F5) | 0;
      let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  function el(tag, attrs = {}, ...inside) {
    const node = document.createElement(tag);
    for (const [k, v] of Object.entries(attrs)) {
      if (k === "on") for (const [name, run] of Object.entries(v)) node.addEventListener(name, run);
      else if (k === "class") node.className = v;
      else if (v === true) node.setAttribute(k, "");
      else if (v !== false && v != null) node.setAttribute(k, v);
    }
    node.append(...inside.filter((x) => x != null));
    return node;
  }
  const button = (text, run, more = {}) => el("button", { type: "button", on: { click: run }, ...more }, text);

  // Own shaders end like those of three.js, so that all colours match.
  const paint = (options) => new T.ShaderMaterial({ ...options, fragmentShader: options.fragmentShader.replace(/\}\s*$/,
    "\n#include <tonemapping_fragment>\n#include <colorspace_fragment>\n}") });
  const FOG_GLSL = `
    uniform vec3 uInk; uniform float uFog;
    float fog(float d) { return 1.0 - exp(-uFog * uFog * d * d); }
    // Things right in front of the camera dissolve instead of filling the view.
    void clearNear(float d) { if (fract(52.98 * fract(dot(gl_FragCoord.xy, vec2(0.0671, 0.00584)))) > smoothstep(1.5, 7.0, d)) discard; }`;
  const FLASH_GLSL = `
    uniform sampler2D uFlash; uniform float uCount;
    float flash(float n) { return n < 0.0 ? 0.0 : texture2D(uFlash, vec2((n + 0.5) / uCount, 0.5)).r; }`;

  function tissue(uniforms, instanced) {
    return paint({
      uniforms, side: T.FrontSide,
      vertexShader: `
        ${FLASH_GLSL}
        attribute vec3 aTint; attribute vec3 aNear;
        uniform float uTime;
        varying vec3 vN, vV, vTint; varying float vGlow, vDepth;
        void main() {
          vec3 p = position; vec3 n = normal;
          ${instanced ? "p += n * 0.035 * sin(uTime * 1.3 + aNear.x * 7.0); vec4 w = instanceMatrix * vec4(p, 1.0); n = mat3(instanceMatrix) * n;"
            : "vec4 w = vec4(p, 1.0);"}
          w.y += 0.12 * sin(uTime * 0.6 + w.x * 0.21 + w.z * 0.17) * smoothstep(0.4, 5.0, w.y);
          vec4 m = modelViewMatrix * w;
          vN = normalize(normalMatrix * n); vV = normalize(-m.xyz); vTint = aTint; vDepth = -m.z;
          vGlow = mix(flash(aNear.x), flash(aNear.y), aNear.z);
          gl_Position = projectionMatrix * m;
        }`,
      fragmentShader: `
        ${FOG_GLSL}
        varying vec3 vN, vV, vTint; varying float vGlow, vDepth;
        void main() {
          clearNear(vDepth);
          float face = max(dot(normalize(vN), vV), 0.0);
          float rim = pow(1.0 - face, 2.4);
          vec3 c = vTint * (0.014 + 0.05 * max(vN.y, 0.0) + 0.72 * rim) + vTint * 0.09 * pow(face, 6.0);
          c += (vTint + vec3(0.12)) * vGlow * (0.07 + 0.6 * rim);
          gl_FragColor = vec4(mix(c, uInk, fog(vDepth)), 1.0);
        }`,
    });
  }

  // A tube that gets thinner, with the electrodes at both of its ends.
  function branch(curve, from, to, thick, thin, tint, near) {
    const rows = Math.max(5, Math.round(curve.getLength() / 0.8)), sides = 7;
    const tube = new T.TubeGeometry(curve, rows, 1, sides), p = tube.attributes.position;
    const count = p.count, tints = new Float32Array(count * 3), nears = new Float32Array(count * 3);
    const middle = V(), spot = V();
    for (let i = 0; i <= rows; i++) {
      curve.getPointAt(i / rows, middle);
      const r = thin + (thick - thin) * Math.pow(1 - i / rows, 1.7);
      for (let j = 0; j <= sides; j++) {
        const k = i * (sides + 1) + j;
        spot.fromBufferAttribute(p, k).sub(middle).multiplyScalar(r).add(middle);
        p.setXYZ(k, spot.x, spot.y, spot.z);
        tints.set([tint.r, tint.g, tint.b], k * 3);
        nears.set([near[0], near[1], i / rows], k * 3);
      }
    }
    tube.deleteAttribute("uv");
    tube.setAttribute("aTint", new T.BufferAttribute(tints, 3));
    tube.setAttribute("aNear", new T.BufferAttribute(nears, 3));
    return tube;
  }

  function wander(random, start, way, length, bend, floor) {
    const points = [start.clone()], at = start.clone(), dir = way.clone().normalize();
    for (let n = 0; n < 5; n++) {
      dir.add(V(random() - 0.5, (random() - 0.55) * 0.7, random() - 0.5).multiplyScalar(bend)).normalize();
      at.addScaledVector(dir, length / 5);
      at.y = Math.max(floor, at.y);
      points.push(at.clone());
    }
    return new T.CatmullRomCurve3(points);
  }

  function lump(random, detail) {
    const shape = new T.IcosahedronGeometry(1, detail), p = shape.attributes.position, v = V();
    const waves = Array.from({ length: 5 }, () => [V(random() - 0.5, random() - 0.5, random() - 0.5).multiplyScalar(5), random() * 6]);
    for (let i = 0; i < p.count; i++) {
      v.fromBufferAttribute(p, i);
      let r = 1;
      for (const [w, o] of waves) r += 0.055 * Math.sin(v.dot(w) + o);
      p.setXYZ(i, v.x * r, v.y * r * 0.86, v.z * r);
    }
    shape.deleteAttribute("uv");
    shape.computeVertexNormals();
    // Icosahedra share no vertices, so round normals look smoother.
    const n = shape.attributes.normal;
    for (let i = 0; i < p.count; i++) { v.fromBufferAttribute(p, i).normalize(); n.setXYZ(i, v.x, v.y, v.z); }
    return shape;
  }

  const glow = (color, opacity = 1, more = {}) => new T.MeshBasicMaterial({
    color, transparent: true, opacity, blending: T.AdditiveBlending, depthWrite: false, ...more });

  // A flat band along points in one plane, for curves that stay visible from afar.
  function band(points, width) {
    const p = [], index = [];
    points.forEach(([x, y], i) => {
      const [ax, ay] = points[Math.max(0, i - 1)], [bx, by] = points[Math.min(points.length - 1, i + 1)];
      const d = Math.hypot(bx - ax, by - ay) || 1, nx = -(by - ay) / d * width / 2, ny = (bx - ax) / d * width / 2;
      p.push(x + nx, y + ny, 0, x - nx, y - ny, 0);
      if (i) index.push(2 * i - 2, 2 * i - 1, 2 * i, 2 * i, 2 * i - 1, 2 * i + 1);
    });
    const g = new T.BufferGeometry();
    g.setAttribute("position", new T.Float32BufferAttribute(p, 3));
    g.setIndex(index);
    return g;
  }

  class World {
    constructor(data, send) {
      ({ INK, MAIN, PALE, SECOND, THIRD, BODY, EDGE, LOW } = SKINS[data.look] || SKINS.lab);
      document.body.classList.add("world");
      document.body.classList.toggle("green", data.look === "living");
      this.data = data; this.send = send;
      this.calm = matchMedia("(prefers-reduced-motion: reduce)").matches || !data.motion;
      this.stopped = new AbortController();
      this.keys = new Set(); this.stick = { x: 0, y: 0 }; this.lift = 0;
      this.time = 0; this.hits = []; this.tick = []; this.labels = [];
      this.found = new Set(JSON.parse(sessionStorage.getItem("ns-found") || "[]"));
      this.places = [
        { ...data.array_place, at: V(0, 0, 0), stand: V(0, 25, 47), look: V(0, 3, 0), center: true },
        ...data.places.map((place, n) => {
          const turn = n / data.places.length * Math.PI * 2, way = V(Math.sin(turn), 0, Math.cos(turn));
          return { ...place, turn, at: way.clone().multiplyScalar(RING),
            stand: way.clone().multiplyScalar(RING + 25).setY(9.5), look: way.clone().multiplyScalar(RING).setY(7) };
        }),
      ];
      this.setup();
      this.laboratory(); this.microscope(); this.chip(); this.culture(); this.particles(); this.character();
      this.stations();
      this.hud = new Hud(this);
      this.connect();

      const back = this.places.find((p) => p.title === data.at);
      this.pos = V(0, 15, 108); this.vel = V(); this.yaw = 0; this.pitch = -0.1; this.bank = 0;
      if (back) this.arrive(back); else this.hud.intro();
      this.eye = this.pos.clone();
      this.fresh = true; this.clock = performance.now(); this.slow = []; this.quality = "auto"; this.grade(1);
      this.loop = this.loop.bind(this);
      this.request = requestAnimationFrame(this.loop);
    }

    setup() {
      const stage = document.getElementById("stage");
      this.renderer = new T.WebGLRenderer({ antialias: true, powerPreference: "high-performance" });
      this.canvas = this.renderer.domElement;
      stage.replaceChildren(this.canvas);
      this.renderer.toneMapping = T.ACESFilmicToneMapping;
      this.renderer.toneMappingExposure = 1.15;
      this.scene = new T.Scene();
      this.scene.background = new T.Color(INK);
      this.scene.fog = new T.FogExp2(INK, FOG);
      const room = new T.PMREMGenerator(this.renderer);
      this.scene.environment = room.fromScene(new T.RoomEnvironment(), 0.04).texture;
      this.scene.environmentIntensity = 0.4;
      room.dispose();
      this.camera = new T.PerspectiveCamera(60, 1, 0.1, 420);
      this.scene.add(new T.HemisphereLight("#BFD6FF", "#0A0F18", 0.9));
      const sun = new T.DirectionalLight("#EAF2FF", 1.7);
      sun.position.set(20, 60, 25);
      this.scene.add(sun);

      const nodes = this.data.array.nodes;
      this.flash = new Float32Array(Math.max(1, nodes.length));
      this.flashMap = new T.DataTexture(this.flash, this.flash.length, 1, T.RedFormat, T.FloatType);
      this.flashMap.needsUpdate = true;
      const ink = new T.Color(INK);
      this.shared = { uInk: { value: ink }, uFog: { value: FOG }, uTime: { value: 0 },
        uFlash: { value: this.flashMap }, uCount: { value: this.flash.length }, uEye: { value: V() },
        uMain: { value: new T.Color(MAIN) }, uSecond: { value: new T.Color(SECOND) } };
    }

    add(mesh) { mesh.frustumCulled = false; this.scene.add(mesh); return mesh; }

    laboratory() {
      const HALL = `
        uniform vec3 uInk, uMain, uSecond; uniform float uTime;
        float box(float v, float a, float b) { float f = fwidth(v) + 0.0005; return smoothstep(a - f, a + f, v) - smoothstep(b - f, b + f, v); }
        float dice(vec2 p) { return fract(sin(dot(p, vec2(12.9898, 78.233))) * 43758.5453); }
        // Panels, light strips and status lamps. x runs round the hall, y goes up.
        vec3 wall(float x, float y) {
          float n = x * 96.0, part = floor(n), u = fract(n), kind = mod(part, 8.0);
          float up = y / 15.0, row = floor(up), v = fract(up), shade = dice(vec2(part, row));
          vec3 c = uSecond * (0.018 + 0.022 * shade);
          c *= box(u, 0.03, 0.97) * box(v, 0.02, 0.98) * 0.85 + 0.15;
          c *= smoothstep(80.0, 0.0, y) * 0.8 + 0.25;
          float strip = box(u, 0.44, 0.56) * step(kind, 0.5);
          c += uMain * strip * (0.75 + 0.5 * smoothstep(0.0, 60.0, y)) * step(y, 62.0);
          c += uMain * exp(-abs(u - 0.5) * 5.0) * step(kind, 0.5) * 0.10;
          c += mix(uSecond, vec3(1.0), 0.4) * (box(y, 15.2, 15.7) * 0.55 + box(y, 45.2, 45.6) * 0.35);
          vec2 lamp = vec2(u * 10.0, v * 22.0), id = floor(lamp) + part * 17.0 + row * 5.0;
          float on = step(0.72, dice(id)) * step(0.35, fract(dice(id + 3.0) * 7.0 + uTime * (0.15 + dice(id) * 0.5)));
          float dot_ = box(fract(lamp.x), 0.25, 0.75) * box(fract(lamp.y), 0.3, 0.7);
          c += mix(uMain, vec3(1.0), 0.25) * on * dot_ * step(3.5, kind) * step(kind, 4.5) * step(0.5, row) * step(row, 2.5) * 0.9;
          return c;
        }`;
      const round = (shape, options) => this.add(new T.Mesh(shape, paint({ uniforms: this.shared, ...options })));
      round(new T.CylinderGeometry(WALL, WALL, 92, 96, 1, true).translate(0, 44, 0), {
        side: T.BackSide, vertexShader: "varying vec3 vP; void main() { vP = position; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }",
        fragmentShader: `${HALL} varying vec3 vP; void main() { float x = atan(vP.x, vP.z) / 6.2831853 + 0.5; gl_FragColor = vec4(mix(wall(x, vP.y + 1.6), uInk, 0.12), 1.0); }`,
      });
      round(new T.CircleGeometry(WALL, 96).rotateX(Math.PI / 2).translate(0, 89, 0), {
        vertexShader: "varying vec3 vP; void main() { vP = position; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }",
        fragmentShader: `${HALL} varying vec3 vP; void main() {
          float r = length(vP.xz), a = atan(vP.x, vP.z) / 6.2831853;
          vec3 c = uSecond * 0.02 * (0.5 + 0.5 * box(fract(a * 48.0), 0.02, 0.98)) * (0.5 + 0.5 * box(fract(r / 13.0), 0.03, 0.97));
          c += mix(uMain, vec3(1.0), 0.55) * (box(r, 52.0, 53.6) + box(r, 98.0, 99.0) * 0.8);
          c += uMain * 0.16 * (exp(-abs(r - 52.8) * 0.2) + 0.7 * exp(-abs(r - 98.5) * 0.2));
          gl_FragColor = vec4(c, 1.0); }`,
      });
      round(new T.CircleGeometry(WALL, 96).rotateX(-Math.PI / 2).translate(0, -1.6, 0), {
        vertexShader: "varying vec3 vP; void main() { vP = position; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }",
        fragmentShader: `${HALL} varying vec3 vP; void main() {
          float r = length(vP.xz), a = atan(vP.x, vP.z) / 6.2831853, d = distance(vP, cameraPosition);
          vec2 tile = vP.xz / 9.0, seam = abs(fract(tile) - 0.5);
          float line = 1.0 - smoothstep(0.0, 0.012 + fwidth(tile.x) * 1.2, 0.5 - max(seam.x, seam.y));
          vec3 c = uSecond * (0.012 + 0.010 * dice(floor(tile)));
          c = mix(c, uInk * 0.4, line * smoothstep(120.0, 30.0, d));
          c += uMain * 0.42 * (box(r, 57.0, 57.35) + box(r, 91.0, 91.4)) + uMain * 0.05 * exp(-pow((r - 74.0) / 14.0, 2.0));
          c += uMain * 0.05 * exp(-r * r / 2300.0);
          // What the polished floor mirrors: the wall and the rings above.
          vec3 ray = normalize(vP - cameraPosition); ray.y = abs(ray.y);
          float b = dot(vP.xz, ray.xz), q = dot(ray.xz, ray.xz), far = (-b + sqrt(max(0.0, b * b + q * (24336.0 - r * r)))) / max(q, 1e-4);
          vec3 at = vP + ray * far;
          float shine = 0.06 + 0.55 * pow(1.0 - ray.y, 4.0);
          if (at.y < 88.0) c += wall(atan(at.x, at.z) / 6.2831853 + 0.5, at.y + 1.6) * shine;
          else { float t = length((vP + ray * (90.0 / ray.y)).xz); c += mix(uMain, vec3(1.0), 0.5) * (exp(-abs(t - 52.8) * 0.5) + exp(-abs(t - 98.5) * 0.5)) * shine; }
          gl_FragColor = vec4(c, 1.0); }`,
      });

      const racks = [], random = dice(17);
      for (let n = 0; n < 72; n++) if (n % 6 < 4) racks.push(n / 72 * 6.2832 + 0.03);
      const rack = this.add(new T.InstancedMesh(new T.BoxGeometry(8.6, 17, 6), paint({
        uniforms: this.shared,
        vertexShader: "varying vec3 vP, vN; varying float vS, vD; void main() { vP = position; vN = normal; vS = float(gl_InstanceID); vec4 m = modelViewMatrix * instanceMatrix * vec4(position, 1.0); vD = -m.z; gl_Position = projectionMatrix * m; }",
        fragmentShader: `${HALL} varying vec3 vP, vN; varying float vS, vD; void main() {
          vec3 c = uSecond * (0.02 + 0.045 * max(vN.y, 0.0) + 0.018 * abs(vN.x));
          if (vN.z < -0.5) {
            vec2 g = vec2((vP.x + 4.3) / 8.6, (vP.y + 8.5) / 17.0), k = vec2(g.x * 12.0, g.y * 20.0), id = floor(k) + vS * 13.0;
            c = uSecond * 0.012 + uSecond * 0.05 * box(fract(k.y), 0.0, 0.08);
            float on = step(0.62, dice(id)) * step(0.4, fract(dice(id + 1.0) * 5.0 + uTime * (0.3 + dice(id + 2.0))));
            float led = box(fract(k.x), 0.3, 0.7) * box(fract(k.y), 0.42, 0.66) * step(7.0, k.x) * step(k.x, 11.0);
            c += mix(uMain, vec3(0.8, 0.9, 1.0), step(0.86, dice(id + 4.0))) * on * led * 1.1;
            c += uMain * 0.8 * box(g.x, 0.02, 0.035);
          }
          gl_FragColor = vec4(mix(c, uInk, smoothstep(60.0, 260.0, vD) * 0.7), 1.0); }`,
      }), racks.length));
      const o = new T.Object3D();
      racks.forEach((a, n) => { o.position.set(Math.sin(a) * 137, 6.9, Math.cos(a) * 137); o.rotation.y = a; o.updateMatrix(); rack.setMatrixAt(n, o.matrix); });

      const code = ["spikes = detect_spikes(signal)", "rate = len(spikes) / seconds", "", "for channel in array:", "    quality = check(channel)", "    if quality.good:", "        keep(channel)", "",
        "links = tiling(spikes, dt=0.005)", "graph = build_graph(links)", "bursts = find_bursts(spikes)", "", "# feedback closes the loop", "if move.good:", "    orderly_burst()", "else:", "    noise()", "", "assert origin in LABELS"];
      const sheets = [0, 7].map((first) => {
        const pen = document.createElement("canvas").getContext("2d"); pen.canvas.width = 640; pen.canvas.height = 400;
        pen.fillStyle = "#070B12"; pen.fillRect(0, 0, 640, 400); pen.font = "500 25px 'JetBrains Mono', monospace"; pen.textBaseline = "top";
        for (let n = 0; n < 11; n++) {
          const line = code[(first + n) % code.length]; pen.fillStyle = "#3A4A62"; pen.fillText(String(first + n + 1).padStart(2), 18, 20 + n * 33);
          pen.fillStyle = line.startsWith("#") ? "#6F819A" : /^(for|if|else|assert)/.test(line.trim()) ? PALE : MAIN; pen.fillText(line, 72, 20 + n * 33);
        }
        const map = new T.CanvasTexture(pen.canvas); map.colorSpace = T.SRGBColorSpace; map.anisotropy = 4; return map;
      });
      for (let n = 0; n < 12; n++) {
        const a = (n + 0.5) / 12 * 6.2832, screen = new T.Mesh(new T.PlaneGeometry(30, 18.75), new T.MeshBasicMaterial({ map: sheets[n % 2], color: "#C8D6EC", fog: false }));
        const frame = new T.Mesh(new T.PlaneGeometry(31, 19.75), new T.MeshBasicMaterial({ color: EDGE, fog: false }));
        for (const [mesh, r] of [[screen, 144], [frame, 144.4]]) { mesh.position.set(Math.sin(a) * r, 30, Math.cos(a) * r); mesh.rotation.y = a + Math.PI; this.scene.add(mesh); }
      }

      const steel = new T.MeshStandardMaterial({ color: "#8D9BAF", metalness: 0.85, roughness: 0.3 }), dark = new T.MeshStandardMaterial({ color: "#1A212C", metalness: 0.7, roughness: 0.4 }), lit = new T.MeshBasicMaterial({ color: MAIN });
      const shape = (g, geometry, material, x = 0, y = 0, z = 0) => { const mesh = new T.Mesh(geometry, material); mesh.position.set(x, y, z); g.add(mesh); return mesh; };
      [[1, 1], [-1, -1], [1, -1]].forEach(([x, z], n) => {
        const base = new T.Group(), low = new T.Group(), high = new T.Group(), hand = new T.Group();
        shape(base, new T.CylinderGeometry(3.4, 4.2, 3, 32), dark, 0, 0); shape(base, new T.TorusGeometry(3.5, 0.12, 8, 48).rotateX(Math.PI / 2), lit, 0, 1.5); shape(base, new T.CylinderGeometry(2.1, 2.6, 4, 28), steel, 0, 3);
        shape(low, new T.CylinderGeometry(1.9, 1.9, 3.4, 28).rotateX(Math.PI / 2), dark); shape(low, new T.CapsuleGeometry(1.2, 15, 6, 18), steel, 0, 8.4);
        shape(high, new T.CylinderGeometry(1.6, 1.6, 3, 28).rotateX(Math.PI / 2), dark); shape(high, new T.CapsuleGeometry(0.9, 12, 6, 18), steel, 0, 6.8); shape(high, new T.CylinderGeometry(0.93, 0.93, 0.5, 18), lit, 0, 9);
        shape(hand, new T.SphereGeometry(1.15, 20, 14), dark); shape(hand, new T.CylinderGeometry(0.42, 0.3, 4, 16), steel, 0, 2.4); shape(hand, new T.ConeGeometry(0.14, 3.4, 12), lit, 0, 6);
        low.position.y = 5; high.position.y = 17; hand.position.y = 13.8; base.add(low); low.add(high); high.add(hand);
        base.position.set(x * 47, 0, z * 47); base.rotation.y = Math.atan2(-x, -z) - Math.PI / 2; this.scene.add(base);
        this.tick.push((t) => { const s = this.calm ? 0 : t * 0.25 + n * 2.1; low.rotation.z = -0.34 + 0.12 * Math.sin(s); high.rotation.z = -1.25 + 0.16 * Math.sin(s * 1.3); hand.rotation.z = -1.5 - 0.1 * Math.sin(s); base.rotation.y += 0.0009 * Math.sin(s * 0.7); });
      });
    }

    microscope() {
      const steel = new T.MeshStandardMaterial({ color: "#5B687A", metalness: 0.92, roughness: 0.28 });
      const dark = new T.MeshStandardMaterial({ color: "#11161E", metalness: 0.7, roughness: 0.42 });
      const scope = new T.Group();
      const part = (top, low, high, y, m) => {
        const mesh = new T.Mesh(new T.CylinderGeometry(top, low, high, 48), m); mesh.position.y = y; scope.add(mesh);
      };
      part(13, 13, 30, 32, dark); part(15.5, 15.5, 3, 18, steel); part(15, 10, 8, 12.4, steel);
      part(10.2, 10.2, 2, 7.4, dark); part(10, 6.4, 6, 3.4, steel);
      const ring = new T.Mesh(new T.TorusGeometry(15.6, 0.22, 10, 90).rotateX(Math.PI / 2), new T.MeshBasicMaterial({ color: MAIN }));
      ring.position.y = 21; scope.add(ring);
      const lens = new T.Mesh(new T.SphereGeometry(6.2, 40, 16, 0, Math.PI * 2, Math.PI * 0.66, Math.PI * 0.34),
        new T.MeshStandardMaterial({ color: LOW, emissive: MAIN, emissiveIntensity: 0.7, metalness: 0.2, roughness: 0.05 }));
      lens.position.y = 4.2; scope.add(lens);
      scope.position.y = 52;
      this.scene.add(scope);
      this.hits.push({ kind: "scope", at: V(0, 72, 0), radius: 17 });

      const cone = new T.Mesh(new T.CylinderGeometry(5.4, 34, 51, 64, 1, true), paint({
        transparent: true, depthWrite: false, side: T.DoubleSide, blending: T.AdditiveBlending, uniforms: this.shared,
        vertexShader: "varying vec3 vN, vV; varying float vY; void main() { vY = uv.y; vec4 m = modelViewMatrix * vec4(position, 1.0); vN = normalize(normalMatrix * normal); vV = normalize(-m.xyz); gl_Position = projectionMatrix * m; }",
        fragmentShader: "uniform vec3 uMain; varying vec3 vN, vV; varying float vY; void main() { float s = pow(abs(dot(normalize(vN), vV)), 2.6); gl_FragColor = vec4(uMain * s * (0.012 + 0.10 * pow(vY, 2.2)), 1.0); }",
      }));
      cone.position.y = 26;
      this.scene.add(cone);

      const pen = document.createElement("canvas").getContext("2d");
      pen.canvas.width = pen.canvas.height = 128;
      const soft = pen.createRadialGradient(64, 64, 2, 64, 64, 64);
      soft.addColorStop(0, "rgba(255,255,255,1)"); soft.addColorStop(0.4, "rgba(255,255,255,0.32)"); soft.addColorStop(1, "rgba(255,255,255,0)");
      pen.fillStyle = soft; pen.fillRect(0, 0, 128, 128);
      this.puff = new T.CanvasTexture(pen.canvas);
    }

    chip() {
      const nodes = this.data.array.nodes, count = nodes.length;
      const xs = nodes.map((n) => n.x), ys = nodes.map((n) => n.y);
      const mid = (v) => (Math.min(...v) + Math.max(...v)) / 2, cx = mid(xs), cy = mid(ys);
      const wide = Math.max(Math.max(...xs) - Math.min(...xs), Math.max(...ys) - Math.min(...ys), 1);
      const scale = 2 * (HALF - 3) / wide;
      this.spots = nodes.map((n) => V((n.x - cx) * scale, 0, (cy - n.y) * scale));
      this.gap = clamp(scale, 0.6, 9);
      const size = this.gap / 9;
      this.top = Math.max(this.data.array.maximum, 1e-9);
      this.levels = nodes.map((n) => clamp(n.v / this.top, 0, 1));

      const side = 2 * HALF + 8;
      const die = new T.Mesh(new T.BoxGeometry(side, 1.6, side),
        new T.MeshStandardMaterial({ color: BODY, metalness: 0.8, roughness: 0.36 }));
      die.position.y = -0.85;
      const rim = new T.LineSegments(new T.EdgesGeometry(die.geometry), new T.LineBasicMaterial({ color: EDGE }));
      rim.position.copy(die.position);
      this.scene.add(die, rim);

      const wires = [], gold = new T.MeshStandardMaterial({ color: GOLD, metalness: 1, roughness: 0.32, emissive: "#3A2606", emissiveIntensity: 0.7 });
      const flat = (x, z, w, d) => wires.push(new T.BoxGeometry(w, 0.05, d).translate(x, 0, z));
      this.spots.forEach((p, n) => {
        if (count > 300) return;
        const lane = ((n % 7) - 3) * 0.16 * size, edge = HALF + 2.4;
        if (Math.abs(p.x) > Math.abs(p.z)) {
          const s = Math.sign(p.x) || 1; flat((p.x + s * edge) / 2, p.z + lane + 0.5 * size, Math.abs(s * edge - p.x), 0.1 * size);
        } else {
          const s = Math.sign(p.z) || 1; flat(p.x + lane + 0.5 * size, (p.z + s * edge) / 2, 0.1 * size, Math.abs(s * edge - p.z));
        }
      });
      for (let k = -HALF; k <= HALF; k += 2) for (const s of [-1, 1]) { flat(k, s * (HALF + 2.8), 0.95, 1.3); flat(s * (HALF + 2.8), k, 1.3, 0.95); }
      this.scene.add(new T.Mesh(T.mergeGeometries(wires), gold));

      const make = (shape, material) => this.add(new T.InstancedMesh(shape, material, count));
      const discs = make(new T.CylinderGeometry(1.15 * size, 1.25 * size, 0.24, 28), gold);
      this.halos = make(new T.RingGeometry(1.3 * size, 1.75 * size, 40).rotateX(-Math.PI / 2), glow("#FFFFFF", 0.9, { side: T.DoubleSide }));
      const beam = new T.CylinderGeometry(0.16 * size, 0.34 * size, 1, 14, 1, true).translate(0, 0.5, 0);
      this.beams = make(beam, paint({
        transparent: true, depthWrite: false, side: T.DoubleSide, blending: T.AdditiveBlending, uniforms: this.shared,
        vertexShader: `${FLASH_GLSL} attribute float aN; varying float vY, vF, vD; varying vec3 vC;
          void main() { vY = uv.y; vF = flash(aN); vC = instanceColor; vec4 m = modelViewMatrix * instanceMatrix * vec4(position, 1.0); vD = -m.z; gl_Position = projectionMatrix * m; }`,
        fragmentShader: `${FOG_GLSL} uniform vec3 uMain; varying float vY, vF, vD; varying vec3 vC;
          void main() { clearNear(vD); vec3 c = vC * (0.10 + 0.42 * vY * vY) + mix(uMain, vec3(1.0), 0.45) * vF * (0.10 + 0.45 * vY * vY); gl_FragColor = vec4(c * (1.0 - fog(vD)), 1.0); }`,
      }));
      beam.setAttribute("aN", new T.InstancedBufferAttribute(Float32Array.from({ length: count }, (_, n) => n), 1));
      this.tips = make(new T.SphereGeometry(0.46 * size, 18, 14), paint({
        uniforms: this.shared,
        vertexShader: "varying vec3 vN, vV, vC; varying float vD; void main() { vC = instanceColor; vec4 m = modelViewMatrix * instanceMatrix * vec4(position, 1.0); vN = normalize(normalMatrix * normal); vV = normalize(-m.xyz); vD = -m.z; gl_Position = projectionMatrix * m; }",
        fragmentShader: `${FOG_GLSL} varying vec3 vN, vV, vC; varying float vD;
          void main() { clearNear(vD); float f = max(dot(normalize(vN), vV), 0.0); gl_FragColor = vec4(mix(vC * (0.3 + 0.75 * pow(f, 3.0) + 0.6 * pow(1.0 - f, 3.0)), uInk, fog(vD)), 1.0); }`,
      }));
      this.colors = this.levels.map((v) => new T.Color(LOW).lerp(new T.Color(MAIN), Math.min(1, v * 1.7)).lerp(new T.Color(PALE), clamp(2 * v - 1, 0, 1)));
      const o = new T.Object3D();
      this.ends = this.spots.map((p, n) => p.clone().setY(0.4 + TALL * this.levels[n]));
      this.spots.forEach((p, n) => {
        o.scale.setScalar(1); o.position.copy(p).setY(0.1); o.updateMatrix(); discs.setMatrixAt(n, o.matrix);
        o.position.y = 0.26; o.updateMatrix(); this.halos.setMatrixAt(n, o.matrix);
        o.position.y = 0.2; o.scale.set(1, this.ends[n].y - 0.2, 1); o.updateMatrix(); this.beams.setMatrixAt(n, o.matrix); this.beams.setColorAt(n, this.colors[n]);
        o.scale.setScalar(1); o.position.copy(this.ends[n]); o.updateMatrix(); this.tips.setMatrixAt(n, o.matrix);
        this.tips.setColorAt(n, this.colors[n]); this.halos.setColorAt(n, this.colors[n]);
        this.hits.push({ kind: "electrode", n, at: p, end: this.ends[n], radius: 1.3 * size });
      });
      const shine = new T.BufferGeometry();
      shine.setAttribute("position", new T.Float32BufferAttribute(this.ends.flatMap((p) => p.toArray()), 3));
      shine.setAttribute("aN", new T.Float32BufferAttribute(this.ends.map((_, n) => n), 1));
      shine.setAttribute("aC", new T.Float32BufferAttribute(this.colors.flatMap((c) => c.toArray()), 3));
      this.add(new T.Points(shine, paint({
        transparent: true, depthWrite: false, blending: T.AdditiveBlending, uniforms: this.shared,
        vertexShader: `${FLASH_GLSL} attribute float aN; attribute vec3 aC; varying vec3 vC; void main() { float f = flash(aN); vC = mix(aC, vec3(1.0), 0.5 * f) * (0.22 + 0.7 * f); vec4 m = modelViewMatrix * vec4(position, 1.0); gl_PointSize = min(110.0, ${(900 * Math.max(0.3, size)).toFixed(1)} * (1.0 + 1.2 * f) / -m.z); gl_Position = projectionMatrix * m; }`,
        fragmentShader: "varying vec3 vC; void main() { float a = max(0.0, 1.0 - length(gl_PointCoord - 0.5) * 2.0); gl_FragColor = vec4(vC * a * a * a, 1.0); }",
      })));
      this.numbers = new T.Group();
      if (count <= 128) nodes.forEach((n, i) => {
        const text = textSprite(n.id, PALE, 1.5 * Math.max(0.5, size));
        text.position.copy(this.ends[i]); text.position.y += 1.5 * Math.max(0.5, size); text.material.fog = true;
        this.numbers.add(text);
      });
      this.scene.add(this.numbers);
      this.replay = this.data.array.replay;
      this.playing = !!this.replay;
      if (this.replay) { this.now = this.replay.start; this.next = 0; }
    }

    nearest(p) {
      let best = -1, far = Infinity;
      this.spots.forEach((s, n) => { const d = (s.x - p.x) ** 2 + (s.z - p.z) ** 2; if (d < far) { far = d; best = n; } });
      return best;
    }

    culture() {
      if (!this.data.array.cells) return;
      const random = dice(11), cells = [], tries = 900, want = 150;
      for (let t = 0; t < tries && cells.length < want; t++) {
        const r = 0.75 + 1.5 * random() ** 2;
        const p = V((random() - 0.5) * 2 * (HALF + 1), 0.55 * r + 4.2 * random() ** 2.4, (random() - 0.5) * 2 * (HALF + 1));
        const room = cells.every((c) => c.p.distanceTo(p) > (c.r + r) * 1.7);
        const clear = this.gap < 4 || this.spots.every((s) => Math.hypot(s.x - p.x, s.z - p.z) > r + 0.8);
        if (room && clear) cells.push({ p, r, near: this.nearest(p) });
      }
      const palette = [MAIN, THIRD, PALE, SECOND, MAIN, SECOND].map((c) => new T.Color(c));
      cells.forEach((c) => { c.tint = palette[Math.floor(random() * palette.length)]; });
      this.cells = cells;
      const o = new T.Object3D();
      this.somas = [0, 1, 2].map((kind) => {
        const mine = cells.filter((_, n) => n % 3 === kind), shape = lump(random, 5);
        const mesh = this.add(new T.InstancedMesh(shape, tissue(this.shared, true), mine.length));
        const tints = [], nears = [];
        mine.forEach((c, n) => {
          o.position.copy(c.p); o.rotation.set(random() * 0.6, random() * 6.3, random() * 0.6); o.scale.setScalar(c.r); o.updateMatrix();
          mesh.setMatrixAt(n, o.matrix); tints.push(c.tint.r, c.tint.g, c.tint.b); nears.push(c.near, c.near, 0);
          this.hits.push({ kind: "cell", at: c.p, radius: c.r });
        });
        shape.setAttribute("aTint", new T.InstancedBufferAttribute(new Float32Array(tints), 3));
        shape.setAttribute("aNear", new T.InstancedBufferAttribute(new Float32Array(nears), 3));
        return mesh;
      });

      const parts = [];
      for (const c of cells) {
        const many = 4 + Math.floor(random() * 3), first = random() * 6.3;
        for (let n = 0; n < many; n++) {
          const a = first + n / many * 6.283 + (random() - 0.5) * 0.6, way = V(Math.cos(a), (random() - 0.35) * 0.5, Math.sin(a));
          const start = c.p.clone().addScaledVector(way, c.r * 0.72), curve = wander(random, start, way, 4 + 5.5 * random(), 0.75, 0.18);
          parts.push(branch(curve, 0, 1, 0.27 * c.r, 0.035, c.tint, [c.near, this.nearest(curve.getPoint(1))]));
          if (random() < 0.55) {
            const from = curve.getPoint(0.45 + 0.3 * random()), turn = way.clone().applyAxisAngle(V(0, 1, 0), (random() < 0.5 ? -1 : 1) * (0.5 + 0.6 * random()));
            const twig = wander(random, from, turn, 2 + 3 * random(), 0.8, 0.18);
            parts.push(branch(twig, 0, 1, 0.09 * c.r, 0.03, c.tint, [c.near, this.nearest(twig.getPoint(1))]));
          }
        }
        const others = cells.filter((x) => { const d = x.p.distanceTo(c.p); return d > 9 && d < 26; });
        if (others.length) {
          const to = others[Math.floor(random() * others.length)], m = c.p.clone().lerp(to.p, 0.5);
          m.add(V((random() - 0.5) * 7, 1.5 + 4.5 * random(), (random() - 0.5) * 7));
          parts.push(branch(new T.CatmullRomCurve3([c.p.clone(), m, to.p.clone()]), 0, 1, 0.12, 0.05, c.tint, [c.near, to.near]));
        }
      }
      this.net = this.add(new T.Mesh(T.mergeGeometries(parts), tissue(this.shared, false)));
      parts.forEach((p) => p.dispose());
    }

    particles() {
      const random = dice(3), many = 700, p = [], s = [];
      for (let n = 0; n < many; n++) { p.push(random() * 130, random() * 60, random() * 130); s.push(random()); }
      const g = new T.BufferGeometry();
      g.setAttribute("position", new T.Float32BufferAttribute(p, 3)); g.setAttribute("aS", new T.Float32BufferAttribute(s, 1));
      this.dust = this.add(new T.Points(g, paint({
        transparent: true, depthWrite: false, blending: T.AdditiveBlending, uniforms: this.shared,
        vertexShader: `attribute float aS; uniform float uTime; uniform vec3 uEye; varying float vA, vS;
          void main() {
            vec3 box = vec3(130.0, 60.0, 130.0);
            vec3 q = position + vec3(sin(uTime * 0.12 + aS * 40.0) * 2.0, uTime * (0.15 + 0.4 * aS), cos(uTime * 0.1 + aS * 70.0) * 2.0);
            q = mod(q - uEye + box * 0.5, box) - box * 0.5 + uEye;
            vec4 m = modelViewMatrix * vec4(q, 1.0);
            vS = aS; vA = smoothstep(62.0, 12.0, -m.z) * smoothstep(0.6, 5.0, -m.z) * smoothstep(-1.5, 1.0, q.y);
            gl_PointSize = min(9.0, (30.0 + 60.0 * aS * aS) / -m.z); gl_Position = projectionMatrix * m;
          }`,
        fragmentShader: `uniform vec3 uMain, uSecond; varying float vA, vS;
          void main() { float d = length(gl_PointCoord - 0.5) * 2.0; float a = smoothstep(1.0, 0.0, d);
            gl_FragColor = vec4(mix(uMain, uSecond * 1.6, step(0.7, vS)) * a * a * vA * 0.55, 1.0); }`,
      })));

      this.sparks = { n: 0, at: new Float32Array(500 * 3), born: new Float32Array(500).fill(-99) };
      const f = new T.BufferGeometry();
      f.setAttribute("position", new T.BufferAttribute(this.sparks.at, 3)); f.setAttribute("aB", new T.BufferAttribute(this.sparks.born, 1));
      this.sparks.mesh = this.add(new T.Points(f, paint({
        transparent: true, depthWrite: false, blending: T.AdditiveBlending, uniforms: this.shared,
        vertexShader: `attribute float aB; uniform float uTime; varying float vA;
          void main() { float t = (uTime - aB) / 1.1; vA = t > 1.0 ? 0.0 : 1.0 - t; vec3 q = position; q.y += 7.0 * t * (1.6 - 0.6 * t);
            vec4 m = modelViewMatrix * vec4(q, 1.0); gl_PointSize = t > 1.0 ? 0.0 : min(22.0, 190.0 * vA / -m.z); gl_Position = projectionMatrix * m; }`,
        fragmentShader: "varying float vA; void main() { float a = smoothstep(1.0, 0.0, length(gl_PointCoord - 0.5) * 2.0); gl_FragColor = vec4(vec3(0.75, 0.88, 1.0) * a * a * vA, 1.0); }",
      })));
    }

    character() {
      const g = this.flyer = new T.Group(), lean = this.lean = new T.Group(), nova = this.nova = window.NeuroPals.nova(), pixel = this.pixel = window.NeuroPals.pixel();
      nova.group.scale.setScalar(0.74); nova.group.rotation.y = Math.PI; nova.group.position.y = -0.4; lean.add(nova.group); g.add(lean);
      this.phase = 0; this.haste = 0; this.doll = nova.group;
      Promise.all([nova.ready, pixel.ready]).then(() => { this.arrived = true; this.grade(this.level); }, (error) => console.warn("NeuroScope: Nova and Pixel could not be loaded.", error));
      const halo = new T.Sprite(new T.SpriteMaterial({ map: this.puff, color: MAIN, transparent: true, opacity: 0.16, blending: T.AdditiveBlending, depthWrite: false }));
      halo.scale.setScalar(8); halo.position.z = 1; g.add(halo);
      pixel.group.scale.setScalar(0.7); this.scene.add(g, pixel.group);
      this.friend = { at: V(0, 15, 108), off: V(), yaw: 0, haste: 0, turn: 2.4, pace: 0, bank: 0, nose: 0 }; this.hits.push({ kind: "cat", at: this.friend.at, radius: 1.1 });

      this.trails = [0, 1].map(() => {
        const many = 40, w = new T.BufferGeometry(), index = [];
        w.setAttribute("position", new T.BufferAttribute(new Float32Array(many * 6), 3)); w.setAttribute("color", new T.BufferAttribute(new Float32Array(many * 6), 3));
        for (let i = 0; i < many - 1; i++) index.push(2 * i, 2 * i + 1, 2 * i + 2, 2 * i + 2, 2 * i + 1, 2 * i + 3);
        w.setIndex(index);
        return { at: Array.from({ length: many }, () => V(0, -50, 0)), mesh: this.add(new T.Mesh(w, new T.MeshBasicMaterial({ vertexColors: true, transparent: true, blending: T.AdditiveBlending, depthWrite: false, side: T.DoubleSide, fog: false }))) };
      });
    }

    company(dt, f, side, up) {
      const c = this.friend, intro = this.hud.open === "intro", says = this.hud.talking(), narrow = innerWidth < innerHeight, h = this.haste, want = V(), face = intro || says, wide = narrow ? 1.7 : 2.5;
      // Slower under the pointer, so that the cat is easy to click.
      const pace = face ? 0 : (this.calm ? 0.25 : 0.9 + 1.5 * h) * (this.hud.resting ? 0.15 : 1);
      c.pace += (pace - c.pace) * Math.min(1, dt * 3); c.turn += dt * c.pace;
      const a = c.turn, x = Math.cos(a), z = Math.sin(a);
      // The circle is tilted: high in front of her, low behind, so that it does not hide her.
      if (intro) want.copy(narrow ? V(2.1, 1.2, 1) : V(2.7, -1.1, 1.4));
      else if (says) want.addScaledVector(side, narrow ? -1.15 : -2.2).addScaledVector(up, 1.0).addScaledVector(f, -1.8);
      else want.addScaledVector(side, wide * x).addScaledVector(up, 0.25 + 1.3 * z + 0.25 * Math.sin(2 * a + 0.7)).addScaledVector(f, 1.9 * z + 0.3);
      want.y += 0.12 * Math.sin(this.time * 1.7 + 1);
      if (c.off.distanceTo(want) > 30 || !this.time) c.off.copy(want); else c.off.lerp(want, 1 - Math.exp(-dt * (face ? 4.5 : 7)));
      c.at.copy(this.flyer.position).add(c.off);
      // The way the cat flies: along the circle, and onwards with Nova.
      const way = V().addScaledVector(side, -wide * z * c.pace).addScaledVector(up, 1.3 * x * c.pace).addScaledVector(f, 1.9 * x * c.pace).addScaledVector(this.vel, 0.09), eye = this.camera.position;
      const yaw = face ? Math.atan2(eye.x - c.at.x, eye.z - c.at.z) : way.lengthSq() > 0.02 ? Math.atan2(way.x, way.z) : c.yaw;
      const turn = Math.atan2(Math.sin(yaw - c.yaw), Math.cos(yaw - c.yaw)) * Math.min(1, dt * 7), ease = Math.min(1, dt * 5);
      c.yaw += turn; c.bank += ((face ? 0 : clamp(-0.22 * turn / Math.max(dt, 1e-3), -0.55, 0.55)) - c.bank) * ease;
      c.nose += ((face ? 0 : clamp(-Math.atan2(way.y, Math.hypot(way.x, way.z)) * 0.7, -0.6, 0.6)) - c.nose) * ease;
      c.haste += ((face ? 0 : Math.max(h, 0.62)) - c.haste) * ease;
      this.pixel.group.position.copy(c.at); this.pixel.group.rotation.set(c.nose, c.yaw, c.bank, "YXZ");
      this.pixel.pose({ t: this.time, haste: c.haste, talk: this.hud.speaking(), happy: this.petted > this.time, wave: intro && this.time < 5 ? 1 : 0, sit: face && !(intro && this.time < 5) ? 0.8 : 0 });
    }

    flutter(dt, speed) {
      const fast = clamp(speed / 26, 0, 1), rush = clamp((speed - (this.was || 0)) / Math.max(dt, 1e-3) / 40, 0, 1); this.was = speed;
      this.haste += (fast - this.haste) * Math.min(1, dt * 3);
      this.effort = Math.max((this.effort || 0) * Math.exp(-dt * 1.2), rush);
      this.phase += dt * (this.calm ? 1.2 : 2.4 + 5.5 * this.effort);
      const wide = (this.calm ? 0.05 : 0.17 + 0.42 * this.effort) * (1 - 0.35 * this.haste), beat = Math.sin(this.phase) * wide;
      this.lean.rotation.x = -0.06 - 0.62 * this.haste;
      this.nova.pose({ t: this.time, haste: this.haste, beat: beat * 1.6, wave: this.hud.open === "intro" && this.time < 4 ? 1 : 0 });
    }

    stations() {
      const glass = new T.MeshStandardMaterial({ color: PALE, transparent: true, opacity: 0.12, metalness: 0.1, roughness: 0.04, side: T.DoubleSide, depthWrite: false, envMapIntensity: 3 });
      const rim = new T.MeshStandardMaterial({ color: PALE, metalness: 0.2, roughness: 0.08, transparent: true, opacity: 0.55, envMapIntensity: 3 });
      const base = new T.MeshStandardMaterial({ color: "#1B222D", metalness: 0.8, roughness: 0.38 });
      const builders = [this.neuron, this.needle, this.traces, this.spectrum, this.raster, this.web, this.twins, this.loopDiagram, this.arena, this.head, this.slides, this.pillars];
      this.places.slice(1).forEach((place, n) => {
        const g = new T.Group();
        g.position.copy(place.at); g.rotation.y = place.turn;
        const tint = [MAIN, SECOND, PALE][n % 3];
        const wall = new T.Mesh(new T.CylinderGeometry(11.6, 11.2, 2.4, 72, 1, true), glass); wall.position.y = 0.2;
        const lip = new T.Mesh(new T.TorusGeometry(11.6, 0.13, 10, 96).rotateX(Math.PI / 2), rim); lip.position.y = 1.4;
        const medium = new T.Mesh(new T.CircleGeometry(11.15, 72).rotateX(-Math.PI / 2), new T.MeshStandardMaterial({ color: BODY, metalness: 0.75, roughness: 0.25, emissive: tint, emissiveIntensity: 0.07, envMapIntensity: 0.45 }));
        medium.position.y = -0.35;
        const spin = new T.Mesh(new T.RingGeometry(12.6, 12.85, 90, 1, 0, 5.2).rotateX(-Math.PI / 2), glow(tint, 0.75, { side: T.DoubleSide }));
        spin.position.y = -1.2; g.add(wall, lip, medium, spin);
        const shine = new T.Sprite(new T.SpriteMaterial({ map: this.puff, color: tint, transparent: true, opacity: 0.07, blending: T.AdditiveBlending, depthWrite: false }));
        shine.position.y = 6; shine.scale.setScalar(34); g.add(shine);
        const foot = new T.Mesh(new T.CylinderGeometry(12.2, 13.4, 1.1, 8), base); foot.position.y = -1.1; g.add(foot);
        const thing = new T.Group();
        builders[n % builders.length].call(this, thing, tint);
        g.add(thing);
        this.scene.add(g);
        this.tick.push((t, dt) => { spin.rotation.y += dt * 0.25; });
        this.hits.push({ kind: "place", place, at: place.at.clone().setY(6), radius: 10.5 });
        const lane = new T.Mesh(new T.PlaneGeometry(1.1, RING - HALF - 17).rotateX(-Math.PI / 2), glow(tint, 0.2));
        const mid = (RING - 12 + HALF + 5) / 2;
        lane.position.set(Math.sin(place.turn) * mid, -1.5, Math.cos(place.turn) * mid); lane.rotation.y = place.turn;
        this.scene.add(lane);
      });
    }

    text(g, words, x, y, z, size = 1.1, color = PALE) {
      const sprite = textSprite(words, color, size, true); sprite.position.set(x, y, z); sprite.material.fog = true; g.add(sprite); return sprite;
    }

    arena(g) {
      const data = this.data.lesson, W = 17, H = 10.5, low = 2.6, BINS = 40;
      if (!data) return;
      const Y = (v) => low + (v + 1) / 2 * H, many = data.after[0].landed.length, flat = (color, more = {}) => new T.MeshBasicMaterial({ color, fog: false, ...more });
      const back = new T.Mesh(new T.PlaneGeometry(W + 1, H + 1), flat("#0B1626", { transparent: true, opacity: 0.96, side: T.DoubleSide })); back.position.set(0, low + H / 2, -0.3); g.add(back);
      const frame = new T.LineSegments(new T.EdgesGeometry(new T.BoxGeometry(W + 1, H + 1, 1.4)), new T.LineBasicMaterial({ color: MAIN, fog: false })); frame.position.set(0, low + H / 2, 0); g.add(frame);
      const block = (w, h, x, y, color) => { const m = new T.Mesh(new T.BoxGeometry(w, h, 0.8), flat(color)); m.position.set(x, y, 0); g.add(m); return m; };
      block(0.35, 3.9, -4.4, low + H - 1.95, "#5D6B7E"); block(0.35, 1.1, -4.4, low + H / 2, "#5D6B7E"); block(0.35, 3.9, -4.4, low + 1.95, "#5D6B7E"); block(0.16, H, 0.6, low + H / 2, PALE);
      // One mesh for all dots and one for all bars, so that the world stays fast.
      const dots = new T.InstancedMesh(new T.SphereGeometry(0.2, 10, 8), flat("#FFFFFF"), many), bars = new T.InstancedMesh(new T.PlaneGeometry(1, H / BINS * 0.85), flat("#FFFFFF"), 2 * BINS); dots.frustumCulled = bars.frustumCulled = false; g.add(dots, bars);
      const main = new T.Color(MAIN), amber = new T.Color(AMBER); for (let n = 0; n < 2 * BINS; n++) bars.setColorAt(n, n < BINS ? main : amber);
      const signs = { before: this.text(g, "before the lesson", 0, 15.3, 0, 1.3), after: this.text(g, "after the lesson", 0, 15.3, 0, 1.3) };
      const watch = [this.text(g, "nobody watches the path", -3.6, 14.0, 0, 0.7), this.text(g, "the path is watched", -3.6, 14.0, 0, 0.7)];
      const o = new T.Object3D(), counts = new Float32Array(2 * BINS); let shown = "before", at = 0, trial = -1, landed = 0, blink = 0;
      this.tick.push((t, dt) => {
        const trials = data[shown]; at += dt * 0.9; blink *= Math.exp(-dt * 3);
        if (at >= trials.length) { at = 0; trial = -1; counts.fill(0); shown = shown === "before" ? "after" : "before"; return; }
        const n = Math.floor(at), now = trials[n], here = Math.min(many, Math.floor((at - n) * (many + 3)));
        if (n !== trial) { trial = n; landed = 0; }
        if (here !== landed || !here) {
          for (; landed < here; landed++) counts[now.watched * BINS + Math.min(BINS - 1, Math.floor((now.landed[landed] + 1) / 2 * BINS))]++;
          for (let k = 0; k < many; k++) { o.position.set(0.6, Y(now.landed[k]), 0.5); o.scale.setScalar(k < here ? 1 : 0.0001); o.updateMatrix(); dots.setMatrixAt(k, o.matrix); }
          const top = Math.max(6, ...counts);
          for (let k = 0; k < 2 * BINS; k++) { const long = Math.max(0.0001, counts[k] / top * 3.4); o.position.set((k < BINS ? 1.1 : 4.9) + long / 2, Y(((k % BINS) + 0.5) / BINS * 2 - 1), 0.1); o.scale.set(long, 1, 1); o.updateMatrix(); bars.setMatrixAt(k, o.matrix); }
          dots.instanceMatrix.needsUpdate = bars.instanceMatrix.needsUpdate = true;
          if (here === many && blink < 0.02) { blink = 1; frame.material.color.set(now.outcome > 0 ? "#FFFFFF" : AMBER); }
        }
        if (blink < 0.05) frame.material.color.set(MAIN);
        watch[0].visible = !now.watched; watch[1].visible = !!now.watched;
        signs.before.visible = shown === "before"; signs.after.visible = shown === "after";
      });
    }

    neuron(g) {
      const random = dice(23), tint = new T.Color(MAIN).multiplyScalar(2.6), parts = [], c = V(-1.5, 9.2, 0);
      for (let n = 0; n < 9; n++) {
        const a = 0.55 + n / 9 * 5.2, way = V(Math.sin(a + 1.6) , Math.cos(a + 1.6), (random() - 0.5) * 1.2), start = c.clone().addScaledVector(way, 1.2);
        const curve = wander(random, start, way, 5 + 2 * random(), 0.5, 1.5);
        parts.push(branch(curve, 0, 1, 0.5, 0.05, tint, [-1, -1]));
        for (let k = 0; k < 3; k++) {
          const twig = wander(random, curve.getPoint(0.35 + 0.2 * k), way.clone().add(V(random() - 0.5, random() - 0.5, random() - 0.5).multiplyScalar(1.6)), 2 + 1.6 * random(), 0.6, 1.2);
          parts.push(branch(twig, 0, 1, 0.13, 0.03, tint, [-1, -1]));
        }
      }
      const axon = new T.CatmullRomCurve3([c.clone(), V(1.5, 7.8, 0.4), V(4.5, 6.2, 0.8), V(8, 5.6, 0), V(11, 3.4, 0.6)]);
      parts.push(branch(axon, 0, 1, 0.42, 0.16, new T.Color(PALE).multiplyScalar(1.6), [-1, -1]));
      const net = new T.Mesh(T.mergeGeometries(parts), tissue(this.shared, false));
      const body = lump(random, 5), many = body.attributes.position.count;
      body.scale(1.75, 1.75, 1.75).translate(c.x, c.y, c.z);
      body.setAttribute("aTint", new T.Float32BufferAttribute(Array.from({ length: many }, () => [tint.r, tint.g, tint.b]).flat(), 3));
      body.setAttribute("aNear", new T.Float32BufferAttribute(new Float32Array(many * 3).fill(-1), 3));
      const sleeves = [0.42, 0.58, 0.74, 0.9].map((t) => {
        const s = new T.Mesh(new T.CapsuleGeometry(0.42, 0.95, 6, 16), new T.MeshStandardMaterial({ color: "#DDE8F8", roughness: 0.3, metalness: 0.1, transparent: true, opacity: 0.55 }));
        s.position.copy(axon.getPointAt(t)); s.quaternion.setFromUnitVectors(V(0, 1, 0), axon.getTangentAt(t)); return s;
      });
      g.add(net, new T.Mesh(body, tissue(this.shared, false)), ...sleeves);
      this.text(g, "branches listen", -9.5, 13, 0); this.text(g, "cell body", -1.5, 5.4, 3); this.text(g, "arm passes pulses on", 9.5, 7.4, 1);
    }

    needle(g) {
      const steel = new T.MeshStandardMaterial({ color: "#AEBBCB", metalness: 0.95, roughness: 0.18 });
      const gold = new T.MeshStandardMaterial({ color: GOLD, metalness: 1, roughness: 0.25, emissive: "#5A3C08", emissiveIntensity: 0.8 });
      const shape = new T.Shape(); shape.moveTo(-0.75, 12); shape.lineTo(0.75, 12); shape.lineTo(0.6, 1.6); shape.lineTo(0, 0); shape.lineTo(-0.6, 1.6);
      const all = new T.Group(), pads = [];
      for (const x of [-3, -1, 1, 3]) {
        const shank = new T.Mesh(new T.ExtrudeGeometry(shape, { depth: 0.18, bevelEnabled: false }), steel); shank.position.x = x; all.add(shank);
        for (let y = 1.8; y < 9; y += 1.2) pads.push(new T.BoxGeometry(0.5, 0.5, 0.1).translate(x, y, 0.23));
      }
      const head = new T.Mesh(new T.BoxGeometry(9, 2.6, 0.8), new T.MeshStandardMaterial({ color: "#1B2636", metalness: 0.5, roughness: 0.4 })); head.position.set(0, 13.2, 0.1);
      all.add(head, new T.Mesh(T.mergeGeometries(pads), gold)); all.position.y = 1.4; g.add(all);
      this.tick.push((t) => { all.position.y = 1.7 + 0.5 * Math.sin(t * 0.7); all.rotation.y = 0.35 * Math.sin(t * 0.3); });
    }

    traces(g) {
      const { values, channels } = this.data.traces;
      values.forEach((row, n) => {
        const y = 14.4 - n * (12.6 / Math.max(1, values.length - 1)), z = -2.6 + n * 0.55;
        const mesh = new T.Mesh(band(row.map((v, i) => [-9 + 18 * i / (row.length - 1), v * 1.25]), 0.12),
          new T.MeshBasicMaterial({ color: new T.Color(MAIN).lerp(new T.Color(PALE), n / 8), side: T.DoubleSide }));
        mesh.position.set(0, y, z); g.add(mesh);
        this.text(g, channels[n], -10, y, z, 0.95);
      });
    }

    spectrum(g) {
      const { frequencies, open, closed } = this.data.study;
      const all = [...open, ...closed], low = Math.min(...all), high = Math.max(...all);
      const X = (f) => -9.5 + 19 * (f - frequencies[0]) / (frequencies[frequencies.length - 1] - frequencies[0]);
      const Y = (v) => 1.2 + 11.5 * (v - low) / (high - low);
      [[open, MAIN, -1.4], [closed, AMBER, 1.4]].forEach(([row, color, z]) => {
        const points = row.map((v, i) => [X(frequencies[i]), Y(v)]), p = [], c = [], index = [], tint = new T.Color(color);
        points.forEach(([x, y], i) => { p.push(x, y, 0, x, 0, 0); c.push(tint.r * 0.42, tint.g * 0.42, tint.b * 0.42, 0, 0, 0); if (i) index.push(2 * i - 2, 2 * i - 1, 2 * i, 2 * i, 2 * i - 1, 2 * i + 1); });
        const curtain = new T.BufferGeometry();
        curtain.setAttribute("position", new T.Float32BufferAttribute(p, 3)); curtain.setAttribute("color", new T.Float32BufferAttribute(c, 3)); curtain.setIndex(index);
        const veil = new T.Mesh(curtain, glow("#FFFFFF", 0.8, { vertexColors: true, side: T.DoubleSide })), edge = new T.Mesh(band(points, 0.17), new T.MeshBasicMaterial({ color, side: T.DoubleSide }));
        veil.position.z = edge.position.z = z; g.add(veil, edge);
      });
      for (const f of [10, 20, 30, 40]) this.text(g, f + " Hz", X(f), 0.3, 3.4, 0.9);
      this.text(g, "eyes closed", X(17), 13.6, 1.4, 1.1, "#FFD9A0"); this.text(g, "eyes open", X(25), 9.8, -1.4, 1.1, PALE);
    }

    raster(g) {
      const replay = this.data.array.replay, count = this.data.array.nodes.length;
      const at = (part) => { const a = (part - 0.5) * 2.3; return [Math.sin(a) * 9.6, 4 - Math.cos(a) * 9.6, -a]; };
      const back = new T.Mesh(new T.CylinderGeometry(9.75, 9.75, 13.4, 60, 1, true, Math.PI - 1.2, 2.4), new T.MeshBasicMaterial({ color: BODY, transparent: true, opacity: 0.45, side: T.DoubleSide, depthWrite: false }));
      back.position.set(0, 7.8, 4); g.add(back);
      if (!replay) { this.text(g, "no spikes in this recording", 0, 8, 0, 1.1); return; }
      const span = replay.end - replay.start || 1, spikes = replay.spikes.slice(0, 9000);
      const mesh = new T.InstancedMesh(new T.BoxGeometry(0.07, Math.max(0.05, 11 / count), 0.05), new T.MeshBasicMaterial({ color: PALE }), spikes.length), o = new T.Object3D();
      spikes.forEach(([t, n], k) => {
        const [x, z, a] = at((t - replay.start) / span); o.position.set(x, 1.8 + 12 * (n + 0.5) / count, z); o.rotation.y = a; o.updateMatrix(); mesh.setMatrixAt(k, o.matrix);
      });
      mesh.frustumCulled = false; g.add(mesh);
      const hand = new T.Mesh(new T.BoxGeometry(0.09, 13.2, 0.09), new T.MeshBasicMaterial({ color: AMBER })); g.add(hand);
      this.tick.push(() => { const [x, z] = at((this.now - replay.start) / span); hand.position.set(x, 7.8, z); });
    }

    web(g) {
      const data = this.data.network;
      if (!data) { this.text(g, "no links in this recording", 0, 8, 0, 1.1); return; }
      const all = new T.Group(), far = Math.max(1e-6, ...data.nodes.map((n) => Math.hypot(n.x, n.y, n.z)));
      const spots = data.nodes.map((n) => V(n.x, n.z, -n.y).multiplyScalar(8.2 / far));
      const p = [], c = [], red = new T.Color(RED), blue = new T.Color(BLUE);
      for (const [a, b, level, sign] of data.links) {
        p.push(...spots[a].toArray(), ...spots[b].toArray()); const k = 0.22 + 0.17 * level, tint = sign > 0 ? red : blue;
        for (let n = 0; n < 2; n++) c.push(tint.r * k, tint.g * k, tint.b * k);
      }
      const lines = new T.BufferGeometry(); lines.setAttribute("position", new T.Float32BufferAttribute(p, 3)); lines.setAttribute("color", new T.Float32BufferAttribute(c, 3));
      all.add(new T.LineSegments(lines, new T.LineBasicMaterial({ vertexColors: true, transparent: true, blending: T.AdditiveBlending, depthWrite: false })));
      const balls = new T.InstancedMesh(new T.SphereGeometry(1, 18, 14), new T.MeshStandardMaterial({ roughness: 0.25, metalness: 0.1, emissive: LOW, emissiveIntensity: 0.6 }), spots.length), o = new T.Object3D();
      spots.forEach((s, n) => { const v = data.nodes[n].v / data.maximum; o.position.copy(s); o.scale.setScalar(0.18 + 0.42 * Math.sqrt(Math.max(0, v))); o.updateMatrix(); balls.setMatrixAt(n, o.matrix); balls.setColorAt(n, new T.Color(MAIN).lerp(new T.Color("#FFFFFF"), v)); });
      all.add(balls); all.position.y = 9.6; g.add(all);
      this.tick.push((t, dt) => { if (!this.calm) all.rotation.y += dt * 0.12; });
    }

    twins(g) {
      const gold = new T.MeshStandardMaterial({ color: GOLD, metalness: 1, roughness: 0.3, emissive: "#3A2606", emissiveIntensity: 0.8 });
      [-1, 1].forEach((s) => {
        const chip = new T.Group(), pads = [];
        chip.add(new T.Mesh(new T.BoxGeometry(8, 0.5, 8), new T.MeshStandardMaterial({ color: "#18222F", metalness: 0.6, roughness: 0.35 })));
        for (let x = 0; x < 4; x++) for (let y = 0; y < 4; y++) pads.push(new T.CylinderGeometry(0.5, 0.5, 0.14, 20).translate(-2.7 + 1.8 * x, 0.32, -2.7 + 1.8 * y));
        chip.add(new T.Mesh(T.mergeGeometries(pads), gold));
        chip.position.set(s * 5.2, 7, 0); chip.rotation.set(0.85, 0, s * -0.12); g.add(chip);
        this.text(g, s < 0 ? "A" : "B", s * 5.2, 12.6, 0, 1.5);
        this.tick.push((t) => { chip.position.y = 7 + 0.4 * Math.sin(t * 0.8 + s); });
      });
    }

    loopDiagram(g) {
      const make = (x, color, words) => {
        const disc = new T.Mesh(new T.CylinderGeometry(1.9, 2.1, 0.6, 40), new T.MeshStandardMaterial({ color: GOLD, metalness: 1, roughness: 0.3 }));
        const ring = new T.Mesh(new T.TorusGeometry(2.6, 0.1, 10, 60).rotateX(Math.PI / 2), new T.MeshBasicMaterial({ color }));
        disc.position.set(x, 3, 0); ring.position.set(x, 3.2, 0); g.add(disc, ring); this.text(g, words, x, 1.2, 3); return ring;
      };
      const first = make(-6, MARK, "trigger"), second = make(6, AMBER, "stimulated");
      const over = new T.CatmullRomCurve3([V(-6, 3.4, 0), V(-3.6, 9.6, 0), V(0, 11.6, 0), V(3.6, 9.6, 0), V(6, 3.4, 0)]);
      g.add(new T.Mesh(new T.TubeGeometry(over, 60, 0.09, 8), glow(AMBER, 0.55)));
      const box = new T.Mesh(new T.OctahedronGeometry(1.5), new T.MeshStandardMaterial({ color: "#2A3646", metalness: 0.6, roughness: 0.2, emissive: AMBER, emissiveIntensity: 0.25 })); box.position.set(0, 11.6, 0); g.add(box);
      this.text(g, "rule", 0, 14.4, 0);
      const spark = new T.Mesh(new T.SphereGeometry(0.42, 18, 14), new T.MeshBasicMaterial({ color: "#FFE0B0" })); g.add(spark);
      this.tick.push((t) => {
        const s = (t * 0.42) % 1.5; spark.visible = s < 1; spark.position.copy(over.getPointAt(Math.min(1, s))); box.rotation.y = t * 0.6;
        first.scale.setScalar(1 + 0.35 * Math.max(0, 1 - s * 6)); second.scale.setScalar(1 + 0.45 * Math.max(0, 1 - Math.abs(s - 1.08) * 5));
      });
    }

    head(g) {
      const { nodes, maximum } = this.data.study, all = new T.Group(), R = 4.7, p = [];
      const at = (tilt, turn, r = R) => V(Math.sin(tilt) * Math.cos(turn), Math.cos(tilt), -Math.sin(tilt) * Math.sin(turn)).multiplyScalar(r);
      const line = (a, b) => p.push(...a.toArray(), ...b.toArray());
      for (let k = 1; k <= 8; k++) for (let n = 0; n < 60; n++) line(at(k * 0.22, n * Math.PI / 30), at(k * 0.22, (n + 1) * Math.PI / 30));
      for (let k = 0; k < 20; k++) for (let n = 0; n < 16; n++) line(at(n * 0.11, k * Math.PI / 10), at((n + 1) * 0.11, k * Math.PI / 10));
      for (const s of [-0.13, 0.13]) line(at(1.5, Math.PI / 2 + s), V(0, -0.1, -R * 1.2));
      const grid = new T.BufferGeometry(); grid.setAttribute("position", new T.Float32BufferAttribute(p, 3));
      all.add(new T.LineSegments(grid, new T.LineBasicMaterial({ color: EDGE, transparent: true, opacity: 0.5 })), new T.Mesh(new T.SphereGeometry(R * 0.98, 40, 28), new T.MeshBasicMaterial({ color: INK })));
      const stems = new T.InstancedMesh(new T.CylinderGeometry(0.075, 0.075, 1, 8).translate(0, 0.5, 0), new T.MeshBasicMaterial(), nodes.length), caps = new T.InstancedMesh(new T.SphereGeometry(0.21, 14, 10), new T.MeshBasicMaterial(), nodes.length), o = new T.Object3D();
      nodes.forEach((n, i) => {
        const out = at(Math.hypot(n.x, n.y) * 1.45, Math.atan2(n.y, n.x), 1), v = Math.max(0, n.v / maximum), color = new T.Color(LOW).lerp(new T.Color(MAIN), Math.min(1, v * 1.4)).lerp(new T.Color("#FFFFFF"), Math.max(0, v * 1.6 - 0.8));
        o.quaternion.setFromUnitVectors(V(0, 1, 0), out); o.position.copy(out).multiplyScalar(R); o.scale.set(1, 0.1 + 4.2 * v, 1); o.updateMatrix(); stems.setMatrixAt(i, o.matrix); stems.setColorAt(i, color);
        o.position.copy(out).multiplyScalar(R + 0.1 + 4.2 * v); o.scale.setScalar(1); o.updateMatrix(); caps.setMatrixAt(i, o.matrix); caps.setColorAt(i, color);
        if (n.mark) { const ring = new T.Mesh(new T.TorusGeometry(0.55, 0.06, 8, 32).rotateX(Math.PI / 2), new T.MeshBasicMaterial({ color: MARK })); ring.quaternion.copy(o.quaternion); ring.position.copy(out).multiplyScalar(R + 0.06); all.add(ring); }
      });
      all.add(stems, caps); all.position.y = 8.4; all.rotation.y = 0.35; g.add(all);
      this.tick.push((t) => { if (!this.calm) all.rotation.y = 0.75 * Math.sin(t * 0.16); });
    }

    slides(g) {
      const all = new T.Group();
      for (let n = 0; n < 7; n++) {
        const tint = [MAIN, SECOND, PALE][n % 3];
        const slide = new T.Mesh(new T.BoxGeometry(8.6, 0.16, 5), new T.MeshStandardMaterial({ color: tint, transparent: true, opacity: 0.3, roughness: 0.05, metalness: 0.1, emissive: tint, emissiveIntensity: 0.3, envMapIntensity: 3 }));
        slide.add(new T.LineSegments(new T.EdgesGeometry(slide.geometry), new T.LineBasicMaterial({ color: tint })));
        slide.position.y = 2.2 + n * 1.75; slide.rotation.y = n * 0.2; all.add(slide);
      }
      g.add(all); this.tick.push((t, dt) => { if (!this.calm) all.rotation.y += dt * 0.15; });
    }

    pillars(g) {
      const random = dice(8);
      for (let n = 0; n < 13; n++) {
        const a = n / 13 * 6.283, r = n % 2 ? 6.6 : 3.4, h = 6 + 9 * random(), tint = [PALE, MAIN, SECOND][n % 3];
        const pillar = new T.Mesh(new T.CylinderGeometry(0.95, 0.95, h, 6), new T.MeshStandardMaterial({ color: tint, transparent: true, opacity: 0.26, roughness: 0.05, metalness: 0.1, emissive: tint, emissiveIntensity: 0.22, envMapIntensity: 3 }));
        pillar.add(new T.LineSegments(new T.EdgesGeometry(pillar.geometry), new T.LineBasicMaterial({ color: tint, transparent: true, opacity: 0.7 })));
        pillar.position.set(Math.cos(a) * r, h / 2, Math.sin(a) * r); g.add(pillar);
      }
    }

    connect() {
      const on = (target, name, run, more) => target.addEventListener(name, run, { signal: this.stopped.signal, ...more });
      const typing = (e) => e.target.closest?.("input, .panel, button") && !["Escape"].includes(e.code);
      const moves = ["KeyW", "KeyA", "KeyS", "KeyD", "KeyQ", "KeyZ", "Space", "KeyX", "ShiftLeft", "ShiftRight", "ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight"];
      on(window, "keydown", (e) => {
        if (e.ctrlKey || e.metaKey || e.altKey) return;
        if (e.code === "Escape") { this.hud.escape(); return; }
        if (typing(e) || this.hud.busy()) return;
        if (moves.includes(e.code)) { this.keys.add(e.code); this.route = null; this.hud.moved(); this.hud.tip(null); e.preventDefault(); }
        else if (e.code === "KeyE" || e.code === "Enter") { const p = this.close(); if (p) this.enter(p); }
        else if (e.code === "KeyM") this.hud.map();
        else if (e.code === "KeyH") this.hud.book();
        else if (e.code === "KeyC") this.hud.ask();
        else if (e.code === "KeyT") this.hud.tour(0);
      });
      on(window, "keyup", (e) => this.keys.delete(e.code));
      on(window, "blur", () => this.keys.clear());
      let from = null;
      on(this.canvas, "pointerdown", (e) => { window.focus(); document.activeElement?.blur?.(); from = { x: e.clientX, y: e.clientY, id: e.pointerId, moved: 0 }; this.canvas.setPointerCapture(e.pointerId); });
      on(this.canvas, "pointermove", (e) => {
        if (!from || e.pointerId !== from.id) { this.hover(e); return; }
        const dx = e.clientX - from.x, dy = e.clientY - from.y;
        from.moved += Math.abs(dx) + Math.abs(dy); from.x = e.clientX; from.y = e.clientY;
        if (from.moved > 5) { this.route = null; this.yaw -= dx * 0.0042; this.pitch = clamp(this.pitch - dy * 0.0036, -1.25, 1.1); this.canvas.style.cursor = "grabbing"; }
      });
      const up = (e) => { if (from && e.type === "pointerup" && from.moved <= 5) this.pick(e); from = null; this.canvas.style.cursor = "grab"; };
      on(this.canvas, "pointerup", up); on(this.canvas, "pointercancel", up);
      on(this.canvas, "wheel", (e) => { e.preventDefault(); this.route = null; this.vel.addScaledVector(this.forward(), -Math.sign(e.deltaY) * 9); }, { passive: false });
      on(this.canvas, "webglcontextlost", () => this.send("no-webgl"));
      on(document, "visibilitychange", () => { this.clock = performance.now(); this.keys.clear(); });
    }

    forward() { return V(-Math.sin(this.yaw) * Math.cos(this.pitch), Math.sin(this.pitch), -Math.cos(this.yaw) * Math.cos(this.pitch)); }

    aim(from, to) {
      const d = to.clone().sub(from);
      return [Math.atan2(-d.x, -d.z), Math.atan2(d.y, Math.hypot(d.x, d.z))];
    }

    arrive(place) {
      this.pos.copy(place.stand); [this.yaw, this.pitch] = this.aim(place.stand, place.look);
      this.vel.set(0, 0, 0); this.route = null; this.fresh = true;
    }

    fly(place, then) {
      this.hud.tip(null);
      this.hud.moved();
      if (this.calm) { this.arrive(place); then?.(); return; }
      const start = this.pos.clone(), end = place.stand, far = start.distanceTo(end), middle = start.clone().lerp(end, 0.5);
      const across = Math.hypot(middle.x, middle.z) < 52;
      middle.y = Math.max(middle.y, across ? 27 : 15);
      if (across && Math.hypot(middle.x, middle.z) < 20) middle.x += 20;   // round the microscope
      const [yaw, pitch] = this.aim(end, place.look);
      const turn = Math.atan2(Math.sin(yaw - this.yaw), Math.cos(yaw - this.yaw));
      this.route = { curve: new T.CatmullRomCurve3([start, middle, end]), t: 0, time: clamp(far / 26, 1.6, 5.5), yaw: this.yaw, turn, pitch: this.pitch, to: pitch, then };
    }

    close() {
      let best = null, far = 27;
      for (const p of this.places) {
        const d = p.center ? Math.max(0, Math.max(Math.abs(this.pos.x), Math.abs(this.pos.z)) - HALF + 4) + Math.max(0, this.pos.y - 30) : Math.hypot(this.pos.x - p.at.x, this.pos.z - p.at.z);
        if (d < far) { far = d; best = p; }
      }
      return best;
    }

    ray(e) {
      const at = new T.Vector2(e.clientX / innerWidth * 2 - 1, 1 - e.clientY / innerHeight * 2), ray = new T.Raycaster();
      ray.setFromCamera(at, this.camera);
      let best = null, depth = Infinity;
      const spot = V(), foot = V();
      for (const hit of this.hits) {
        const reach = hit.end ? Math.sqrt(ray.ray.distanceSqToSegment(hit.at, hit.end, spot, foot)) : Math.sqrt(ray.ray.distanceSqToPoint(hit.at));
        const d = (hit.end ? foot : hit.at).distanceTo(this.camera.position);
        if (!hit.end) spot.copy(hit.at);
        if (reach < hit.radius && d < depth && spot.sub(this.camera.position).dot(ray.ray.direction) > 0) { depth = d; best = hit; }
      }
      return best && depth < 170 ? best : null;
    }

    hover(e) {
      if (e.pointerType === "touch") return;
      const hit = this.ray(e); this.canvas.style.cursor = hit ? "pointer" : "grab";
      const tip = hit && { place: () => hit.place.name, cat: () => null, cell: () => "Drawn cell", scope: () => "Microscope",
        electrode: () => { const n = this.data.array.nodes[hit.n]; return `Electrode ${n.id}: ${short(n.v)}`; } }[hit.kind]();
      this.hud.tip(tip, e); this.hud.near(hit?.kind === "cat");
    }

    pick(e) {
      const hit = this.ray(e);
      if (!hit) { this.hud.card(null); return; }
      if (hit.kind === "place") this.fly(hit.place, () => this.hud.place(hit.place));
      else if (hit.kind === "cat") { this.petted = this.time + 1.2; this.hud.ask(); }
      else if (hit.kind === "electrode") this.hud.electrode(hit.n);
      else this.hud.drawing(hit.kind);
    }

    enter(place) {
      this.found.add(place.title); sessionStorage.setItem("ns-found", JSON.stringify([...this.found]));
      this.hud.leave(place);
      const go = () => this.send({ go: place.title, id: Date.now() });
      if (this.calm) go(); else { this.dive = 0; setTimeout(go, 650); }
    }

    steer(dt) {
      const k = this.keys, has = (...c) => c.some((x) => k.has(x));
      if (this.route) {
        const r = this.route; r.t = Math.min(1, r.t + dt / r.time);
        const s = r.t * r.t * (3 - 2 * r.t), was = this.pos.clone();
        r.curve.getPoint(s, this.pos); this.yaw = r.yaw + r.turn * s; this.pitch = r.pitch + (r.to - r.pitch) * s;
        this.vel.copy(this.pos).sub(was).divideScalar(Math.max(dt, 1e-3)); this.bank += (clamp(r.turn * 0.35, -0.5, 0.5) * Math.sin(Math.PI * s) - this.bank) * Math.min(1, dt * 5);
        if (r.t >= 1) { this.route = null; this.vel.set(0, 0, 0); r.then?.(); }
        return;
      }
      const ahead = (has("KeyW", "ArrowUp") ? 1 : 0) - (has("KeyS", "ArrowDown") ? 1 : 0) - this.stick.y;
      const side = (has("KeyD") ? 1 : 0) - (has("KeyA") ? 1 : 0);
      const turn = (has("ArrowRight") ? 1 : 0) - (has("ArrowLeft") ? 1 : 0) + this.stick.x;
      const rise = (has("Space", "KeyQ") ? 1 : 0) - (has("KeyX", "KeyZ") ? 1 : 0) + this.lift;
      this.yaw -= turn * dt * 1.5;
      const push = has("ShiftLeft", "ShiftRight") ? 95 : 44, f = this.forward();
      this.vel.addScaledVector(f, ahead * push * dt).addScaledVector(V(Math.cos(this.yaw), 0, -Math.sin(this.yaw)), side * push * 0.8 * dt);
      this.vel.y += rise * push * 0.6 * dt;
      this.vel.multiplyScalar(Math.exp(-dt * 1.75));
      this.pos.addScaledVector(this.vel, dt);
      this.bank += (clamp(-(side * 0.42 + turn * 0.4), -0.6, 0.6) - this.bank) * Math.min(1, dt * 4);
      // Stay inside the world, above the chip and out of the microscope.
      const r = Math.hypot(this.pos.x, this.pos.z), edge = 124;
      if (r > edge) { this.pos.x *= edge / r; this.pos.z *= edge / r; }
      const floor = Math.max(Math.abs(this.pos.x), Math.abs(this.pos.z)) < HALF + 5 ? 3.2 : 2;
      if (this.pos.y < floor) { this.pos.y = floor; this.vel.y = Math.max(0, this.vel.y); }
      if (this.pos.y > 62) { this.pos.y = 62; this.vel.y = Math.min(0, this.vel.y); }
      if (this.pos.y > 47 && r < 18) { this.pos.y = 47; this.vel.y = Math.min(0, this.vel.y); }
    }

    listen(dt) {
      for (let n = 0; n < this.flash.length; n++) this.flash[n] *= Math.exp(-dt * 6.5);
      const replay = this.replay;
      if (replay && this.playing) {
        this.now += dt;
        if (this.now > replay.end) { this.now = replay.start; this.next = 0; }
        for (; this.next < replay.spikes.length && replay.spikes[this.next][0] <= this.now; this.next++) {
          const n = replay.spikes[this.next][1], s = this.sparks, k = s.n++ % 500;
          this.flash[n] = 1; s.at.set(this.ends[n].toArray(), k * 3); s.born[k] = this.time; s.dirty = true;
          this.hud.sound?.spike(this.spots[n]);
        }
        if (this.sparks.dirty) { this.sparks.dirty = false; this.sparks.mesh.geometry.attributes.position.needsUpdate = true; this.sparks.mesh.geometry.attributes.aB.needsUpdate = true; }
      }
      this.flashMap.needsUpdate = true;
      const c = new T.Color(), white = new T.Color("#F4F9FF");
      this.colors.forEach((base, n) => {
        const f = this.flash[n];
        this.tips.setColorAt(n, c.copy(base).lerp(white, f).multiplyScalar(0.62 + 0.75 * f));
        this.halos.setColorAt(n, c.copy(base).multiplyScalar(0.16).lerp(white, 0.42 * f));
      });
      this.tips.instanceColor.needsUpdate = this.halos.instanceColor.needsUpdate = true;
    }

    fit() {
      const w = innerWidth, h = innerHeight;
      if (w === this.wide && h === this.high) return w > 1 && h > 1;
      this.wide = w; this.high = h;
      const ratio = Math.min(devicePixelRatio || 1, SHARP[this.level]);
      this.renderer.setPixelRatio(ratio); this.renderer.setSize(w, h, false);
      this.camera.aspect = w / Math.max(1, h); this.camera.updateProjectionMatrix();
      return w > 1 && h > 1;
    }

    grade(level) {
      this.level = level; this.wide = 0; this.slow = []; this.spent = 0;
      this.dust.geometry.setDrawRange(0, level < 3 ? 700 : 250); this.pixel?.soft([1, 1, 0.5, 0.34, 0.34][level]);
    }

    // Uses less detail when the computer cannot keep up.
    pace(ms) {
      if (this.quality !== "auto" || this.hud.busy()) return;
      this.slow.push(ms); this.spent += ms;
      if (this.slow.length < 8 || (this.slow.length < 50 && this.spent < 1500)) return;
      const typical = this.slow.sort((a, b) => a - b)[this.slow.length >> 1]; this.slow = []; this.spent = 0;
      // The next level that draws fewer points on this screen, or two further if it is far too slow.
      let next = SHARP.findIndex((r) => r < Math.min(devicePixelRatio || 1, SHARP[this.level])); if (typical > 60 && next > 0) next = Math.min(next + 1, SHARP.length - 1);
      if (typical > 22 && next > 0) this.grade(next);
      else if (typical > 60) this.hud.suggest();
    }

    loop(now) {
      if (this.gone) return;
      this.request = requestAnimationFrame(this.loop);
      const ms = now - this.clock; this.clock = now;
      if (document.hidden || !this.fit()) return;
      const dt = clamp(ms / 1000, 0, 0.05);
      this.pace(ms); this.step(dt); this.renderer.render(this.scene, this.camera);
    }

    step(dt) {
      this.time += dt; this.shared.uTime.value = this.time;
      if (this.hud.open !== "intro") this.steer(dt);
      this.listen(dt);
      for (const run of this.tick) run(this.time, dt);

      const f = this.forward(), side = V(Math.cos(this.yaw), 0, -Math.sin(this.yaw)), up = side.clone().cross(f), speed = this.vel.length();
      this.flutter(dt, speed);
      this.flyer.position.copy(this.pos); this.flyer.position.y += 0.22 * Math.sin(this.time * 1.4);
      this.flyer.rotation.set(this.pitch * (0.35 + 0.65 * this.haste), this.yaw, this.bank, "YXZ");
      const want = this.camera;
      if (this.hud.open === "intro") {
        const a = this.calm ? 0 : 0.10 * Math.sin(this.time * 0.22), narrow = innerWidth < innerHeight;
        this.flyer.position.set(narrow ? 0 : 2.6, 13.2 + 0.25 * Math.sin(this.time * 1.4), 50); this.flyer.rotation.set(0, Math.PI + (narrow ? 0 : -0.32), 0);
        want.position.set(Math.sin(a) * 9 - (narrow ? 0 : 1.2), 14.2 + 0.5 * Math.sin(this.time * 0.3), narrow ? 62 : 58.2); want.lookAt(narrow ? 0 : -0.4, narrow ? 10 : 12.9, 50);
        this.eye.copy(want.position);
      } else {
        const back = 9.2 + (this.dive !== undefined ? -this.dive * 6 : 0), eye = this.pos.clone().addScaledVector(f, -back).addScaledVector(up, 3.1);
        eye.y = Math.max(eye.y, 0.9);
        if (this.fresh) { this.eye.copy(eye); this.fresh = false; }
        this.eye.lerp(eye, 1 - Math.exp(-dt * (this.route ? 9 : 7)));
        want.position.copy(this.eye); want.lookAt(this.pos.clone().addScaledVector(f, 14).addScaledVector(up, 1.3)); want.rotateZ(this.bank * 0.16);
      }
      if (this.dive !== undefined) { this.dive = Math.min(1, this.dive + dt * 1.6); this.pos.addScaledVector(f, dt * 55 * this.dive); }
      const wide = 60 + Math.min(14, speed * 0.22) + (this.dive || 0) * 30;
      if (Math.abs(wide - want.fov) > 0.05) { want.fov += (wide - want.fov) * Math.min(1, dt * 4); want.updateProjectionMatrix(); }
      want.updateMatrixWorld();
      this.shared.uEye.value.copy(want.position);
      this.company(dt, f, side, up);
      this.trail(side, speed);
      for (const n of this.numbers.children) { const d = n.position.distanceTo(want.position); n.material.opacity = clamp(1.5 - d / 40, 0, 0.95) * clamp((d - 6) / 10, 0, 1); }
      this.hud.frame();
    }

    // Two lines of light behind the tips of the wings.
    trail(side, speed) {
      const shown = this.hud.open !== "intro" && !!this.doll, force = clamp(speed / 16, 0, 1);
      this.trails.forEach(({ at, mesh }, k) => {
        mesh.visible = shown; if (!shown) return;
        const end = this.nova.tips[k], tip = end.at.clone().applyMatrix4(end.from.matrixWorld);
        if (tip.distanceTo(at[1]) > 0.5) { at.pop(); at.unshift(tip); }
        at[0].copy(tip);
        const p = mesh.geometry.attributes.position, c = mesh.geometry.attributes.color, tint = this.shared.uMain.value, last = at.length;
        at.forEach((v, n) => {
          const w = 0.05 * (1 - n / last), j = force * (1 - n / last) ** 2 * 0.55, far = v.distanceToSquared(tip) > 2500 ? 0 : j;
          p.setXYZ(2 * n, v.x, v.y + w, v.z); p.setXYZ(2 * n + 1, v.x, v.y - w, v.z);
          for (const m of [0, 1]) c.setXYZ(2 * n + m, tint.r * far, tint.g * far, tint.b * far);
        });
        p.needsUpdate = c.needsUpdate = true;
      });
    }

    dispose() {
      this.gone = true; cancelAnimationFrame(this.request); this.stopped.abort(); this.hud.remove();
      this.scene.traverse((o) => { o.geometry?.dispose(); if (o.material) { o.material.map?.dispose(); o.material.dispose(); } });
      this.scene.environment?.dispose(); this.renderer.dispose(); this.canvas.remove();
    }
  }

  class Sound {
    constructor() {
      const a = this.audio = new AudioContext(), size = Math.round(a.sampleRate * 0.006);
      this.click = a.createBuffer(1, size, a.sampleRate);
      const d = this.click.getChannelData(0);
      for (let n = 0; n < size; n++) d[n] = (Math.random() * 2 - 1) * Math.exp(-n / size * 6);
      this.out = a.createGain(); this.out.gain.value = 0.5; this.out.connect(a.destination);
      const hum = a.createGain(), low = a.createBiquadFilter(); hum.gain.value = 0.05; low.type = "lowpass"; low.frequency.value = 220;
      for (const f of [55, 82.6, 110.4]) { const o = a.createOscillator(); o.type = "sawtooth"; o.frequency.value = f; o.connect(low); o.start(); }
      low.connect(hum).connect(this.out); this.last = 0;
    }
    spike(at) {
      const t = this.audio.currentTime;
      if (t - this.last < 0.004) return;
      this.last = t;
      const s = this.audio.createBufferSource(), g = this.audio.createGain(), p = this.audio.createStereoPanner();
      s.buffer = this.click; g.gain.value = 0.28; p.pan.value = clamp(at.x / 40, -0.9, 0.9); s.connect(g).connect(p).connect(this.out); s.start();
    }
    stop() { this.audio.close(); }
  }

  class Hud {
    constructor(world) {
      this.world = world; this.data = world.data;
      const d = this.data;
      this.root = el("div", { class: "hud" });
      document.body.append(this.root);
      this.signs = el("div", { class: "signs", "aria-hidden": "true" });
      world.places.forEach((p) => { p.sign = el("div", { class: "sign" }, el("b", {}, p.name)); this.signs.append(p.sign); });
      this.pause = button("Pause", () => { world.playing = !world.playing; this.pause.textContent = world.playing ? "Pause" : "Play"; }, { class: "quiet" });
      this.time = el("output", {});
      const origin = el("div", { class: "origin", style: `--mark:${d.origin.color}` }, el("b", {}, `${d.origin.icon} ${d.origin.label}`), el("span", { title: d.origin.text }, d.origin.name),
        world.replay ? this.time : null, world.replay ? this.pause : null);
      this.top = el("div", { class: "top" }, el("div", { class: "left" }, el("div", { class: "brand" }, "NeuroScope"), origin),
        el("nav", { "aria-label": "World" },
          button("Places", () => this.map(), { title: "All places (M)" }), button("What is this?", () => this.book(), { title: "Explanations (H)" }), button("Tour", () => this.tour(0), { title: "Guided tour (T)" }),
          this.soundButton = button("Sound off", () => this.toggleSound(), { title: "The sound of the spikes", "aria-pressed": "false" }),
          this.detail = button("Detail: auto", () => this.nextDetail()),
          button("Simple view", () => world.send({ go: "Dashboard", id: Date.now() }), { class: "strong", title: "The app without the 3D world" })));
      this.mapView = el("canvas", { class: "mini", width: 168, height: 168, "aria-hidden": "true" });
      this.count = el("div", { class: "count" });
      this.side = el("aside", { class: "card panel", hidden: true, "aria-live": "polite" });
      this.prompt = button("", () => { const p = world.close(); if (p) world.enter(p); }, { class: "prompt", hidden: true });
      this.keys = el("div", { class: "keys" }, ...[["W A S D", "fly"], ["drag", "look"], ["Space / X", "up / down"], ["Shift", "faster"], ["click", "ask or travel"], ["C", "ask Pixel"]].map(([k, v]) => el("span", {}, el("kbd", {}, k), v)));
      this.bubble = el("div", { class: "bubble", hidden: true });
      this.words = el("p", {}); this.more = button("Next", () => this.ask(), { class: "strong" });
      this.speech = el("div", { class: "speech panel", hidden: true, role: "status" }, el("b", {}, "Pixel"), this.words, el("div", { class: "row" }, this.more, this.hush = button("Quiet", () => this.quiet(), { title: "Click Pixel or press C to ask again" })));
      this.sheet = el("div", { class: "sheet panel", hidden: true, role: "dialog", "aria-modal": "true" });
      this.veil = el("div", { class: "veil", hidden: true });
      this.root.append(...[this.signs, this.top, el("div", { class: "corner" }, this.count, this.mapView), this.keys, this.touch(), this.prompt, this.side, this.bubble, this.sheet, this.speech, this.veil].filter(Boolean));
      this.met = new Set(); this.tally();
    }

    remove() { this.sound?.stop(); this.root.remove(); }
    busy() { return !!this.open; }

    touch() {
      if (!matchMedia("(pointer: coarse)").matches) return null;
      document.body.classList.add("touch");
      const w = this.world, knob = el("i"), stick = el("div", { class: "stick" }, knob);
      const move = (e) => {
        const b = stick.getBoundingClientRect(), x = clamp((e.clientX - b.left - b.width / 2) / 46, -1, 1), y = clamp((e.clientY - b.top - b.height / 2) / 46, -1, 1);
        w.stick = { x: x * 0.8, y }; w.route = null; knob.style.transform = `translate(${x * 34}px, ${y * 34}px)`;
      };
      stick.addEventListener("pointerdown", (e) => { stick.setPointerCapture(e.pointerId); this.moved(); move(e); });
      stick.addEventListener("pointermove", (e) => { if (e.buttons) move(e); });
      for (const n of ["pointerup", "pointercancel"]) stick.addEventListener(n, () => { w.stick = { x: 0, y: 0 }; knob.style.transform = ""; });
      const lift = (text, v) => { const b = button(text, () => {}); b.addEventListener("pointerdown", () => { w.lift = v; w.route = null; }); for (const n of ["pointerup", "pointercancel", "pointerleave"]) b.addEventListener(n, () => { w.lift = 0; }); return b; };
      return el("div", { class: "pads" }, stick, el("div", { class: "lift" }, lift("Up", 1), lift("Down", -1)));
    }

    show(name, ...inside) {
      this.open = name; this.back = this.back || document.activeElement;
      this.sheet.className = `sheet panel ${name}`; this.sheet.replaceChildren(...inside); this.sheet.hidden = false; this.sheet.scrollTop = 0;
      this.root.classList.toggle("under", true); this.root.classList.toggle("before", name === "intro");
      if (name !== "intro") this.quiet();
      this.world.keys.clear(); this.sheet.querySelector("button, input")?.focus({ preventScroll: true });
    }
    hide() { this.open = null; this.sheet.hidden = true; this.root.classList.remove("under", "before"); this.world.slow = []; this.world.spent = 0; this.world.fresh = this.world.fresh || false; window.focus(); }
    escape() { if (this.open === "intro") this.start(); else if (this.open) this.hide(); else { this.world.route = null; this.guide = null; this.card(null); } }
    closer() { return button("Close", () => this.hide(), { class: "close" }); }

    intro() {
      const d = this.data;
      this.show("intro", el("h1", {}, "NeuroScope"), el("p", { class: "lead" }, d.in_short),
        el("div", { class: "choices" }, button("Take the tour", () => { this.start(); this.tour(0); }, { class: "strong" }), button("Fly on my own", () => this.start()), button("What is this?", () => { this.after = "intro"; this.book(); }), button("Simple view", () => this.world.send({ go: "Dashboard", id: Date.now() }))),
        el("p", { class: "note" }, el("b", { style: `color:${d.origin.color}` }, `${d.origin.icon} ${d.origin.label}`), ` ${d.origin.text}${d.array.cells ? " The laboratory, the cells and the character are drawings." : " The laboratory and the character are drawings."} The light above each electrode is data.`));
      if (innerWidth > innerHeight) this.say(this.data.cat.hello);     // on a phone there is no room for both
    }
    start() { this.hide(); this.world.fresh = false; this.keys.classList.remove("gone"); this.say(this.data.cat.start); }

    book(tab = 0) {
      const d = this.data, names = ["Start from zero", "What is it for?", "The places", "Reading charts", "Colours and labels", "Words", "Questions"];
      const list = (rows) => el("dl", {}, ...rows.flatMap(([a, b]) => [el("dt", {}, a), el("dd", {}, b)]));
      const views = [
        () => [el("p", { class: "lead" }, "You need to know nothing for this. Ten short steps, about five minutes."),
          ...d.basics.map((s, n) => el("article", {}, el("img", { src: s.picture, alt: "" }), el("div", {}, el("h3", {}, `${n + 1}. ${s.title}`), el("p", {}, s.text), el("p", { class: "like" }, "Think of it as: " + s.like[0].toLowerCase() + s.like.slice(1)))))],
        () => [el("p", { class: "lead" }, d.in_short), list(d.why)],
        () => this.world.places.map((p) => el("section", {}, el("h3", {}, p.name), el("p", { class: "ask" }, p.question), el("p", {}, p.what), button("Fly there", () => { this.after = null; this.hide(); this.go(p); }))),
        () => d.charts.map((c) => el("section", {}, el("h3", {}, c.name), el("p", {}, c.shows), el("p", {}, el("b", {}, "How to read it "), c.read))),
        () => [list(d.colors), el("h3", {}, "Where the data comes from"), list(d.origins)],
        () => {
          const rows = el("div"), fill = (find) => { const hit = Object.entries(d.words).filter(([a, b]) => (a + b).toLowerCase().includes(find.toLowerCase())); rows.replaceChildren(hit.length ? list(hit) : el("p", {}, "No word matches. Try a shorter one.")); };
          fill(""); return [el("input", { type: "search", placeholder: "Find a word", "aria-label": "Find a word", on: { input: (e) => fill(e.target.value) } }), rows];
        },
        () => [list(d.questions)],
      ];
      const close = button("Close", () => { if (this.after === "intro") { this.after = null; this.intro(); } else this.hide(); }, { class: "close" });
      this.show("book", close, el("h2", {}, "What everything means"),
        el("div", { class: "tabs", role: "tablist" }, ...names.map((n, i) => button(n, () => this.book(i), { role: "tab", "aria-selected": String(i === tab) }))), el("div", { class: "page" }, ...views[tab]()));
    }

    map() {
      this.show("map", this.closer(), el("h2", {}, "Where to?"), el("p", {}, "Pick a place and you fly there."),
        el("div", { class: "grid" }, ...this.world.places.map((p) => button("", () => { this.hide(); this.go(p); }, { class: "tile" }))));
      this.sheet.querySelectorAll(".tile").forEach((b, n) => { const p = this.world.places[n]; b.append(el("b", {}, p.name), el("span", {}, p.question), this.world.found.has(p.title) ? el("i", {}, "visited") : ""); });
    }
    go(p) { this.guide = null; this.world.fly(p, () => this.place(p)); }

    talking() { return !this.speech.hidden; }
    speaking() { return this.talking() && this.world.time < this.until; }
    say(lines, stay = 0) {
      this.lines = lines; this.line = 0; this.stay = stay; this.speech.hidden = false; this.tell();
    }
    tell() {
      const text = this.lines[this.line], last = this.line >= this.lines.length - 1, w = this.world;
      this.words.textContent = text; this.more.hidden = last && !!this.stay; this.more.textContent = last ? "Got it" : "Next"; this.hush.hidden = last && !this.stay;
      this.until = w.time + Math.min(5, text.length * 0.045); this.ends = this.stay ? w.time + this.stay : Infinity;
    }
    quiet() { this.speech.hidden = true; this.lines = null; if (this.speech.contains(document.activeElement)) window.focus(); }
    ask() {
      if (this.talking() && this.lines && !(this.stay && this.line === this.lines.length - 1)) { if (this.line < this.lines.length - 1) { this.line++; this.tell(); } else this.quiet(); return; }
      if (this.open && this.open !== "intro") return;
      this.say(this.open === "intro" ? this.data.cat.hello : this.about());
    }
    about() {
      const p = this.world.close(); if (!p) return this.data.cat.lost;
      const low = (t) => t[0].toLowerCase() + t.slice(1);
      return [`This is ${p.name}. ${p.what}`, p.model ? `What you see here: ${low(p.model)}` : null, `Think of it as ${low(p.like)}`, `Careful: ${low(p.careful)}`, "Press E to open the page."].filter(Boolean);
    }
    near(on) {
      if (!on) { clearTimeout(this.resting); this.resting = null; return; }
      if (!this.resting && !this.talking()) this.resting = setTimeout(() => { this.resting = null; if (!this.talking()) this.ask(); }, 350);
    }

    card(...inside) { if (inside[0] === null) { this.side.hidden = true; return; } this.side.replaceChildren(button("Close", () => { this.guide = null; this.card(null); }, { class: "close" }), ...inside); this.side.hidden = false; this.side.scrollTop = 0; }

    place(p, step) {
      this.world.found.add(p.title); sessionStorage.setItem("ns-found", JSON.stringify([...this.world.found])); this.tally();
      const row = (a, b) => b ? el("p", {}, el("b", {}, a), b) : null, stops = this.stops();
      const buttons = step === undefined ? [button(`Open ${p.name}`, () => this.world.enter(p), { class: "strong" })]
        : [step ? button("Back", () => this.tour(step - 1)) : null, step < stops.length - 1 ? button("Next stop", () => this.tour(step + 1), { class: "strong" }) : button("Finish", () => { this.guide = null; this.card(null); }, { class: "strong" }), button("Open this page", () => this.world.enter(p))];
      this.card(...[step === undefined ? null : el("small", {}, `Stop ${step + 1} of ${stops.length}`), el("h2", {}, p.name), el("p", { class: "ask" }, p.question),
        el("p", {}, p.what), row("Think of it as ", p.like), row("What you see here ", p.model), row("Careful ", p.careful), el("div", { class: "row" }, ...buttons.filter(Boolean))].filter(Boolean));
    }

    electrode(n) {
      const node = this.data.array.nodes[n], replay = this.world.replay;
      this.card(el("small", {}, "Electrode"), el("h2", {}, `Channel ${node.id}`), el("p", { class: "value" }, short(node.v), el("span", {}, ` ${this.data.array.label}`)),
        replay ? el("p", {}, `${node.spikes.toLocaleString("en")} spikes in this recording. The column flashes at the time of each one.`) : null,
        el("p", {}, "An electrode is a small metal contact. It picks up the voltage around it, which can come from several cells. The taller its light, the higher its value."),
        el("p", {}, el("b", {}, "Careful "), "One channel is not one cell."),
        el("div", { class: "row" }, button("Open the array page", () => this.world.enter(this.world.places[0]), { class: "strong" })));
    }

    drawing(kind) {
      const cell = kind === "cell";
      this.card(el("small", {}, "Drawing, not data"), el("h2", {}, cell ? "Nerve cell" : "Microscope"),
        el("p", {}, cell ? "Nerve cells grow branches towards each other and pass on short electrical pulses. The round part is the cell body, and the thin arms reach other cells."
          : "Cultures on a chip are often watched through a microscope. NeuroScope itself does not read microscope images."),
        cell ? el("p", {}, "It glows when the electrode closest to it records a spike. A real electrode would not tell you which cell that was.") : null);
    }

    stops() { const by = (t) => this.world.places.find((p) => p.title === t); return ["What Everything Means", "3D Neural Visualization", "Spike Analysis", "Neural Network Analysis", "Frequency Analysis", "Teach the Neurons", "Case Study: Closing Your Eyes"].map(by); }
    tour(n) { if (this.open) this.hide(); this.quiet(); this.guide = n; this.card(null); const p = this.stops()[n]; this.world.fly(p, () => this.place(p, n)); }

    leave(p) { this.card(null); this.quiet(); this.prompt.hidden = true; this.veil.replaceChildren(el("p", {}, `Opening ${p.name}`)); this.veil.hidden = false; }

    tally() { this.count.textContent = `${this.world.found.size} of ${this.world.places.length} places visited`; }
    moved() { if (!this.gone) { this.gone = true; setTimeout(() => this.keys.classList.add("gone"), 9000); } }
    tip(text, e) { this.bubble.hidden = !text; if (text) { this.bubble.textContent = text; this.bubble.style.transform = `translate(${Math.min(e.clientX + 16, innerWidth - 220)}px, ${e.clientY - 12}px)`; } }
    toggleSound() { if (this.sound) { this.sound.stop(); this.sound = null; } else this.sound = new Sound(); this.soundButton.textContent = this.sound ? "Sound on" : "Sound off"; this.soundButton.setAttribute("aria-pressed", String(!!this.sound)); }
    nextDetail() { const w = this.world, next = { auto: "high", high: "low", low: "auto" }[w.quality]; w.quality = next; w.grade({ auto: 1, high: 0, low: 4 }[next]); this.detail.textContent = `Detail: ${next}`; }
    suggest() {
      if (this.told) return; this.told = true;
      this.card(el("h2", {}, "This is running slowly"), el("p", {}, "The 3D world is a lot of work for this computer. The simple view has the same results and is much lighter."),
        el("div", { class: "row" }, button("Open the simple view", () => this.world.send({ go: "Dashboard", id: Date.now() }), { class: "strong" }), button("Stay here", () => this.card(null))));
    }

    follow() {
      if (!this.talking()) return;
      if (this.world.time > this.ends) { this.quiet(); return; }
      const w = this.world, at = w.friend.at.clone(); at.y += 1.0; at.project(w.camera);
      const box = this.speech, wide = box.offsetWidth, high = box.offsetHeight, x = (at.x + 1) / 2 * innerWidth, y = (1 - at.y) / 2 * innerHeight;
      const left = clamp(x - (this.open === "intro" ? wide * 0.5 : wide * 0.72), 12, innerWidth - wide - 12);
      box.style.transform = `translate(${left}px, ${clamp(y - high - 16, this.open === "intro" ? 12 : 70, innerHeight - high - 12)}px)`;
      box.style.setProperty("--tail", `${clamp(x - left, 24, wide - 24)}px`);
    }

    frame() {
      const w = this.world, at = V();
      const wide = innerWidth, high = innerHeight, near = w.close();
      const taken = [], order = [...w.places].sort((a, b) => a.at.distanceToSquared(w.camera.position) - b.at.distanceToSquared(w.camera.position));
      for (const p of order) {
        at.copy(p.at).setY(p.center ? 23 : 18.5).project(w.camera);
        const far = p.at.distanceTo(w.camera.position), x = (at.x + 1) / 2 * wide, y = (1 - at.y) / 2 * high, size = clamp(52 / far, 0.62, 1.1), half = p.name.length * 5.4 * size + 14;
        const seen = at.z < 1 && Math.abs(at.x) < 1.05 && at.y < 0.8 && at.y > -1 && far < 140 && !this.open && taken.every(([a, b, c]) => Math.abs(a - x) > c + half || Math.abs(b - y) > 38);
        p.sign.style.display = seen ? "" : "none";
        if (seen) { taken.push([x, y, half]); p.sign.style.transform = `translate(-50%, -100%) translate(${x}px, ${y}px) scale(${size})`; p.sign.style.opacity = clamp(1.75 - far / 120, 0.25, 1); }
      }
      const offer = near && !this.open && !w.route && this.side.hidden && this.veil.hidden;
      this.prompt.hidden = !offer;
      if (offer && !this.met.has(near) && !this.talking()) { this.met.add(near); this.say([`${near.name}: ${near.question} Click me and I explain it.`], 7); }
      this.follow();
      if (offer && this.offered !== near) { this.offered = near; this.prompt.replaceChildren(el("kbd", {}, "E"), near.center ? " Open the array" : ` Open ${near.name}`); }
      if (w.replay) this.time.textContent = `${w.now.toFixed(1)} s`;
      if (this.turns = ((this.turns || 0) + 1) % 4) return;    // the small map can lag a little
      const pen = this.mapView.getContext("2d"), S = 84, k = 78 / 132;
      pen.clearRect(0, 0, 168, 168); pen.strokeStyle = EDGE; pen.lineWidth = 1; pen.beginPath(); pen.arc(S, S, RING * k, 0, 7); pen.stroke();
      pen.fillStyle = LOW + "66"; pen.fillRect(S - 36 * k, S - 36 * k, 72 * k, 72 * k); pen.strokeRect(S - 36 * k, S - 36 * k, 72 * k, 72 * k);
      for (const p of w.places.slice(1)) { pen.fillStyle = p === near ? "#FFFFFF" : w.found.has(p.title) ? MAIN : "#5D6B7E"; pen.beginPath(); pen.arc(S + p.at.x * k, S + p.at.z * k, p === near ? 4.5 : 3.2, 0, 7); pen.fill(); }
      pen.save(); pen.translate(S + w.pos.x * k, S + w.pos.z * k); pen.rotate(-w.yaw); pen.fillStyle = "#FFB454"; pen.beginPath(); pen.moveTo(0, -8); pen.lineTo(5, 6); pen.lineTo(0, 3); pen.lineTo(-5, 6); pen.fill(); pen.restore();
    }
  }

  window.NeuroWorld = World;
})();
