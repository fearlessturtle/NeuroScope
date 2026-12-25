/*
 * The two companions: Nova, who you fly in the 3D world, and Pixel, the cat.
 * Both are original models. tools/pals/ builds them with Blender. This file
 * loads them, paints their eyes and mouths, grows the fur and moves the bones.
 * tools/draw_pals.html makes the pictures for the other pages from them.
 */
(() => {
  "use strict";
  const T = THREE, PI = Math.PI, V = (x = 0, y = 0, z = 0) => new T.Vector3(x, y, z), clamp = (v, a, b) => Math.min(b, Math.max(a, v));
  const HERE = document.currentScript.src, BLUE = "#3F93FF", FUR_LAYERS = 9, FUR_LONG = 0.05;

  // Painted in the model's own units, so that they sit exactly in the eye sockets.
  const sheet = (left, right, low, high, scale, paint) => {
    const c = document.createElement("canvas"); c.width = (right - left) * scale; c.height = (high - low) * scale;
    const pen = c.getContext("2d"); pen.setTransform(scale, 0, 0, -scale, -left * scale, high * scale); pen.lineCap = pen.lineJoin = "round"; paint(pen);
    const map = new T.CanvasTexture(c); map.colorSpace = T.SRGBColorSpace; map.anisotropy = 8; map.flipY = false; return map;
  };
  const oval = (pen, x, y, w, h, turn = 0) => { pen.beginPath(); pen.ellipse(x, y, w, h, turn, 0, 7); };
  const fill = (pen, style, alpha = 1) => { pen.globalAlpha = alpha; pen.fillStyle = style; pen.fill(); pen.globalAlpha = 1; };
  const stroke = (pen, style, wide, alpha = 1) => { pen.globalAlpha = alpha; pen.strokeStyle = style; pen.lineWidth = wide; pen.stroke(); pen.globalAlpha = 1; };
  const fade = (pen, high, low, ...colors) => { const g = pen.createLinearGradient(0, high, 0, low); colors.forEach((c, n) => g.addColorStop(n / (colors.length - 1), c)); return g; };

  function iris(pen, x, y, w, h, [dark, mid, light], [pw, ph]) {
    oval(pen, x, y, w, h); fill(pen, fade(pen, y + h, y - h, dark, mid, light));
    pen.save(); oval(pen, x, y, w, h); pen.clip();
    for (let k = 0; k < 56; k++) {
      const a = k / 56 * 2 * PI, far = 0.82 + 0.15 * Math.sin(k * 7.3), near = 0.45 + 0.08 * Math.sin(k * 3.1);
      pen.beginPath(); pen.moveTo(x + w * near * Math.cos(a), y + h * near * Math.sin(a)); pen.lineTo(x + w * far * Math.cos(a), y + h * far * Math.sin(a));
      stroke(pen, k % 2 ? "#DDF6FF" : dark, w * 0.035, Math.sin(a) < 0 ? 0.35 : 0.16);
    }
    oval(pen, x, y - h * 0.62, w * 0.72, h * 0.36); fill(pen, "#BFF6FF", 0.42);
    oval(pen, x, y - h * 0.75, w * 0.45, h * 0.17); fill(pen, "#F1FFFF", 0.5);
    pen.restore();
    oval(pen, x, y, w * 0.965, h * 0.965); stroke(pen, "#071536", w * 0.10, 0.85);
    oval(pen, x, y + h * 0.03, w * pw, h * ph); fill(pen, "#050C22");
    oval(pen, x, y + h * 0.03, w * pw * 1.25, h * ph * 1.18); stroke(pen, "#8FE0FF", w * 0.03, 0.35);
  }
  const shine = (pen, x, y, w, h) => {
    oval(pen, x - w * 0.36, y + h * 0.42, w * 0.30, h * 0.25, 0.4); fill(pen, "#FFFFFF");
    oval(pen, x + w * 0.36, y - h * 0.38, w * 0.13, h * 0.12); fill(pen, "#FFFFFF", 0.95);
    oval(pen, x + w * 0.44, y + h * 0.36, w * 0.07, h * 0.07); fill(pen, "#FFFFFF", 0.8);
  };

  function novaEyes(kind) {
    return (pen) => {
      for (const s of [-1, 1]) {
        const x = s * 0.252, y = 2.118, w = 0.118, h = 0.148, ink = "#141C38";
        pen.beginPath(); pen.moveTo(x - s * 0.085, 2.318); pen.quadraticCurveTo(x + s * 0.02, kind === "happy" ? 2.362 : 2.350, x + s * 0.115, 2.300); stroke(pen, "#24365F", 0.0135);
        if (kind === "shut" || kind === "happy") {
          const up = kind === "happy" ? 1 : -1, at = y + (up > 0 ? -0.05 : -0.035);
          pen.beginPath(); pen.moveTo(x - 0.105, at); pen.quadraticCurveTo(x, at + up * 0.115, x + 0.105, at); stroke(pen, ink, 0.021);
          for (const [a, b] of [[0.098, 0.028], [0.078, 0.036]]) { pen.beginPath(); pen.moveTo(x + s * a, at + up * 0.02); pen.lineTo(x + s * (a + 0.032), at + up * 0.02 - b * (up > 0 ? 0.4 : 1)); stroke(pen, ink, 0.012); }
          continue;
        }
        const lid = kind === "half" ? -0.005 : h;                // how far the upper lid is open
        const shape = () => { pen.beginPath(); pen.moveTo(x - w, y - 0.01); pen.bezierCurveTo(x - w * 0.95, y + lid * 1.32, x + w * 0.95, y + lid * 1.32, x + w, y - 0.01); pen.bezierCurveTo(x + w * 0.88, y - h * 1.22, x - w * 0.88, y - h * 1.22, x - w, y - 0.01); };
        pen.save(); shape(); pen.clip();
        pen.fillStyle = "#F9FBFF"; pen.fillRect(x - 0.2, y - 0.2, 0.4, 0.4);
        iris(pen, x - s * 0.008, y - 0.004, 0.096, 0.134, ["#0B1B52", "#1F6BE8", "#6FE3FF"], [0.42, 0.48]);
        pen.fillStyle = fade(pen, y + lid, y + lid - 0.10, "rgba(20,32,80,.62)", "rgba(20,32,80,0)"); pen.fillRect(x - 0.2, y - 0.2, 0.4, 0.4);
        if (kind === "open") shine(pen, x - s * 0.008, y, 0.096, 0.134);
        pen.restore();
        const top = y + lid * 0.985;
        pen.beginPath(); pen.moveTo(x - s * w * 1.03, y - 0.004); pen.bezierCurveTo(x - s * w * 0.92, top + lid * 0.33, x + s * w * 0.9, top + lid * 0.36, x + s * w * 1.06, y - 0.002);
        pen.lineTo(x + s * w * 1.36, y + 0.034); pen.quadraticCurveTo(x + s * w * 1.12, y + lid * 0.35 + 0.03, x + s * w * 1.06, y + lid * 0.52 + 0.006); pen.lineTo(x + s * w * 1.26, y + lid * 0.62 + 0.03);
        pen.bezierCurveTo(x + s * w * 0.8, top + lid * 0.40 + 0.014, x - s * w * 0.8, top + lid * 0.42 + 0.014, x - s * w * 1.03, y - 0.004); fill(pen, ink);
        pen.beginPath(); pen.moveTo(x - s * w * 0.62, top + lid * 0.10 + 0.03); pen.quadraticCurveTo(x + s * 0.02, top + 0.050, x + s * w * 0.80, top + lid * 0.02 + 0.02); stroke(pen, "#A8564E", 0.006, 0.55);
        pen.beginPath(); pen.moveTo(x - w * 0.55, y - h * 0.86); pen.quadraticCurveTo(x, y - h * 1.02, x + w * 0.62, y - h * 0.80); stroke(pen, "#6B3A4A", 0.007, 0.75);
        pen.beginPath(); pen.moveTo(x + s * w * 0.66, y - h * 0.76); pen.lineTo(x + s * w * 0.86, y - h * 0.86); stroke(pen, ink, 0.007, 0.8);
      }
    };
  }
  const novaMouth = (kind) => (pen) => {
    const y = 1.893;
    if (kind === "smile") { pen.beginPath(); pen.moveTo(-0.048, y + 0.010); pen.quadraticCurveTo(0, y - 0.026, 0.048, y + 0.010); stroke(pen, "#8A3340", 0.0115); pen.beginPath(); pen.moveTo(-0.016, y - 0.030); pen.lineTo(0.016, y - 0.030); stroke(pen, "#D9826F", 0.007, 0.6); return; }
    const w = kind === "open" ? 0.050 : 0.034, h = kind === "open" ? 0.062 : 0.032, shape = () => { pen.beginPath(); pen.moveTo(-w, y + 0.012); pen.quadraticCurveTo(0, y + 0.004, w, y + 0.012); pen.bezierCurveTo(w * 0.95, y - h, -w * 0.95, y - h, -w, y + 0.012); };
    shape(); fill(pen, "#7A1F33"); pen.save(); shape(); pen.clip(); oval(pen, 0, y - h * 0.78, w * 0.75, h * 0.42); fill(pen, "#FF8C95"); pen.fillStyle = "#FFFFFF"; pen.fillRect(-w * 0.8, y + 0.001, 1.6 * w, 0.012); pen.restore(); shape(); stroke(pen, "#8A3340", 0.008);
  };

  function pixelEyes(kind) {
    return (pen) => {
      for (const s of [-1, 1]) {
        const x = s * 0.285, y = 1.268, w = 0.142, h = 0.158, ink = "#101A36";
        if (kind === "shut" || kind === "happy") {
          const up = kind === "happy" ? 1 : -1, at = y - (up > 0 ? 0.045 : 0.01);
          pen.beginPath(); pen.moveTo(x - 0.112, at); pen.quadraticCurveTo(x, at + up * 0.135, x + 0.112, at); stroke(pen, ink, 0.026); continue;
        }
        const part = kind === "half" ? 0.55 : 1;
        pen.save(); if (part < 1) { pen.beginPath(); pen.rect(x - 0.3, y - 0.3, 0.6, 0.3 + 0.03); pen.clip(); }
        oval(pen, x, y, w * 1.10, h * 1.08); fill(pen, ink);
        iris(pen, x, y - 0.002, w * 0.97, h * 0.955, ["#1247B8", "#2F92FF", "#A5F5FF"], [0.56, 0.66]);
        pen.save(); oval(pen, x, y, w, h); pen.clip(); pen.fillStyle = fade(pen, y + h, y + h - 0.12, "rgba(8,18,60,.55)", "rgba(8,18,60,0)"); pen.fillRect(x - 0.2, y - 0.2, 0.4, 0.4); pen.restore();
        if (part === 1) shine(pen, x, y, w, h);
        pen.restore();
        if (part < 1) { pen.beginPath(); pen.moveTo(x - w * 1.08, y + 0.028); pen.lineTo(x + w * 1.08, y + 0.028); stroke(pen, ink, 0.026); }
        else { pen.beginPath(); pen.moveTo(x + s * w * 0.86, y + h * 0.74); pen.lineTo(x + s * w * 1.22, y + h * 0.95); stroke(pen, ink, 0.016); }
      }
    };
  }
  const pixelMouth = (kind) => (pen) => {
    const y = 1.052, ink = "#26345A";
    if (kind !== "smile") {
      const w = kind === "open" ? 0.046 : 0.034, h = kind === "open" ? 0.092 : 0.052, shape = () => { pen.beginPath(); pen.moveTo(-w, y - 0.012); pen.quadraticCurveTo(0, y + 0.010, w, y - 0.012); pen.bezierCurveTo(w, y - h, -w, y - h, -w, y - 0.012); };
      shape(); fill(pen, "#7A1F33"); pen.save(); shape(); pen.clip(); oval(pen, 0, y - h * 0.82, w * 0.8, h * 0.42); fill(pen, "#FF8C95"); pen.restore(); shape(); stroke(pen, ink, 0.007);
      if (kind === "open") for (const s of [-1, 1]) { pen.beginPath(); pen.moveTo(s * 0.034, y - 0.008); pen.lineTo(s * 0.026, y - 0.028); pen.lineTo(s * 0.017, y - 0.005); fill(pen, "#FFFFFF"); }
    }
    pen.beginPath(); pen.moveTo(0, 1.092); pen.lineTo(0, y);
    for (const s of [-1, 1]) { pen.moveTo(0, y); pen.bezierCurveTo(s * 0.012, y - 0.030, s * 0.062, y - 0.032, s * 0.080, y + 0.004); }
    stroke(pen, ink, 0.0095);
    for (const s of [-1, 1]) for (const [a, b] of [[0.095, 1.040], [0.122, 1.058], [0.118, 1.022]]) { oval(pen, s * a, b, 0.0045, 0.0045); fill(pen, "#7C8DB0", 0.8); }
  };

  // A cool rim of light, so that they stand out from the dark hall.
  const rim = (s) => { s.fragmentShader = s.fragmentShader.replace("#include <emissivemap_fragment>", "#include <emissivemap_fragment>\nfloat rim = pow(1.0 - abs(dot(normal, normalize(vViewPosition))), 3.0);\ntotalEmissiveRadiance = totalEmissiveRadiance * 1.6 + diffuseColor.rgb * 0.08 + vec3(0.25, 0.55, 1.0) * rim * 0.22;"); };

  // Soft fur: thin layers over the skin, each with the hairs that reach it.
  function furry(skin, scale) {
    const layers = [];
    for (let n = 1; n <= FUR_LAYERS; n++) {
      const at = n / FUR_LAYERS, m = skin.material.clone(); m.emissiveMap = null; m.emissive.set(0); m.normalMap = null; m.alphaToCoverage = true; m.roughness = 1; m.metalness = 0;
      m.onBeforeCompile = (s) => {
        rim(s); s.uniforms.layer = { value: at }; s.uniforms.reach = { value: FUR_LONG / scale };
        s.vertexShader = s.vertexShader.replace("#include <common>", "#include <common>\nattribute float _fur;\nuniform float layer, reach;\nvarying float vFur;\nvarying vec2 vHair;")
          .replace("#include <begin_vertex>", "#include <begin_vertex>\nvFur = _fur; vHair = uv;\nvec3 lie = normalize(normal + vec3(0.0, -0.55, -0.35) * layer * layer);\ntransformed += lie * reach * layer * _fur;");
        s.fragmentShader = s.fragmentShader.replace("#include <common>", "#include <common>\nuniform float layer;\nvarying float vFur;\nvarying vec2 vHair;\nfloat rnd(vec2 p) { p = fract(p * vec2(123.34, 456.21)); p += dot(p, p + 45.32); return fract(p.x * p.y); }")
          .replace("#include <map_fragment>", "#include <map_fragment>\nvec2 hair = vHair * 330.0, cell = floor(hair), spot = fract(hair) - 0.5;\nspot += 0.32 * (vec2(rnd(cell), rnd(cell + 7.7)) - 0.5);\nfloat tall = 0.45 + 0.55 * rnd(cell + 3.1), thin = 1.0 - layer / tall;\nfloat hairs = clamp((0.62 * sqrt(max(thin, 0.0)) - length(spot)) / 0.18 + 0.5, 0.0, 1.0);\n#ifdef ALPHA_TO_COVERAGE\nif (vFur < 0.03 || hairs < 0.04) discard;\n#else\nif (vFur < 0.03 || hairs < 0.5) discard;\n#endif\ndiffuseColor.rgb *= mix(0.78, 1.16, layer);\ndiffuseColor.a = hairs;");
      };
      m.customProgramCacheKey = () => "fur"; const mesh = new T.SkinnedMesh(skin.geometry, m); mesh.bind(skin.skeleton, skin.bindMatrix); mesh.frustumCulled = false; mesh.renderOrder = 1 + n / 100; layers.push(mesh); skin.parent.add(mesh);
    }
    return layers;
  }

  function load(name, group, faces) {
    const url = new URL(HERE); url.pathname = url.pathname.replace(/[^/]*$/, `${name}.glb`);
    return new T.GLTFLoader().loadAsync(url.href).then(({ scene }) => {
      const parts = {}, bones = {}, sheets = {}; let fur = [];
      scene.traverse((o) => { if (o.isBone) { bones[o.name] = o; o.userData.at = o.position.clone(); } if (o.isSkinnedMesh) { o.frustumCulled = false; parts[o.name] = o; } });
      for (const o of Object.values(parts)) if (!faces[o.name]) { o.material.onBeforeCompile = rim; o.material.emissiveIntensity = 1; for (const k of ["map", "normalMap"]) o.material[k].anisotropy = 4; }
      for (const [part, moods] of Object.entries(faces)) {
        sheets[part] = moods; const o = parts[part];
        o.material = new T.MeshBasicMaterial({ map: Object.values(moods)[0], transparent: true, depthWrite: false, fog: false, toneMapped: false, polygonOffset: true, polygonOffsetFactor: -1, polygonOffsetUnits: -2 }); o.renderOrder = 2;
      }
      if (parts.fur) fur = furry(parts.fur, V().setFromMatrixColumn(parts.fur.skeleton.boneInverses[0], 0).length());
      group.add(scene);
      const show = (part, mood) => { const map = sheets[part][mood], m = parts[part].material; if (m.map !== map) m.map = map; };
      return { bones, show, fur, parts };
    });
  }

  // When to blink, and how the mouth moves while speaking.
  const blink = (t, shift) => { const b = (t + shift) % 3.7; return b < 0.05 || (b > 0.13 && b < 0.18) ? "half" : b < 0.13 ? "shut" : "open"; };
  const speak = (t) => { const s = Math.sin(t * 17) + Math.sin(t * 11.3); return s > 0.55 ? "open" : s > -0.35 ? "small" : "smile"; };

  // Hair, coat and tail lag behind the movement, like on a spring.
  class Swing {
    constructor(group) { this.group = group; this.was = null; this.lean = V(); this.speed = V(); this.turn = new T.Quaternion(); this.at = V(); }
    step(t) {
      this.group.updateWorldMatrix(true, false); const now = V().setFromMatrixPosition(this.group.matrixWorld), dt = t - (this.when ?? t); this.when = t;
      if (!this.was || dt <= 0 || dt > 0.3) { this.was = now; return this.lean; }
      this.group.getWorldQuaternion(this.turn).invert(); const move = now.clone().sub(this.was).divideScalar(dt).applyQuaternion(this.turn); this.was = now;
      const want = V(Math.tanh(move.x / 14), Math.tanh(move.y / 14), Math.tanh(move.z / 26)), n = Math.ceil(dt / 0.02), d = dt / n;
      for (let k = 0; k < n; k++) { this.speed.addScaledVector(want.clone().sub(this.lean), 60 * d).multiplyScalar(Math.exp(-7 * d)); this.lean.addScaledVector(this.speed, d); }
      return this.lean;
    }
  }

  function wingsOfLight() {
    const blade = new T.Shape(); blade.moveTo(0, 0); blade.bezierCurveTo(0.22, 0.20, 0.72, 0.24, 1.1, 0.02); blade.bezierCurveTo(0.78, -0.10, 0.3, -0.13, 0, 0);
    const additive = { transparent: true, side: T.DoubleSide, depthWrite: false, fog: false, blending: T.AdditiveBlending };
    // The light is strongest at the root and along the middle of each feather.
    const glass = new T.ShaderMaterial({ ...additive, uniforms: { power: { value: 1 } }, vertexShader: "varying vec2 at; void main() { at = position.xy; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }",
      fragmentShader: "varying vec2 at; uniform float power; void main() { float x = at.x / 1.1, core = exp(-pow((at.y - 0.035 * sin(x * 3.1)) / 0.030, 2.0)); float lines = 0.75 + 0.25 * sin(at.x * 60.0 - at.y * 90.0); vec3 c = mix(vec3(0.12, 0.42, 1.0), vec3(0.75, 0.93, 1.0), core); gl_FragColor = vec4(c, power * (0.26 * lines + 0.42 * core) * smoothstep(0.02, 0.42, x) * (1.0 - 0.35 * x)); }" });
    const edge = new T.LineBasicMaterial({ color: "#D6EEFF", fog: false, transparent: true, opacity: 0.8 }), flat = new T.ShapeGeometry(blade, 16), line = new T.BufferGeometry().setFromPoints(blade.getPoints(16));
    const wings = [-1, 1].map((s) => {
      const w = new T.Group(); w.position.set(s * 0.10, 0.02, -0.06);
      [[0.78, 1.75], [0.46, 2.0], [0.13, 1.78], [-0.20, 1.45], [-0.52, 1.05]].forEach(([turn, size], k) => {
        const b = new T.Group(); b.add(new T.Mesh(flat, glass), new T.LineLoop(line, edge)); b.scale.set(s * size, size, 1); b.position.z = -0.012 * k; b.userData.turn = s * turn; w.add(b);
      });
      return w;
    });
    return { wings, glass };
  }

  let novaFaces = null, pixelFaces = null;
  const kinds = (names, draw, ...area) => Object.fromEntries(names.map((k) => [k, sheet(...area, draw(k))]));

  function nova() {
    const root = new T.Group(), model = new T.Group(), { wings, glass } = wingsOfLight(); model.position.y = -1.32; root.add(model);
    novaFaces ||= { eyes: kinds(["open", "half", "shut", "happy"], novaEyes, -0.5, 0.5, 1.94, 2.42, 1024), mouth: kinds(["smile", "small", "open"], novaMouth, -0.16, 0.16, 1.80, 1.98, 1600) };
    const swing = new Swing(root); let on = null;
    const ready = load("nova", model, novaFaces).then((loaded) => { on = loaded; on.bones.wing.add(...wings); root.traverse((m) => { m.frustumCulled = false; }); });
    const tips = [-1, 1].map((s, n) => ({ from: wings[n].children[1], at: V(1.08, 0.02, 0) }));
    return {
      group: root, tips, ready,
      // t: seconds; haste: 0 hovering to 1 flying fast; beat: -1..1 of the wings.
      pose({ t = 0, haste = 0, beat = 0, talk = false, look = 0, wave = 0, happy = false }) {
        if (!on) return;
        const { bones: b, show } = on, h = haste, calm = 1 - h, sway = Math.sin(t * 1.9), breath = Math.sin(t * 2.3), lean = swing.step(t);
        b.hips.position.y = b.hips.userData.at.y + 0.012 * breath; b.hips.rotation.set(0.05 * h, 0, 0.035 * sway * calm);
        b.chest.rotation.set(0.03 * breath * calm - 0.10 * h, 0.05 * Math.sin(t * 0.8) * calm, -0.03 * sway * calm);
        b.head.rotation.set(-0.72 * h + 0.05 * Math.sin(t * 1.3), look + 0.09 * Math.sin(t * 0.7), 0.07 * Math.sin(t * 0.9) * calm + (talk ? 0.03 * Math.sin(t * 5) : 0));
        for (const [k, s, n] of [["L", 1, 0], ["R", -1, 1]]) {
          b["arm" + k].rotation.set(0.14 * calm * Math.sin(t * 1.7 + n) + 0.75 * h, 0, s * (-0.32 + 0.08 * sway * s + 0.10 * h));
          b["fore" + k].rotation.set(-0.32 * calm - 0.12 + 0.1 * Math.sin(t * 1.5 + n), 0, s * (-0.10 * calm)); b["hand" + k].rotation.set(0.1 * Math.sin(t * 1.9 + n), 0, s * 0.12);
          b["leg" + k].rotation.set(-0.10 * calm + 0.10 * Math.sin(t * 2.1 + n * 1.9) + h * (0.30 + 0.13 * Math.sin(t * 7 + n * PI)), 0, s * 0.05);
          b["shin" + k].rotation.set(0.30 * calm + 0.10 * Math.sin(t * 2.1 + n * 1.9 + 0.8) + h * (0.22 + 0.16 * Math.sin(t * 7 + n * PI - 0.9)), 0, 0);
          b["coat" + k].rotation.set(0.20 * h + 0.03 * Math.sin(t * 2.6 + n), 0, s * (0.05 + 0.03 * breath + 0.12 * h + 0.05 * h * Math.sin(t * 11 + n)));
          b["lock" + k].rotation.set(0.35 * h + 0.05 * Math.sin(t * 1.9 + n) + 0.3 * lean.y, 0, -0.35 * lean.x + 0.03 * Math.sin(t * 1.6));
        }
        if (wave) { b.armL.rotation.set(-0.45 * wave, 0, -0.32 + wave * 1.25); b.foreL.rotation.set(-0.35 * wave, 0, wave * (0.45 + 0.35 * Math.sin(t * 9))); }
        b.coatB.rotation.set(0.10 + 0.40 * h + 0.04 * Math.sin(t * 2.4) + 0.06 * h * Math.sin(t * 12), 0, 0);
        [0.55, 0.75, 0.9].forEach((k, n) => { b["tail" + (n + 1)].rotation.set(h * 0.38 * k + 0.06 * k * Math.sin(t * 2 - n * 0.8) + h * 0.10 * Math.sin(t * 8 - n * 1.1) - 0.35 * lean.y, 0, -0.55 * k * lean.x + 0.09 * k * Math.sin(t * 1.6 - n * 0.7)); });
        wings.forEach((w, n) => { const s = n ? 1 : -1; w.rotation.set(0, s * (0.42 + 0.35 * h + 0.55 * beat), 0); w.children.forEach((c, k) => { c.rotation.z = c.userData.turn + s * (0.24 * beat * (1 + 0.2 * k) - 0.25 * h); }); });
        glass.uniforms.power.value = 0.85 + 0.15 * Math.sin(t * 3);
        show("eyes", happy ? "happy" : blink(t, 1.1)); show("mouth", talk ? speak(t) : "smile");
      },
    };
  }

  function pixel() {
    const root = new T.Group(), model = new T.Group(); model.position.set(0, -0.95, 0); root.add(model);
    pixelFaces ||= { eyes: kinds(["open", "half", "shut", "happy"], pixelEyes, -0.52, 0.52, 1.03, 1.51, 984), mouth: kinds(["smile", "small", "open"], pixelMouth, -0.17, 0.17, 0.93, 1.105, 1500) };
    const swing = new Swing(root); let on = null;
    const ready = load("pixel", model, pixelFaces).then((loaded) => { on = loaded; });
    return {
      group: root, ready,
      // Fewer layers of fur are faster. 1 shows all of them.
      soft(share) { if (on) on.fur.forEach((m, n) => { m.visible = share >= 1 || (n + 1) % Math.round(1 / Math.max(share, 0.12)) === 0; }); },
      // sit: 0 standing or flying to 1 sitting.
      pose({ t = 0, haste = 0, talk = false, look = 0, happy = false, wave = 0, sit = 0 }) {
        if (!on) return;
        const { bones: b, show } = on, h = haste, calm = 1 - h, lean = swing.step(t), up = Math.max(sit, wave);
        b.body.position.y = b.body.userData.at.y + 0.010 * Math.sin(t * 2.2) - 0.10 * up; b.body.rotation.set(-0.62 * up + 0.05 * Math.sin(t * 1.3) * calm + 0.06 * h * Math.sin(t * 6), 0, 0.04 * Math.sin(t * 1.6) * (1 - up));
        b.chest.rotation.set(-0.12 * up - 0.10 * h + 0.03 * Math.sin(t * 2.2), 0, 0);
        b.head.rotation.set(0.70 * up - 0.10 * h + 0.05 * Math.sin(t * 1.4) + (talk ? 0.05 * Math.sin(t * 8) : 0), look + 0.08 * Math.sin(t * 0.6), 0.09 * Math.sin(t * 0.8) + (talk ? 0.05 * Math.sin(t * 5) : 0));
        for (const [k, s, n] of [["L", 1, 0], ["R", -1, 1]]) {
          const swim = Math.sin(t * 6 + n * PI) * h, idle = Math.sin(t * 2.1 + n * 1.7) * calm * (1 - up);
          b["front" + k].rotation.set(0.62 * up - 1.05 * h + 0.22 * swim + 0.13 * idle, 0, s * 0.05); b["paw" + k].rotation.set(0.25 * calm * (1 - up) + 0.30 * h + 0.10 * idle, 0, 0);
          b["hind" + k].rotation.set(-0.62 * up + 0.80 * h - 0.22 * swim - 0.13 * idle, 0, s * (0.05 + 0.12 * up)); b["foot" + k].rotation.set(1.05 * up + 0.35 * h * (1 - up) + 0.12 * calm * (1 - up), 0, 0);
          const twitch = Math.max(0, Math.sin(t * 1.1 + n * 2.1) - 0.93) * 14;
          b["ear" + k].rotation.set(-0.38 * h, 0, -s * (0.16 * twitch * Math.sin(t * 40) * 0.5 + 0.10 * twitch + (happy ? 0.16 : 0)));
        }
        if (wave) { b.frontL.rotation.set(-0.6 * wave, 0, wave * (1.75 + 0.3 * Math.sin(t * 10))); b.pawL.rotation.set(0, 0, 0.35 * wave * Math.sin(t * 10 - 0.8)); }
        for (let n = 0; n < 6; n++) { const wag = Math.sin(t * (talk || happy ? 4.2 : 2.2) - n * 0.6); b["tail" + (n + 1)].rotation.set((n ? 0.10 : 0.35) * calm - 0.20 * h * (n < 3 ? 1 : -0.6) - 0.10 * lean.y + 0.05 * Math.sin(t * 1.3 - n * 0.5) + (n ? 0 : 0.45 * up), 0, 0.13 * wag - 0.16 * lean.x); }
        show("eyes", happy ? "happy" : blink(t, 0.4)); show("mouth", talk ? speak(t) : "smile");
      },
    };
  }

  window.NeuroPals = { nova, pixel };
})();
