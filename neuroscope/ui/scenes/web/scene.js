/*
 * Draws the scenes that neuroscope/visualization/scene_data.py describes.
 * It computes no results. Heights, colours, links and flashes all come from
 * the data. Everything is served by the app, so it works without internet.
 */
(() => {
  "use strict";
  const VERSION = new URL(document.currentScript.src).search;
  const $ = (id) => document.getElementById(id);
  const SKINS = {
    modern: { ramp: ["#10203A", "#0F4A96", "#257DE0", "#6AABF1", "#CCE3FD"], back: "#070C17",
      body: "#0C1A30", edge: "#2B4B7D", grid: "#1D3A66", core: "#081020", light: "#8FB4E8", sun: "#DCEBFF", name: "#A9BEDC" },
    lab: { ramp: ["#141C28", "#0F4A96", "#257DE0", "#6AABF1", "#DCEBFF"], back: "#07090D",
      body: "#121823", edge: "#3C516E", grid: "#2A3A52", core: "#080B10", light: "#AFC3E0", sun: "#F0F6FF", name: "#A9B6C8" },
    living: { ramp: ["#0A2C26", "#0B6150", "#12A583", "#5EDDB8", "#D6FFF1"], back: "#030F0D",
      body: "#0A2A25", edge: "#1F8D73", grid: "#17604F", core: "#04130F", light: "#7FE8CC", sun: "#E2FFF6", name: "#A8D6CA" },
  };
  let skin = SKINS.modern, stops = [];
  const LINK = { 1: "#EB6263", "-1": "#338CED" };
  const AMBER = "#FFB454", MARK = "#E76624";
  const FLASH_S = 0.16, MORPH_S = 7;

  const send = (type, more) =>
    window.parent.postMessage({ isStreamlitMessage: true, type, ...more }, "*");
  const failed = () =>
    send("streamlit:setComponentValue", { value: "no-webgl", dataType: "json" });

  let view = null, lastText = "", lastShape = "";
  window.addEventListener("message", (event) => {
    if (event.source !== window.parent || event.data.type !== "streamlit:render") return;
    const { data, height } = event.data.args;
    send("streamlit:setFrameHeight", { height });
    const text = JSON.stringify(data);
    if (text === lastText) return;            // a rerun that changed nothing
    lastText = text;
    dress(data.look);
    if (data.mode === "world" || data.mode === "lesson") { open(data); return; }
    const shape = JSON.stringify([data.mode, data.nodes.map((n) => [n.id, n.x, n.y, n.z, n.mark]),
      data.links, data.selected, data.hero, !!data.frames, !!data.replay]);
    try {
      if (view && shape === lastShape) view.update(data);
      else { if (view) view.dispose(); view = null; view = new View(data); }
      lastShape = shape;
    } catch (error) {
      console.warn("NeuroScope scene:", error);
      failed();
    }
  });

  // The 3D world and the lesson have their own files, which other pages do
  // not load.
  function open(data) {
    const world = data.mode === "world", name = world ? "NeuroWorld" : "NeuroLesson", file = world ? "world" : "lesson";
    const answer = (value) => send("streamlit:setComponentValue", { value, dataType: "json" });
    const show = () => {
      try {
        if (view) view.dispose();
        view = window.NeuroKit[file] = new window[name](data, answer);
      } catch (error) { console.warn("NeuroScope:", error); failed(); }
    };
    if (window[name]) { show(); return; }
    if (world) document.head.append(Object.assign(document.createElement("link"), { rel: "stylesheet", href: "world.css" + VERSION }));
    const fetch = (name, then) => document.head.append(Object.assign(document.createElement("script"), { src: name + ".js" + VERSION, onerror: failed, onload: then }));
    const draw = () => fetch(file, () => document.fonts.load("500 30px 'JetBrains Mono'").then(show, show));
    if (world) fetch("pals", draw); else draw();
  }

  function dress(name) {
    skin = SKINS[name] || SKINS.modern;
    stops = skin.ramp.map((hex, n) => [n / 4, new THREE.Color(hex)]);
    document.body.classList.toggle("living", skin === SKINS.living);
    document.body.classList.toggle("lab", skin === SKINS.lab);
  }
  function ramp(share, target) {
    const s = Math.min(1, Math.max(0, share || 0));
    let n = 1;
    while (n < stops.length - 1 && s > stops[n][0]) n++;
    const [a, low] = stops[n - 1], [b, high] = stops[n];
    return target.copy(low).lerp(high, (s - a) / (b - a));
  }
  const short = (v) => v === 0 ? "0" : Math.abs(v) >= 1000 ? Math.round(v).toLocaleString("en")
    : String(Number(v.toPrecision(3)));

  function textSprite(text, color, size, long = false) {
    const canvas = document.createElement("canvas"), pen = canvas.getContext("2d");
    const font = "500 30px 'JetBrains Mono', monospace";
    pen.font = font;
    canvas.width = long ? Math.ceil(pen.measureText(text).width) + 12 : 128; canvas.height = 48;
    pen.font = font;
    pen.textAlign = "center"; pen.textBaseline = "middle";
    pen.fillStyle = color;
    pen.fillText(text, canvas.width / 2, 25);
    const map = new THREE.CanvasTexture(canvas);
    map.colorSpace = THREE.SRGBColorSpace;
    const sprite = new THREE.Sprite(new THREE.SpriteMaterial({ map, transparent: true, depthWrite: false }));
    sprite.scale.set(size * canvas.width / 48, size, 1);
    return sprite;
  }

  window.NeuroKit = { textSprite, short };

  // One mesh for many tubes, so that hundreds of links stay fast.
  function joinTubes(curves, radius) {
    const position = [], index = [];
    for (const curve of curves) {
      const tube = new THREE.TubeGeometry(curve, 14, radius, 5);
      const base = position.length / 3;
      position.push(...tube.attributes.position.array);
      for (const i of tube.index.array) index.push(base + i);
      tube.dispose();
    }
    const joined = new THREE.BufferGeometry();
    joined.setAttribute("position", new THREE.BufferAttribute(new Float32Array(position), 3));
    joined.setIndex(index);
    return joined;
  }

  class View {
    constructor(data) {
      this.stage = $("stage");
      this.renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: "high-performance" });
      this.stage.replaceChildren(this.renderer.domElement);
      this.renderer.toneMapping = THREE.NoToneMapping;
      this.scene = new THREE.Scene();
      this.scene.background = new THREE.Color(skin.back);
      this.camera = new THREE.PerspectiveCamera(36, 1, 0.1, 100);
      this.controls = new THREE.OrbitControls(this.camera, this.renderer.domElement);
      Object.assign(this.controls, { enableDamping: true, dampingFactor: 0.08, minDistance: 4,
        maxDistance: 34, autoRotateSpeed: 0.55, zoomToCursor: false });
      // The wheel scrolls the page until the scene is in use.
      this.controls.enableZoom = false;
      this.scene.add(new THREE.AmbientLight(skin.light, 1.3));
      const sun = new THREE.DirectionalLight(skin.sun, 2.2);
      sun.position.set(4, 9, 5);
      this.scene.add(sun);

      this.still = matchMedia("(prefers-reduced-motion: reduce)").matches || !data.motion;
      this.stopped = new AbortController();
      this.build(data);
      this.connect();
      this.update(data);
      this.home();
      this.shown.set(this.goal);
      this.last = performance.now();
      this.slow = 0;
      this.wake();
      this.visible = true;
      this.watcher = new IntersectionObserver((seen) => {
        this.visible = seen[seen.length - 1].isIntersecting; this.last = performance.now();
      });
      this.watcher.observe(this.stage);
      this.loop = this.loop.bind(this);
      this.request = requestAnimationFrame(this.loop);
      // Labels are drawn again once their font has arrived.
      document.fonts.load("500 30px 'JetBrains Mono'").then(() => {
        if (!this.gone) { this.labels(); this.wake(); }
      });
    }

    // Places, scaled to a common size whatever the layout.
    build(data) {
      const nodes = data.nodes, count = nodes.length;
      this.mode = data.mode;
      this.base = []; this.up = [];
      let gap = 1;
      if (this.mode === "array") {
        const xs = nodes.map((n) => n.x), ys = nodes.map((n) => n.y);
        const mid = (v) => (Math.min(...v) + Math.max(...v)) / 2;
        const wide = Math.max(...xs) - Math.min(...xs), deep = Math.max(...ys) - Math.min(...ys);
        const scale = 7.7 / Math.max(wide, deep, 1);
        const [cx, cy] = [mid(xs), mid(ys)];
        for (const n of nodes) {
          this.base.push(new THREE.Vector3((n.x - cx) * scale, 0, (cy - n.y) * scale));
          this.up.push(new THREE.Vector3(0, 1, 0));
        }
        gap = Math.max(0.16, Math.min(1.1, scale));
        this.plate(wide * scale + 1.5, deep * scale + 1.5);
      } else if (this.mode === "head") {
        for (const n of nodes) {
          const r = Math.hypot(n.x, n.y), tilt = r * 1.45, turn = Math.atan2(n.y, n.x);
          const out = new THREE.Vector3(Math.sin(tilt) * Math.cos(turn), Math.cos(tilt), -Math.sin(tilt) * Math.sin(turn));
          this.up.push(out);
          this.base.push(out.clone().multiplyScalar(2.6));
        }
        gap = 0.62;
        this.skull();
      } else {
        const far = Math.max(1e-6, ...nodes.map((n) => Math.hypot(n.x, n.y, n.z)));
        for (const n of nodes) {
          this.base.push(new THREE.Vector3(n.x, n.z, -n.y).multiplyScalar(4 / far));
          this.up.push(new THREE.Vector3(0, 1, 0));
        }
        gap = 0.9;
      }
      this.gap = gap;
      this.tall = this.mode === "array" ? 2.7 : this.mode === "head" ? 1.35 : 0;
      this.goal = new Float32Array(count);
      this.shown = new Float32Array(count);
      this.flash = new Float32Array(count).fill(-9);
      this.pulse = new Float32Array(count).fill(-9);

      this.caps = new THREE.InstancedMesh(new THREE.SphereGeometry(1, 20, 14),
        new THREE.MeshBasicMaterial(), count);
      this.columns = new THREE.InstancedMesh(new THREE.CylinderGeometry(1, 1, 1, 12, 1, true),
        new THREE.MeshBasicMaterial({ transparent: true, opacity: 0.62, depthWrite: false }), count);
      this.columns.visible = this.tall > 0;
      for (const mesh of [this.caps, this.columns]) {
        mesh.frustumCulled = false;
        this.scene.add(mesh);
      }
      if (this.mode === "array") {
        this.rings = new THREE.InstancedMesh(new THREE.RingGeometry(0.2, 0.29, 28).rotateX(-Math.PI / 2),
          new THREE.MeshBasicMaterial({ side: THREE.DoubleSide }), count);
        this.rings.frustumCulled = false;
        this.scene.add(this.rings);
      }
      this.markers = new THREE.Group();
      this.links = new THREE.Group();
      this.names = new THREE.Group();
      this.scene.add(this.markers, this.links, this.names);
      this.data = data;
    }

    // The glass and contact pads of an electrode array.
    plate(wide, deep) {
      const body = new THREE.Mesh(new THREE.BoxGeometry(wide, 0.16, deep),
        new THREE.MeshStandardMaterial({ color: skin.body, metalness: 0.55, roughness: 0.42 }));
      body.position.y = -0.1;
      const edge = new THREE.LineSegments(new THREE.EdgesGeometry(body.geometry),
        new THREE.LineBasicMaterial({ color: skin.edge }));
      edge.position.copy(body.position);
      this.scene.add(body, edge);
      const spots = [];
      const along = (length, put) => {
        const many = Math.max(2, Math.round(length / 0.42));
        for (let n = 0; n < many; n++) put(-length / 2 + (n + 0.5) * length / many);
      };
      along(wide - 0.5, (x) => spots.push([x, deep / 2 - 0.17, 0], [x, 0.17 - deep / 2, 0]));
      along(deep - 0.9, (z) => spots.push([wide / 2 - 0.17, z, 1], [0.17 - wide / 2, z, 1]));
      const pads = new THREE.InstancedMesh(new THREE.BoxGeometry(0.17, 0.02, 0.24),
        new THREE.MeshStandardMaterial({ color: "#8A7447", metalness: 0.8, roughness: 0.38 }), spots.length);
      const o = new THREE.Object3D();
      spots.forEach(([x, z, side], n) => {
        o.position.set(x, -0.01, z); o.rotation.y = side ? Math.PI / 2 : 0; o.updateMatrix();
        pads.setMatrixAt(n, o.matrix);
      });
      this.scene.add(pads);
    }

    // Lines of latitude and longitude, open below, and a nose for direction.
    skull() {
      const points = [];
      const at = (tilt, turn) => new THREE.Vector3(
        Math.sin(tilt) * Math.cos(turn), Math.cos(tilt), -Math.sin(tilt) * Math.sin(turn)).multiplyScalar(2.55);
      const line = (a, b) => points.push(a.x, a.y, a.z, b.x, b.y, b.z);
      for (let k = 1; k <= 7; k++) for (let n = 0; n < 72; n++)
        line(at(k * 0.24, n * Math.PI / 36), at(k * 0.24, (n + 1) * Math.PI / 36));
      for (let k = 0; k < 24; k++) for (let n = 0; n < 14; n++)
        line(at(n * 0.12, k * Math.PI / 12), at((n + 1) * 0.12, k * Math.PI / 12));
      const tip = new THREE.Vector3(0, -0.05, -3.05);
      for (const side of [-0.13, 0.13]) line(at(1.5, Math.PI / 2 + side), tip);
      line(at(1.25, Math.PI / 2), tip);
      const shape = new THREE.BufferGeometry();
      shape.setAttribute("position", new THREE.BufferAttribute(new Float32Array(points), 3));
      this.scene.add(new THREE.LineSegments(shape,
        new THREE.LineBasicMaterial({ color: skin.grid, transparent: true, opacity: 0.75 })));
      // Hides the far side, so that the electrodes in front stay readable.
      this.scene.add(new THREE.Mesh(new THREE.SphereGeometry(2.5, 40, 28), new THREE.MeshBasicMaterial({ color: skin.core })));
    }

    clear(group) {
      for (const part of [...group.children]) {
        group.remove(part);
        part.geometry?.dispose(); part.material.map?.dispose(); part.material.dispose();
      }
    }

    labels() {
      this.clear(this.names);
      if (this.data.nodes.length > 128) return;
      const size = this.mode === "array" ? Math.max(0.2, 0.3 * this.gap) : this.mode === "head" ? 0.24 : 0.22;
      for (const n of this.data.nodes) this.names.add(textSprite(n.id, n.mark ? "#FFB88F" : skin.name, size));
    }

    size(share) {     // radius of a cap
      return this.mode === "network" ? (0.1 + 0.2 * Math.sqrt(Math.max(0, share))) * Math.min(1, Math.sqrt(24 / this.base.length))
        : (this.mode === "head" ? 0.1 : 0.15 * this.gap);
    }

    tip(i, value, out) {
      return out.copy(this.base[i]).addScaledVector(this.up[i], this.tall * value + (this.tall ? 0.09 : 0));
    }

    drawLinks() {
      this.clear(this.links);
      const groups = new Map(), a = new THREE.Vector3(), b = new THREE.Vector3();
      for (const [i, j, level, sign] of this.data.links || []) {
        this.tip(i, this.goal[i], a); this.tip(j, this.goal[j], b);
        const middle = a.clone().add(b).multiplyScalar(0.5);
        if (this.mode === "array") middle.y += 0.35 + 0.28 * a.distanceTo(b);
        const key = sign + ":" + level;
        if (!groups.has(key)) groups.set(key, []);
        groups.get(key).push(new THREE.QuadraticBezierCurve3(a.clone(), middle, b.clone()));
      }
      for (const [key, curves] of groups) {
        const [sign, level] = key.split(":").map(Number);
        this.links.add(new THREE.Mesh(joinTubes(curves, 0.007 + 0.0055 * level),
          new THREE.MeshBasicMaterial({ color: LINK[sign], transparent: true, opacity: 0.2 + 0.13 * level, depthWrite: false })));
      }
    }

    drawMarks() {
      this.clear(this.markers);
      this.data.nodes.forEach((n, i) => {
        if (!n.mark && i !== this.data.selected) return;
        const ring = new THREE.Mesh(
          this.mode === "network" ? new THREE.TorusGeometry(0.42, 0.022, 10, 48)
            : new THREE.TorusGeometry(0.42 * this.gap, 0.03, 10, 48).rotateX(Math.PI / 2),
          new THREE.MeshBasicMaterial({ color: n.mark === "stimulated" ? AMBER : MARK }));
        ring.position.copy(this.base[i]);
        ring.userData.face = this.mode === "network";
        if (this.mode === "head") {      // flat on the skin
          ring.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), this.up[i]);
          ring.position.addScaledVector(this.up[i], 0.03);
        }
        this.markers.add(ring);
      });
    }

    update(data) {
      this.data = data;
      this.top = data.maximum > 0 ? data.maximum : 1;
      this.values = data.nodes.map((n) => n.v);
      this.setGoal(this.values);
      this.drawLinks(); this.drawMarks();
      if (!this.names.children.length) this.labels();
      this.replay = data.replay || null;
      this.frames = data.frames || null;
      this.span = this.replay ? [this.replay.start, this.replay.end]
        : this.frames ? [0, this.frames.times.length - 1] : null;
      if (this.span && !(this.time >= this.span[0] && this.time < this.span[1])) this.seek(this.span[0]);
      if (this.playing === undefined) this.playing = !!this.replay && !this.still;
      if (this.turning === undefined) this.turning = !!data.rotate && !this.still;
      this.speed = this.speed || 1;

      $("title").textContent = data.hero ? "" : data.title || "";
      this.stage.setAttribute("aria-label", `${data.title || "Scene"}. ${data.label}, ${data.nodes.length} electrodes.`);
      $("hero").hidden = !data.hero;
      if (data.hero) {
        $("hero").querySelector("h2").textContent = data.hero.title;
        $("hero").querySelector("p").textContent = data.hero.text;
      }
      $("legend").hidden = !!data.hero && innerWidth < 620;
      $("legend").querySelector("b").textContent = data.label;
      $("high").textContent = short(this.top); $("low").textContent = "0";
      this.panel(); this.wake();
    }

    setGoal(values) { values.forEach((v, i) => { this.goal[i] = Math.max(0, v / this.top); }); }

    panel() {
      const timed = !!this.span;
      for (const id of ["play", "seek", "clock"]) $(id).hidden = !timed;
      $("speed").hidden = !this.replay;
      $("play").textContent = this.playing ? "Pause" : "Play";
      $("speed").textContent = this.speed + "x";
      $("turn").setAttribute("aria-pressed", String(this.turning));
      this.controls.autoRotate = this.turning;
    }

    seek(time) {
      this.time = time;
      this.flash.fill(-9); this.pulse.fill(-9);
      if (this.replay) {
        const spikes = this.replay.spikes;
        this.next = spikes.findIndex((s) => s[0] >= time);
        if (this.next < 0) this.next = spikes.length;
        this.nextPulse = this.replay.pulses.findIndex((t) => t >= time);
        if (this.nextPulse < 0) this.nextPulse = this.replay.pulses.length;
      }
    }

    advance(step) {
      if (!this.span) return;
      if (this.playing) {
        this.time += this.replay ? step * this.speed : step * 10;       // ten frames a second
        if (this.time >= this.span[1] + (this.replay ? 0 : 0.99)) this.seek(this.span[0]);
      }
      if (this.replay) {
        const { spikes, pulses } = this.replay;
        for (; this.next < spikes.length && spikes[this.next][0] <= this.time; this.next++)
          this.flash[spikes[this.next][1]] = this.clock;
        for (; this.nextPulse < pulses.length && pulses[this.nextPulse] <= this.time; this.nextPulse++)
          this.data.nodes.forEach((n, i) => { if (n.mark === "stimulated") this.pulse[i] = this.clock; });
        $("clock").textContent = this.time.toFixed(2) + " s";
      } else {
        const n = Math.min(this.frames.times.length - 1, Math.max(0, Math.floor(this.time)));
        this.values = this.frames.values[n];
        this.setGoal(this.values);
        $("clock").textContent = this.frames.times[n].toFixed(2) + " s";
      }
      if (document.activeElement !== $("seek") || this.playing) {
        const length = this.span[1] - this.span[0] || 1;
        $("seek").value = Math.min(1000, 1000 * (this.time - this.span[0]) / length);
      }
    }

    connect() {
      const on = (target, name, run, more) =>
        target.addEventListener(name, run, { signal: this.stopped.signal, ...more });
      const canvas = this.renderer.domElement;
      on($("play"), "click", () => { this.playing = !this.playing; this.panel(); this.wake(); });
      on($("seek"), "input", (e) => {
        this.playing = false;
        this.seek(this.span[0] + e.target.value / 1000 * (this.span[1] - this.span[0]));
        this.panel(); this.wake();
      });
      on($("speed"), "click", () => {
        this.speed = { 1: 0.5, 0.5: 0.25, 0.25: 0.1, 0.1: 1 }[this.speed]; this.panel(); this.wake();
      });
      on($("turn"), "click", () => { this.turning = !this.turning; this.panel(); this.wake(); });
      on($("home"), "click", () => { this.home(); this.wake(); });
      on(canvas, "dblclick", () => { this.home(); this.wake(); });
      on(canvas, "pointerdown", () => { this.controls.enableZoom = true; this.turning = false; this.panel(); });
      on(canvas, "pointerleave", () => { this.controls.enableZoom = false; $("tip").hidden = true; });
      on(canvas, "pointermove", (e) => this.point(e));
      on(canvas, "webglcontextlost", failed);
      on(window, "resize", () => this.wake());
      this.controls.addEventListener("change", () => this.wake());
    }

    point(event) {
      const box = this.stage.getBoundingClientRect();
      const at = new THREE.Vector2((event.clientX - box.left) / box.width * 2 - 1, 1 - (event.clientY - box.top) / box.height * 2);
      const ray = new THREE.Raycaster();
      ray.setFromCamera(at, this.camera);
      let best = -1, near = 0.32 * Math.max(0.6, this.gap);
      const spot = new THREE.Vector3(), foot = new THREE.Vector3();
      this.base.forEach((base, i) => {
        this.tip(i, this.shown[i], spot);
        if (this.mode === "head" && spot.dot(this.camera.position) < 0) return;   // far side
        const reach = Math.min(Math.sqrt(ray.ray.distanceSqToPoint(spot)),
          this.tall ? Math.sqrt(ray.ray.distanceSqToSegment(base, spot, foot)) : 9);
        if (reach < near) { near = reach; best = i; }
      });
      const tip = $("tip");
      tip.hidden = best < 0;
      if (best < 0) return;
      const name = this.mode === "head" ? "Electrode " : "Channel ", mark = this.data.nodes[best].mark;
      tip.textContent = `${name}${this.data.nodes[best].id}${mark ? ` (${mark})` : ""}  ${this.data.label}: ${short(this.values[best])}`;
      tip.style.left = Math.min(event.clientX + 14, innerWidth - tip.offsetWidth - 8) + "px";
      tip.style.top = Math.max(8, event.clientY - 34) + "px";
    }

    home() {
      this.controls.target.set(0, 0, 0);
      if (this.mode === "head") {
        // From behind and above, because the back of the head matters here.
        this.camera.position.set(-4.1, 6.4, 10.8);
      } else if (this.mode === "array") {
        this.controls.target.set(0, 0.5, 0);
        this.camera.position.set(5.6, 7.2, 10.2);
      } else this.camera.position.set(6.5, 4.5, 11);
      this.controls.update();
      if (this.mode !== "head") this.frame();
    }

    // Moves back until everything fits between the title and the buttons.
    frame() {
      const points = [];
      const reach = 0.8 + this.gap * 0.4;
      this.base.forEach((base, i) => {
        if (this.mode === "network") {
          const r = Math.hypot(base.x, base.z) + 0.3;      // also while it rotates
          const side = new THREE.Vector3(1, 0, 0).applyQuaternion(this.camera.quaternion);
          for (const x of [-r, r]) for (const y of [-0.3, 0.3])
            points.push(side.clone().multiplyScalar(x).setY(base.y + y));
        }
        else for (const x of [-reach, reach]) for (const z of [-reach, reach])
          points.push(base.clone().add(new THREE.Vector3(x, 0, z)));
        points.push(this.tip(i, 1, new THREE.Vector3()));
      });
      const bar = 1 - 110 / Math.max(220, this.high || 500), spot = new THREE.Vector3();
      const way = this.camera.position.clone().sub(this.controls.target).normalize();
      for (let far = 7; far < 33; far += 0.4) {
        this.camera.position.copy(this.controls.target).addScaledVector(way, far);
        this.camera.updateMatrixWorld();
        if (points.every((p) => {
          spot.copy(p).project(this.camera);
          return Math.abs(spot.x) < 0.95 && spot.y < 0.86 && spot.y > -bar;
        })) break;
      }
      this.controls.update();
    }

    wake() { this.until = performance.now() + 900; }

    fit() {
      const wide = this.stage.clientWidth, high = this.stage.clientHeight;
      if (wide < 2 || high < 2) return false;
      if (wide !== this.wide || high !== this.high) {
        const first = !this.wide;
        this.wide = wide; this.high = high;
        const ratio = this.simple ? 1 : Math.min(devicePixelRatio || 1, 1.75);
        this.renderer.setPixelRatio(ratio); this.renderer.setSize(wide, high, false);
        this.camera.aspect = wide / high;
        if (this.data.hero) {
          // Leaves room for the words: beside them, or below on a phone.
          if (wide > 620) this.camera.setViewOffset(wide, high, -wide * 0.2, 0, wide, high);
          else this.camera.setViewOffset(wide, high, 0, -high * 0.2, wide, high);
        }
        this.camera.updateProjectionMatrix();
        if (first) this.home();
      }
      return true;
    }

    loop(now) {
      if (this.gone) return;
      this.request = requestAnimationFrame(this.loop);
      if (!this.visible || document.hidden || !this.fit()) { this.last = now; return; }
      const morphing = this.data.hero && !this.still;
      if (!(this.playing && this.span) && !this.turning && !morphing && now > this.until) { this.last = now; return; }
      const gone = (now - this.last) / 1000;
      const step = Math.min(0.1, gone);
      this.last = now;
      this.clock = now / 1000;
      // On a slow computer, draw fewer pixels.
      this.slow = gone > 0.045 ? this.slow + 1 : Math.max(0, this.slow - 1);
      if (this.slow > 45 && !this.simple) { this.simple = true; this.wide = 0; }

      this.advance(step);
      this.controls.update();
      this.paint(step, morphing);
      this.renderer.render(this.scene, this.camera);
    }

    paint(step, morphing) {
      const o = new THREE.Object3D(), color = new THREE.Color(), hot = new THREE.Color("#FFFFFF");
      const amber = new THREE.Color(AMBER), Y = new THREE.Vector3(0, 1, 0), tip = new THREE.Vector3();
      let part = 1;
      if (this.data.hero) {
        if (morphing) {
          this.phase = ((this.phase ?? 0.5) + step / MORPH_S / 2) % 1;
          const wave = 0.5 - 0.5 * Math.cos(2 * Math.PI * this.phase);
          part = wave * wave * (3 - 2 * wave);
        }
        $("hero-state").querySelector("i").style.setProperty("--on", Math.round(part * 100) + "%");
        $("hero-state").querySelector("span").textContent = part < 0.5 ? this.data.hero.low : this.data.hero.high;
      }
      const ease = this.still ? 1 : 1 - Math.exp(-step * (this.frames ? 16 : 7));
      for (let i = 0; i < this.base.length; i++) {
        this.shown[i] += (this.goal[i] * part - this.shown[i]) * ease;
        const v = this.shown[i];
        const spark = Math.max(0, 1 - (this.clock - this.flash[i]) / FLASH_S / 1.6);
        const jolt = Math.max(0, 1 - (this.clock - this.pulse[i]) / 0.3);
        const mark = this.data.nodes[i].mark;
        ramp(0.12 + 0.88 * v, color);
        this.tip(i, v, tip);

        if (this.tall) {
          const length = this.tall * v + 0.02;
          o.quaternion.setFromUnitVectors(Y, this.up[i]);
          o.position.copy(this.base[i]).addScaledVector(this.up[i], length / 2);
          const thin = this.mode === "head" ? 0.032 : 0.07 * this.gap;
          o.scale.set(thin, length, thin);
          o.updateMatrix(); this.columns.setMatrixAt(i, o.matrix); this.columns.setColorAt(i, color);
        }
        if (this.rings) {
          o.quaternion.identity(); o.position.copy(this.base[i]); o.position.y = 0.012;
          o.scale.setScalar(this.gap * (1 + 0.5 * jolt)); o.updateMatrix();
          this.rings.setMatrixAt(i, o.matrix);
          this.rings.setColorAt(i, jolt ? amber : color.clone().lerp(hot, 0.7 * spark).multiplyScalar(0.55 + 0.45 * spark));
        }
        color.lerp(jolt > 0 ? amber : hot, Math.max(spark, jolt));
        o.quaternion.identity(); o.position.copy(tip);
        o.scale.setScalar(this.size(v) * (1 + 0.4 * Math.max(spark, jolt))); o.updateMatrix();
        this.caps.setMatrixAt(i, o.matrix); this.caps.setColorAt(i, color);

        const name = this.names.children[i];
        if (name) {
          const lift = this.mode === "network" ? this.size(v) + 0.14 : 0.3 * Math.max(0.75, this.gap);
          name.position.copy(tip).addScaledVector(this.mode === "network" ? Y : this.up[i], lift);
          name.visible = this.mode !== "head" || !!mark;
        }
      }
      for (const mesh of [this.caps, this.columns, this.rings]) if (mesh) {
        mesh.instanceMatrix.needsUpdate = true;
        if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
      }
      for (const ring of this.markers.children) if (ring.userData.face) ring.quaternion.copy(this.camera.quaternion);
    }

    dispose() {
      this.gone = true;
      cancelAnimationFrame(this.request);
      this.stopped.abort(); this.watcher.disconnect(); this.controls.dispose();
      this.scene.traverse((part) => {
        part.geometry?.dispose(); part.material?.map?.dispose(); part.material?.dispose();
      });
      this.renderer.dispose();
      this.renderer.domElement.remove();
    }
  }

  send("streamlit:componentReady", { apiVersion: 1 });
})();
