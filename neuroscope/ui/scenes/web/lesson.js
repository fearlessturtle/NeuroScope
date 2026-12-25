/*
 * A simulated network plays a game: the array on the left, the game on the
 * right. Pulses, spikes, moves, outcomes and the strength of each connection
 * come from neuroscope/core/teaching.py. Nothing is computed here.
 */
(() => {
  "use strict";
  const T = THREE, V = (x, y, z) => new T.Vector3(x, y, z);
  const BLUE = "#3F93FF", PALE = "#BFDCFF", GRAY = "#5D6B7E", AMBER = "#FFB454", BACK = "#07090D";
  const GAP = 0.86, CHIP = -4.3, GAME = 4.5;
  const { textSprite } = window.NeuroKit;
  const make = (tag, text, more = {}) => Object.assign(document.createElement(tag), { textContent: text, ...more });

  class Lesson {
    constructor(data) {
      this.data = data; this.when = "after"; this.at = 0; this.speed = 1; this.playing = data.motion; this.good = this.bad = 0;
      this.flash = new Float32Array(64); this.jolt = 0; this.kind = 0;
      document.body.classList.add("lesson");
      this.renderer = new T.WebGLRenderer({ antialias: true, powerPreference: "high-performance" });
      const stage = document.getElementById("stage"); stage.replaceChildren(this.renderer.domElement);
      this.scene = new T.Scene(); this.scene.background = new T.Color(BACK);
      this.camera = new T.PerspectiveCamera(36, 1, 0.1, 100); this.camera.position.set(0, 8.6, 16.5);
      this.controls = new T.OrbitControls(this.camera, this.renderer.domElement);
      Object.assign(this.controls, { enableDamping: true, enableZoom: false, enablePan: false, minPolarAngle: 0.3, maxPolarAngle: 1.5, minAzimuthAngle: -0.8, maxAzimuthAngle: 0.8 });
      this.controls.target.set(0, 1.3, 0);
      this.scene.add(new T.HemisphereLight("#CFE0FF", "#0A0F18", 1.6)); const sun = new T.DirectionalLight("#FFFFFF", 1.6); sun.position.set(3, 9, 6); this.scene.add(sun);
      this.scene.add(new T.GridHelper(40, 40, "#1B2432", "#11171F").translateY(-0.6));
      this.chip(); this.board(); this.controlsBar(); this.pick("before");
      this.last = performance.now(); this.visible = true;
      this.watcher = new IntersectionObserver((seen) => { this.visible = seen[seen.length - 1].isIntersecting; }); this.watcher.observe(stage);
      this.loop = this.loop.bind(this); this.request = requestAnimationFrame(this.loop);
    }

    label(text, x, y, z, size = 0.42, color = PALE) { const s = textSprite(text, color, size, true); s.position.set(x, y, z); this.scene.add(s); return s; }

    chip() {
      const d = this.data, spot = (c) => V(CHIP + (Math.floor(c / 8) - 3.5) * GAP, 0, (c % 8 - 3.5) * GAP);
      this.spots = Array.from({ length: 64 }, (_, c) => spot(c));
      const plate = new T.Mesh(new T.BoxGeometry(8.3 * GAP, 0.24, 8.3 * GAP), new T.MeshStandardMaterial({ color: "#121823", metalness: 0.7, roughness: 0.4 })); plate.position.set(CHIP, -0.2, 0);
      const edge = new T.LineSegments(new T.EdgesGeometry(plate.geometry), new T.LineBasicMaterial({ color: "#3C516E" })); edge.position.copy(plate.position); this.scene.add(plate, edge);
      this.role = Array(64).fill(0); d.sense.forEach((c) => { this.role[c] = 1; }); d.groups.flat().forEach((c) => { this.role[c] = 2; });
      this.caps = new T.InstancedMesh(new T.CylinderGeometry(0.24, 0.27, 0.16, 24), new T.MeshBasicMaterial(), 64); this.caps.frustumCulled = false; this.scene.add(this.caps);
      this.label("1  sees", this.spots[8].x, 0.75, -4.0 * GAP); this.label("2  fires", this.spots[40].x, 0.75, -4.0 * GAP);
      this.links = []; this.middle = d.groups.map((g) => g.reduce((sum, c) => sum.add(this.spots[c]), V(0, 0, 0)).divideScalar(g.length));
      d.sense.forEach((c, s) => d.groups.forEach((_, m) => {
        const a = this.spots[c], b = this.middle[m], curve = new T.QuadraticBezierCurve3(a.clone().setY(0.1), a.clone().lerp(b, 0.5).setY(1.5), b.clone().setY(0.1));
        const mesh = new T.Mesh(new T.TubeGeometry(curve, 24, 0.035, 6), new T.MeshBasicMaterial({ color: BLUE, transparent: true, depthWrite: false })); this.scene.add(mesh); this.links.push({ mesh, s, m });
      }));
      this.names = d.moves.map((name, m) => this.label(name, CHIP + 4.7 * GAP + 0.35, 0.1, this.middle[m].z, 0.4));
    }

    board() {
      const d = this.data, g = this.game = new T.Group(); g.position.set(GAME, 2.4, 0); g.rotation.x = -0.12; this.scene.add(g);
      const back = new T.Mesh(new T.BoxGeometry(6.6, 5.6, 0.16), new T.MeshStandardMaterial({ color: "#0D131D", metalness: 0.4, roughness: 0.6 })); back.position.z = -0.12;
      this.frame = new T.LineSegments(new T.EdgesGeometry(new T.BoxGeometry(6.6, 5.6, 0.5)), new T.LineBasicMaterial({ color: BLUE })); g.add(back, this.frame);
      const add = (shape, color, x = 0, y = 0, z = 0.1) => { const m = new T.Mesh(shape, new T.MeshBasicMaterial({ color })); m.position.set(x, y, z); g.add(m); return m; };
      this.label("3  moves", GAME, 5.75, 0);
      if (d.game === "Double slit") this.slits(g, add);
      else if (d.game === "Unlock the qubit") this.qubit(g, add);
      else if (d.game === "Find the food" || d.game === "Navigation") {
        const n = d.size, step = 5 / n, X = (v) => (v - (n - 1) / 2) * step, walker = add(new T.ConeGeometry(0.22, 0.56, 4), BLUE), food = add(new T.IcosahedronGeometry(0.2, 1), AMBER), eaten = [];
        for (let x = 0; x < n; x++) for (let y = 0; y < n; y++) add(new T.PlaneGeometry(step * 0.94, step * 0.94), (x + y) % 2 ? "#141C28" : "#18212F", X(x), X(y), 0);
        for (const [x, y] of d.walls || []) add(new T.BoxGeometry(step * 0.94, step * 0.94, 0.4), GRAY, X(x), X(y), 0.2);
        this.draw = (a, b, s) => {
          const far = Math.abs(a[0] - b[0]) + Math.abs(a[1] - b[1]) > 1 ? 0 : s; let turn = b[2] - a[2]; if (turn === 3) turn = -1; if (turn === -3) turn = 1;
          walker.position.set(X(a[0] + (b[0] - a[0]) * far), X(a[1] + (b[1] - a[1]) * far), 0.16); walker.rotation.z = -(a[2] + turn * s) * Math.PI / 2; food.position.set(X(a[3]), X(a[4]), 0.16); food.rotation.y += 0.03;
        };
      } else {
        const round = [[0, 1], [1, 1], [1, 0], [1, -1], [0, -1], [-1, -1], [-1, 0], [-1, 1]], dots = round.map(([x, y]) => add(new T.BoxGeometry(1.1, 1.1, 0.2), GRAY, x * 1.3 , y * 1.3 + 0.35));
        const said = d.moves.map((name, m) => { const s = textSprite(name, PALE, 0.42, true); s.position.set((m - 1) * 2, -2.35, 0.3); g.add(s); return s; });
        this.draw = (a, b, s, now) => { dots.forEach((m, n) => m.material.color.set(a[n] ? PALE : "#1B2535")); said.forEach((m, n) => { m.material.opacity = n === now.move ? 1 : 0.25; m.material.color.set(n === now.move ? (now.outcome > 0 ? "#FFFFFF" : AMBER) : "#FFFFFF"); }); };
      }
    }

    text(group, words, x, y, size = 0.34, color = PALE) { const s = textSprite(words, color, size, true); s.position.set(x, y, 0.3); group.add(s); return s; }

    slits(g, add) {
      const Y = (v) => v * 1.95, WALL = -1.35, SCREEN = 0.75, BINS = 40, FREE = 1.05, KNOWN = 2.15, WIDE = 0.95, many = this.data.frames.after[0].game.length - 1;
      add(new T.ConeGeometry(0.2, 0.5, 16), GRAY, -2.85, 0).rotation.z = -Math.PI / 2;
      [[1.45, 1.35], [0, 0.42], [-1.45, 1.35]].forEach(([y, h]) => add(new T.BoxGeometry(0.12, h, 0.4), GRAY, WALL, y * 0.8));
      add(new T.BoxGeometry(0.06, 4.1, 0.4), PALE, SCREEN, 0);
      const waves = [0, 1, 2, 3].flatMap((n) => [0.36, -0.36].map((y) => { const m = add(new T.RingGeometry(0.97, 1, 40, 1, -Math.PI / 2, Math.PI), BLUE, WALL, y, 0.02); m.material.transparent = true; return { m, n }; }));
      const eye = add(new T.TorusGeometry(0.2, 0.05, 10, 28), GRAY, WALL + 0.45, 0, 0.3), pupil = add(new T.CircleGeometry(0.09, 20), GRAY, WALL + 0.45, 0, 0.3);
      const dots = Array.from({ length: many }, () => add(new T.SphereGeometry(0.075, 12, 8), "#FFFFFF", SCREEN, 0, 0.3));
      const bars = [[FREE, BLUE], [KNOWN, AMBER]].map(([x, color]) => Array.from({ length: BINS }, (_, n) => { const m = add(new T.PlaneGeometry(1, 4 / BINS * 0.85), color, x, Y((n + 0.5) / BINS * 2 - 1), 0.05); m.userData.x = x; return m; }));
      this.text(g, "electrons", -2.6, -0.75, 0.3); this.text(g, "two slits", WALL, -2.4, 0.3); this.text(g, "screen", SCREEN, -2.4, 0.3);
      this.text(g, "not watched", FREE + 0.4, 2.45, 0.27); this.text(g, "watched", KNOWN + 0.45, 2.45, 0.27, AMBER);
      const seen = this.text(g, "path is watched", WALL + 0.1, 2.45, 0.3, AMBER), unseen = this.text(g, "nobody watches", WALL + 0.1, 2.45, 0.3);
      const counts = [new Array(BINS).fill(0), new Array(BINS).fill(0)]; let landed = -1, last = null;
      this.clear = () => { counts.forEach((c) => c.fill(0)); landed = -1; last = null; };
      this.draw = (a, b, s) => {
        const watched = a[0], here = Math.min(many, Math.floor(s * (many + 1)));
        if (a !== last) { last = a; landed = 0; }
        for (; landed < here; landed++) counts[watched][Math.min(BINS - 1, Math.floor((a[landed + 1] + 1) / 2 * BINS))]++;
        dots.forEach((m, n) => { m.visible = n < here; m.position.y = Y(a[n + 1]); });
        const top = Math.max(6, ...counts[0], ...counts[1]);
        bars.forEach((set, w) => set.forEach((m, n) => { const v = counts[w][n] / top * WIDE; m.visible = v > 0; m.scale.x = v || 1; m.position.x = m.userData.x + v / 2; }));
        // The waves are a drawing. Watched, each electron comes from one slit only.
        waves.forEach(({ m, n }) => { const far = (s * 3 + n / 4) % 1; m.scale.setScalar(0.1 + far * 1.9); m.material.opacity = (watched ? 0.12 : 0.6) * (1 - far); });
        eye.material.color.set(watched ? AMBER : "#2A3546"); pupil.material.color.set(watched ? AMBER : "#2A3546"); seen.visible = !!watched; unseen.visible = !watched;
      };
    }

    // One qubit as an arrow. Turning is sure, measuring is a throw of dice.
    qubit(g, add) {
      const R = 1.75, X = -0.9, chance = this.data.up_chance, at = (k) => Math.PI / 2 - k * Math.PI / 4;
      const ring = add(new T.TorusGeometry(R, 0.025, 8, 80), GRAY, X, 0); ring.material.color.set("#3C516E");
      for (let k = 0; k < 8; k++) add(new T.CircleGeometry(0.06, 16), PALE, X + R * Math.cos(at(k)), R * Math.sin(at(k)));
      const arrow = new T.Group(), shaft = new T.Mesh(new T.BoxGeometry(0.09, 1.3, 0.09), new T.MeshBasicMaterial({ color: BLUE })), tip = new T.Mesh(new T.ConeGeometry(0.17, 0.4, 16), shaft.material);
      shaft.position.y = 0.65; tip.position.y = 1.45; arrow.add(shaft, tip); arrow.position.set(X, 0, 0.2); g.add(arrow);
      this.text(g, "up: opens", X, 2.3, 0.36); this.text(g, "down", X, -2.3, 0.36);
      const body = add(new T.BoxGeometry(0.75, 0.6, 0.3), GRAY, 2.1, 1.2), bow = add(new T.TorusGeometry(0.25, 0.06, 10, 24, Math.PI), GRAY, 2.1, 1.5);
      const full = 1.8, up = add(new T.PlaneGeometry(0.42, 1), BLUE, 1.7, 0), down = add(new T.PlaneGeometry(0.42, 1), "#39445A", 2.5, 0);
      this.text(g, "chance", 2.1, 0.55, 0.27); this.text(g, "up", 1.7, -2.3, 0.27); this.text(g, "down", 2.5, -2.3, 0.27);
      this.draw = (a, b, s, now) => {
        const ask = now.move === 1, asked = ask && s > 0.3, opened = asked && now.outcome > 0;
        let turn = a[0]; if (!ask) turn += (now.move - 1) * Math.min(1, s * 1.6); else if (asked) turn = opened ? 0 : 4;
        arrow.rotation.z = -turn * Math.PI / 4;
        shaft.material.color.set(asked ? (opened ? "#FFFFFF" : AMBER) : BLUE);
        const p = chance[((ask ? a[0] : Math.round(turn)) % 8 + 8) % 8];
        [[up, p], [down, 1 - p]].forEach(([m, v]) => { const h = Math.max(0.02, v * full); m.scale.y = h; m.position.y = -2 + h / 2; });
        body.material.color.set(opened ? "#FFFFFF" : asked ? AMBER : GRAY); bow.material.color.copy(body.material.color); bow.position.set(opened ? 2.4 : 2.1, opened ? 1.62 : 1.5, 0.1); bow.rotation.z = opened ? -0.5 : 0;
      };
    }

    controlsBar() {
      const bar = this.bar = make("div", "", { className: "lesson-bar" }), button = (text, run) => { const b = make("button", text, { type: "button", onclick: run }); bar.append(b); return b; };
      this.tabs = { before: button("Before the lesson", () => this.pick("before")), after: button("After the lesson", () => this.pick("after")) };
      this.play = button(this.playing ? "Pause" : "Play", () => { this.playing = !this.playing; this.play.textContent = this.playing ? "Pause" : "Play"; });
      this.fast = button("1x", () => { this.speed = { 1: 3, 3: 0.4, 0.4: 1 }[this.speed]; this.fast.textContent = this.speed + "x"; });
      this.score = make("output", ""); bar.append(this.score);
      this.tag = make("div", "SIMULATED NETWORK, NOT LIVING CELLS", { className: "lesson-tag" }); document.body.append(bar, this.tag);
    }

    pick(when) {
      this.when = when; this.at = 0; this.step = -1; this.good = this.bad = 0; this.tell(); this.clear?.();
      for (const [name, b] of Object.entries(this.tabs)) b.setAttribute("aria-pressed", String(name === when));
      this.strength = this.data.connections[when];
    }
    tell() { const all = this.good + this.bad; this.score.textContent = `${this.data.good_name} ${this.good}   ${this.data.bad_name} ${this.bad}` + (all ? `   ${Math.round(100 * this.good / all)}%` : ""); }

    enter(frame) {
      this.data.sense.forEach((c, n) => { if (frame.pulses[n] > 0) this.flash[c] = Math.min(1, 0.35 + frame.pulses[n] / 4); });
      this.data.groups.flat().forEach((c, n) => { if (frame.spikes[n]) this.flash[c] = Math.min(1, 0.3 + frame.spikes[n] / 5); });
      this.now = frame;
      if (frame.outcome) { this.kind = frame.outcome; this.jolt = 1; if (frame.outcome > 0) this.good++; else this.bad++; this.tell(); }
    }

    paint(dt) {
      const frames = this.data.frames[this.when];
      if (this.playing) this.at += dt * this.speed / this.data.step_s;
      if (this.at >= frames.length - 1) this.pick(this.when);
      const n = Math.floor(this.at); if (n !== this.step) { this.step = n; this.enter(frames[n]); }
      this.draw(frames[n].game, frames[n + 1].game, this.at - n, frames[n]);
      const o = new T.Object3D(), c = new T.Color(), white = new T.Color("#FFFFFF"), amber = new T.Color(AMBER), fade = Math.exp(-dt * 7);
      this.jolt *= Math.exp(-dt * 2.6);
      for (let k = 0; k < 64; k++) {
        this.flash[k] *= fade; let f = this.flash[k];
        c.set(["#232D3B", "#8496AE", "#1F5FB8"][this.role[k]]).lerp(white, f * 0.85);
        // Feedback: all electrodes together after a good move, a random mess after a bad one.
        if (this.jolt > 0.04) { const on = this.kind > 0 ? 0.5 + 0.5 * Math.cos(this.jolt * 22) : Math.random() < 0.35 ? 1 : 0; c.lerp(this.kind > 0 ? white : amber, on * this.jolt * 0.9); f += on * this.jolt * 0.6; }
        o.position.copy(this.spots[k]); o.scale.set(1, 1 + 3.2 * f, 1); o.updateMatrix(); this.caps.setMatrixAt(k, o.matrix); this.caps.setColorAt(k, c);
      }
      this.caps.instanceMatrix.needsUpdate = this.caps.instanceColor.needsUpdate = true;
      this.links.forEach(({ mesh, s, m }) => { const w = this.strength[s][m]; mesh.material.opacity = 0.05 + 0.75 * w * w * (0.35 + 0.65 * this.flash[this.data.sense[s]]); });
      this.names.forEach((s, m) => { s.material.opacity = this.now.move === m ? 1 : 0.35; });
      this.frame.material.color.set(BLUE).lerp(this.kind > 0 ? white : amber, Math.min(1, this.jolt * 1.4));
    }

    loop(time) {
      if (this.gone) return; this.request = requestAnimationFrame(this.loop);
      const dt = Math.min(0.1, Math.max(0, time - this.last) / 1000); this.last = time;
      const w = innerWidth, h = innerHeight; if (!this.visible || document.hidden || w < 2 || h < 2) return;
      if (w !== this.wide || h !== this.high) { this.wide = w; this.high = h; this.renderer.setPixelRatio(Math.min(devicePixelRatio || 1, 1.5)); this.renderer.setSize(w, h, false); this.camera.aspect = w / h; this.camera.fov = Math.min(80, 36 * Math.max(1, 1.75 / this.camera.aspect)); this.camera.updateProjectionMatrix(); }
      this.controls.update(); this.paint(dt); this.renderer.render(this.scene, this.camera);
    }

    dispose() {
      this.gone = true; cancelAnimationFrame(this.request); this.watcher.disconnect(); this.controls.dispose(); this.bar.remove(); this.tag.remove(); document.body.classList.remove("lesson");
      this.scene.traverse((o) => { o.geometry?.dispose(); o.material?.map?.dispose(); o.material?.dispose?.(); }); this.renderer.dispose(); this.renderer.domElement.remove();
    }
  }
  window.NeuroLesson = Lesson;
})();
