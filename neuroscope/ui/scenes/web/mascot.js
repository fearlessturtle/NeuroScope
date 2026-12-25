/*
 * Nova and Pixel on the pages outside the 3D world. Pixel greets you once on
 * each page, explains it when you click or rest the pointer on the cat, and
 * flies to the charts that the page shows. In quiet moments the cat circles
 * around Nova. The texts come from ui/pixel.py.
 */
const make = (tag, className, text) => Object.assign(document.createElement(tag), { className, textContent: text || "" });
const clamp = (v, a, b) => Math.min(Math.max(b, a), Math.max(a, v));
const kept = (store, key, value) => { try { if (value === undefined) return store.getItem(key); store.setItem(key, value); } catch { /* storage can be off */ } return null; };
const REST = 900, STAY = 14000, ROUND = 16000;

class Pals {
  constructor() {
    this.root = make("div"); this.root.id = "ns-pals";
    this.mark = make("div", "mark"); this.nova = make("div", "pal nova"); this.nova.setAttribute("aria-hidden", "true");
    this.pixel = make("button", "pal pixel"); this.pixel.type = "button"; this.pixel.setAttribute("aria-label", "Pixel the cat: explain this page"); this.pixel.title = "Click me and I explain this page";
    this.words = make("div", "words"); this.words.setAttribute("role", "status"); this.text = make("p");
    this.next = make("button", "strong", "Next"); this.quiet = make("button", "", "Quiet"); this.away = make("button", "", "Hide us"); this.call = make("button", "call", "Call Pixel");
    const row = make("div", "row"); row.append(this.next, this.quiet, this.away); this.words.append(make("b", "", "Pixel"), this.text, row);
    this.root.append(this.mark, this.nova, this.pixel, this.words, this.call); document.body.append(this.root);
    this.mark.hidden = this.words.hidden = true; this.lines = null; this.explained = new Set();
    this.off = new AbortController(); const on = (target, name, run, more) => target.addEventListener(name, run, { signal: this.off.signal, ...more });
    on(this.pixel, "click", () => this.ask()); on(this.next, "click", () => this.ask()); on(this.quiet, "click", () => this.hush());
    on(this.away, "click", () => { this.hush(); this.hide(true); }); on(this.call, "click", () => { this.hide(false); this.ask(); });
    on(this.pixel, "pointerenter", (e) => { if (e.pointerType !== "touch" && !this.lines) this.resting = setTimeout(() => { if (!this.lines) this.ask(); }, 350); });
    on(this.pixel, "pointerleave", () => clearTimeout(this.resting));
    on(document, "pointermove", (e) => this.over(e), { passive: true });
    on(document, "keydown", (e) => { if (e.key === "Escape" && this.lines) this.hush(); });
    on(window, "resize", () => this.lay()); on(document, "scroll", () => this.lay(), { capture: true, passive: true });
    this.hide(kept(localStorage, "ns-pals-hidden") === "1", true);
  }

  update(data) {
    const fresh = data.page !== this.data?.page; this.data = data;
    this.root.className = data.look + (data.motion ? "" : " still");
    this.films = data.films;
    clearInterval(this.rounds); this.rounds = setInterval(() => this.circle(), ROUND);
    this.film(this.nova, "nova-calm", 40); this.act();
    if (fresh) {
      this.hush(); clearTimeout(this.greeting);
      const seen = JSON.parse(kept(sessionStorage, "ns-pals-met") || "[]");
      if (!seen.includes(data.page) && !this.root.hidden && !this.hidden) this.greeting = setTimeout(() => {
        kept(sessionStorage, "ns-pals-met", JSON.stringify([...seen, data.page]));
        this.say([(seen.length ? "" : data.hello + " ") + data.lines[0], ...data.lines.slice(1)].map((text) => ({ text })), STAY); this.greets = true;
      }, 1400);
    }
    this.lay();
  }

  hide(on, first) { this.hidden = on; this.pixel.hidden = this.nova.hidden = on; if (on) this.settle(); this.call.hidden = !on; if (!first) kept(localStorage, "ns-pals-hidden", on ? "1" : "0"); }
  film(node, name, frames) {
    if (node.dataset.film === name) return; node.dataset.film = name;
    node.style.backgroundImage = `url("${this.films}${name}.webp?v=${this.data.version}")`;
    node.style.setProperty("--film", `${frames * 100}%`); this.size(node, frames);
  }
  size(node, frames = node.frames) { node.frames = frames; node.style.setProperty("--film", `${frames * (node.offsetWidth || 96)}px`); }
  act() {
    const fly = this.flying, talk = this.lines && performance.now() < this.until;
    this.pixel.classList.toggle("fly", !!fly); this.film(this.pixel, fly ? "pixel-fly" : talk ? "pixel-talk" : "pixel-calm", fly ? 16 : 40);
    clearTimeout(this.calmer); if (talk) this.calmer = setTimeout(() => this.act(), this.until - performance.now() + 30);
  }

  circle() {
    if (this.hidden || this.lines || this.flying || document.hidden || this.nova.offsetWidth === 0 || this.pixel.matches(":hover") || this.root.classList.contains("still") || matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    const box = this.nova.offsetWidth, cx = innerWidth - this.pixel.offsetWidth - box - 6 + box / 2, cy = innerHeight - box * 0.56 - 16, S = this.pixel.offsetWidth, from = [this.x + S / 2, this.y + S / 2], begin = performance.now(), LONG = 7600, TURNS = 2;
    this.flying = this.rounding = true; this.pixel.style.transition = "none"; this.act();
    const step = (now) => {
      if (!this.rounding) return;
      const t = (now - begin) / LONG; if (t >= 1 || this.lines) { this.settle(); return; }
      // It starts and ends at the cat's own place, on Nova's right.
      const a = 2 * Math.PI * TURNS * (t * t * (3 - 2 * t)), join = Math.min(1, 6 * t, 6 * (1 - t)), near = Math.sin(a), R = box * 0.86;
      const x = cx + Math.min(R, innerWidth - 8 - S / 2 - cx) * Math.cos(a), y = cy + box * 0.24 * near - box * 0.10 * Math.cos(a), k = join * join * (3 - 2 * join);
      this.pixel.style.zIndex = near < 0 ? "0" : "2";
      const size = 1 - (0.18 - 0.16 * near) * k; this.pixel.style.translate = `${from[0] + (x - from[0]) * k - S / 2}px ${from[1] + (y - from[1]) * k - S / 2}px`; this.pixel.style.scale = `${near < 0 ? -size : size} ${size}`;
      requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
  }
  settle() {
    if (!this.rounding) return;
    this.rounding = this.flying = false; this.pixel.style.zIndex = this.pixel.style.scale = ""; this.pixel.style.translate = `${this.x}px ${this.y}px`;
    requestAnimationFrame(() => { this.pixel.style.transition = ""; }); this.act();
  }

  things() {
    const found = [], add = (node, title) => {
      const name = (title || "").trim().toLowerCase(); if (!name) return;
      const hit = this.data.things.find(([start]) => name.startsWith(start)); if (!hit) return;
      const box = node.getBoundingClientRect(); if (box.width > 20 && box.height > 20) found.push({ node, title: title.trim(), text: hit[1] });
    };
    for (const t of document.querySelectorAll('[data-testid="stPlotlyChart"]')) add(t, t.querySelector(".gtitle")?.textContent);
    for (const t of document.querySelectorAll('[data-testid="stMetric"]')) add(t, t.querySelector('[data-testid="stMetricLabel"]')?.textContent);
    for (const t of document.querySelectorAll("iframe")) { try { const d = t.contentDocument; add(t, d.querySelector("#title")?.textContent || d.querySelector("#legend b")?.textContent); } catch { /* not ours */ } }
    return found;
  }
  visible(node) { const b = node.getBoundingClientRect(), middle = (b.top + b.bottom) / 2; return middle > 40 && b.top < innerHeight - 60; }
  about() {
    const told = new Set(), seen = this.things().filter((t) => this.visible(t.node) && !told.has(t.text) && told.add(t.text));
    return [...this.data.lines.map((text) => ({ text })), ...seen.slice(0, 6)];
  }
  // The pointer rests on a chart: Pixel explains it, once.
  over(e) {
    if (this.hidden || e.pointerType === "touch") return;
    const node = e.target.closest?.('[data-testid="stPlotlyChart"], [data-testid="stMetric"], iframe');
    if (node === this.under) return;
    this.under = node; clearTimeout(this.waiting);
    if (!node) return;
    this.waiting = setTimeout(() => {
      if (this.lines && !this.stay) return;
      const thing = this.things().find((t) => t.node === node);
      if (thing && !this.explained.has(thing.text)) this.say([thing], STAY);
    }, REST);
  }

  ask() {
    clearTimeout(this.resting); clearTimeout(this.greeting);
    if (!this.lines) { this.say(this.about()); return; }
    // By now the charts are there, so the greeting goes on with them.
    if (this.greets) { this.greets = false; this.lines = this.about(); }
    if (this.line < this.lines.length - 1) { this.line++; this.stay = 0; this.tell(); } else this.hush();
  }
  say(lines, stay = 0) { this.lines = lines; this.line = 0; this.stay = stay; this.greets = false; this.tell(); }
  tell() {
    const now = this.lines[this.line], last = this.line === this.lines.length - 1; if (now.title) this.explained.add(now.text);
    this.text.textContent = now.title ? `${now.title}: ${now.text}` : now.text;
    this.next.textContent = last ? "Got it" : "Next"; this.quiet.hidden = last; this.words.hidden = false;
    this.until = performance.now() + Math.min(5000, now.text.length * 45);
    clearTimeout(this.ending); if (this.stay) this.ending = setTimeout(() => this.hush(), this.stay);
    this.lay(true); this.act();
  }
  hush() { clearTimeout(this.ending); this.lines = null; this.words.hidden = true; this.lay(true); this.act(); }

  lay(move) {
    if (this.rounding) { if (!move) return; this.settle(); }
    const now = this.lines?.[this.line], node = now?.node, small = innerWidth <= 640, S = small ? 72 : 96, N = small ? 0 : 104;
    for (const n of [this.pixel, this.nova]) this.size(n);
    this.nova.style.transform = `translate(${innerWidth - S - N - 6}px, ${innerHeight - N - 16}px)`;
    let x = innerWidth - S - 18, y = innerHeight - S - 12, there = false;
    if (node?.isConnected && this.visible(node)) {
      const b = node.getBoundingClientRect(), top = Math.max(b.top, 8), low = Math.min(b.bottom, innerHeight - 8);
      this.mark.style.transform = `translate(${b.left - 5}px, ${top - 5}px)`; this.mark.style.width = `${b.width + 6}px`; this.mark.style.height = `${low - top + 6}px`;
      x = clamp(b.right - S * 0.6, 8, innerWidth - S - 8); y = clamp(top - S * 0.45, 8, innerHeight - S - 12); there = true;
    }
    this.mark.hidden = !there;
    if (this.x === undefined || (!move && !this.flying)) { this.pixel.style.transition = "none"; requestAnimationFrame(() => { this.pixel.style.transition = ""; }); }
    else if (Math.hypot(x - this.x, y - this.y) > 40 && !this.root.classList.contains("still")) {
      this.pixel.classList.toggle("flip", x > this.x); this.flying = true; clearTimeout(this.landing);
      this.landing = setTimeout(() => { this.flying = false; this.pixel.classList.remove("flip"); this.act(); }, 780);
    }
    this.x = x; this.y = y; this.pixel.style.translate = `${x}px ${y}px`;
    if (this.words.hidden) return;
    const w = this.words.offsetWidth, h = this.words.offsetHeight, above = y - h - 10, left = clamp(x + S * 0.5 - w * 0.75, 12, innerWidth - w - 12), below = above < 8;
    this.words.classList.toggle("below", below);
    this.words.style.transform = `translate(${left}px, ${below ? y + S + 8 : above}px)`; this.words.style.setProperty("--tail", `${clamp(x + S / 2 - left, 20, w - 20)}px`);
  }

  remove() { this.off.abort(); this.rounding = false; clearInterval(this.rounds); for (const t of [this.ending, this.waiting, this.resting, this.greeting, this.landing, this.calmer]) clearTimeout(t); this.root.remove(); }
}

export default function ({ data }) {
  clearTimeout(window.nsPalsLeave);
  if (!window.nsPals) window.nsPals = new Pals();
  window.nsPals.update(data);
  // On a change of page the next call follows at once. Otherwise they leave.
  return () => { window.nsPalsLeave = setTimeout(() => { window.nsPals?.remove(); window.nsPals = null; }, 400); };
}
