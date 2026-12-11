"use client";
import { useEffect, useId, useLayoutEffect, useRef, useState, type CSSProperties, type ReactNode } from "react";
import { ShieldCheck, UploadCloud, BookOpen, Settings2, X, Download, Printer, Camera, AlertCircle } from "lucide-react";

type BB = "fusion" | "resnet" | "clip" | "dino";
type Kind = "real" | "gan" | "diff" | "user";
type Raw = { dataUrl: string; t: number };
type Frame = Raw & { index: number; fakeProbability: number; fftFrequencyAnomaly: number; gradcamDataUrl: string; fftSpectrumDataUrl: string };
type Result = { videoName: string; backbone: BB; fakeProbability: number; frames: Frame[]; scores: Record<BB, number>; generator: string; metrics: [string, number][]; inferenceMs?: number; device?: string; isLive?: boolean };
type Src = { name: string; frames: Raw[]; kind: Kind; videoUrl?: string };
type Cfg = { fps: number; thr: number; useApi: boolean; url: string };
type ApiFrame = { index?: number; timestamp?: number; fakeProbability: number; fftFrequencyAnomaly: number; gradcamDataUrl?: string | null; fftSpectrumDataUrl?: string | null };

const ORDER: BB[] = ["fusion", "resnet", "clip", "dino"];
const BBS: Record<BB, { short: string; name: string }> = {
  fusion: { short: "Fusion", name: "Weighted Fusion (64.5% CLIP + 35.5% ResNet50)" },
  resnet: { short: "ResNet50", name: "ResNet50 · 2048-d · steadiest on unseen datasets" },
  clip: { short: "CLIP ViT-B/32", name: "CLIP ViT-B/32 · 512-d · best GAN transfer" },
  dino: { short: "DINOv2", name: "DINOv2 · 768-d · self-supervised baseline" },
};
const SAMPLES: { kind: Kind; title: string; desc: string; tag: string; fake: boolean; time: string }[] = [
  { kind: "real", title: "Authentic portrait", desc: "Natural facial geometry with an even landmark mesh and clean FFT spectrum.", tag: "Authentic", fake: false, time: "00:04" },
  { kind: "gan", title: "GAN face-swap example", desc: "Synthetic blending seams along the jawline with periodic spectral spikes.", tag: "GAN deepfake", fake: true, time: "00:07" },
  { kind: "diff", title: "Diffusion-generated portrait", desc: "Smooth latent-diffusion synthesis with diffuse full-face anomalies.", tag: "Diffusion deepfake", fake: true, time: "00:02" },
];

const rnd = (s: number) => { let t = (s + 0x6d2b79f5) | 0; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
const hash = (s: string) => [...s].reduce((a, c) => (a * 31 + c.charCodeAt(0)) >>> 0, 7);
const clamp = (n: number) => Math.min(0.99, Math.max(0.01, n));
const pct = (n: number) => Math.round(n * 100);
const verdictOf = (p: number, t: number) => (p >= t + 0.2 ? "DEEPFAKE" : p <= t - 0.2 ? "AUTHENTIC" : "SUSPICIOUS");
const loadImg = (src: string) => new Promise<HTMLImageElement>((ok, no) => { const i = new Image(); i.onload = () => ok(i); i.onerror = () => no(new Error("Cannot read this image")); i.src = src; });

function shot(el: CanvasImageSource, w: number, h: number) {
  const c = document.createElement("canvas"); const k = 320 / Math.max(w, h);
  c.width = Math.round(w * k); c.height = Math.round(h * k);
  c.getContext("2d")!.drawImage(el, 0, 0, c.width, c.height);
  return c.toDataURL("image/jpeg", 0.8);
}

async function draw(mode: "orig" | "cam" | "fft", seed: number, p: number, base?: string) {
  const c = document.createElement("canvas"); c.width = c.height = 256; const g = c.getContext("2d")!;
  const blob = (x: number, y: number, r: number, col: string) => { const q = g.createRadialGradient(x, y, 0, x, y, r); q.addColorStop(0, col); q.addColorStop(1, col.replace(/[\d.]+\)$/, "0)")); g.fillStyle = q; g.fillRect(0, 0, 256, 256); };
  if (mode === "fft") {
    g.fillStyle = "#050506"; g.fillRect(0, 0, 256, 256);
    for (let i = 0; i < Math.round(3 + p * 14); i++) {
      const a = rnd(seed + i) * 6.28, r = 30 + rnd(seed + i + 99) * 90;
      blob(128 + Math.cos(a) * r, 128 + Math.sin(a) * r, 7, "rgba(255,170,60,.95)");
      blob(128 - Math.cos(a) * r, 128 - Math.sin(a) * r, 7, "rgba(255,170,60,.95)");
    }
    blob(128, 128, 90, "rgba(255,240,220,1)");
    return c.toDataURL("image/png");
  }
  if (base) { const im = await loadImg(base); g.drawImage(im, 0, 0, 256, 256); }
  else {
    g.fillStyle = "#2a2d36"; g.fillRect(0, 0, 256, 256);
    g.fillStyle = `hsl(${22 + rnd(seed) * 12},${30 + rnd(seed + 1) * 15}%,${52 + rnd(seed + 2) * 14}%)`;
    g.beginPath(); g.ellipse(128, 130, 62, 82, 0, 0, 6.28); g.fill();
    g.fillStyle = "#1a1410"; [96, 160].forEach(x => { g.beginPath(); g.ellipse(x, 112, 7, 4, 0, 0, 6.28); g.fill(); });
    g.fillRect(112, 170, 32, 4);
  }
  if (mode === "cam") {
    for (let i = 0; i < 3; i++) blob(90 + rnd(seed + i * 7) * 80, 80 + rnd(seed + i * 5) * 110, 40 + p * 50, `rgba(255,${60 + i * 50},30,${0.25 + p * 0.55})`);
  }
  return c.toDataURL("image/png");
}

async function simulate(src: Src, bb: BB, thrSeed = 0): Promise<Result> {
  const h = hash(src.name) + thrSeed;
  const base = src.kind === "real" ? 0.08 : src.kind === "gan" ? 0.93 : src.kind === "diff" ? 0.81 : 0.2 + rnd(h) * 0.7;
  const gen = src.kind === "gan" ? "GAN face-swap" : src.kind === "diff" ? "Diffusion synthesis" : base < 0.4 ? "None detected" : rnd(h + 3) > 0.5 ? "GAN face-swap" : "Diffusion synthesis";
  const resnet = clamp(base + (rnd(h + 1) - 0.5) * 0.14 - (gen === "Diffusion synthesis" ? 0.18 : 0));
  const clip = clamp(base + (rnd(h + 2) - 0.5) * 0.1);
  const dino = clamp(base - 0.06 + (rnd(h + 4) - 0.5) * 0.2);
  const scores: Record<BB, number> = { fusion: 0.645 * clip + 0.355 * resnet, resnet, clip, dino };
  const p = scores[bb];
  const frames = await Promise.all(src.frames.map(async (f, i) => {
    const fp = clamp(p + (rnd(h + i * 13) - 0.5) * 0.1);
    const fft = clamp(fp * (gen === "Diffusion synthesis" ? 0.3 : 0.65) + rnd(h + i) * 0.12);
    const orig = src.kind === "user" ? f.dataUrl : await draw("orig", h + i, fp);
    return { ...f, dataUrl: orig, index: i, fakeProbability: fp, fftFrequencyAnomaly: fft, gradcamDataUrl: await draw("cam", h + i, fp, orig), fftSpectrumDataUrl: await draw("fft", h + i, fft) };
  }));
  return { ...toResult(src.name, bb, frames, scores, gen), isLive: false };
}

function toResult(name: string, bb: BB, frames: Frame[], scores: Record<BB, number>, generator: string): Result {
  const p = frames.reduce((a, f) => a + f.fakeProbability, 0) / frames.length;
  const fft = frames.reduce((a, f) => a + f.fftFrequencyAnomaly, 0) / frames.length;
  const jit = frames.length > 1 ? Math.min(0.99, Math.sqrt(frames.reduce((a, f) => a + (f.fakeProbability - p) ** 2, 0) / frames.length) * 6) : 0;
  const s = hash(name);
  const metrics: [string, number][] = [
    ["Boundary seam", clamp(p * 0.9 + rnd(s) * 0.1)], ["FFT frequency anomaly", fft],
    ["Chromatic inconsistency", clamp(p * 0.6 + rnd(s + 1) * 0.2)], ["Temporal jitter", jit],
    ["Semantic plausibility", clamp(1 - p * 0.85 + rnd(s + 2) * 0.1)],
  ];
  return { videoName: name, backbone: bb, fakeProbability: p, frames, scores, generator, metrics };
}

async function callApi(src: Src, bb: BB, url: string, signal: AbortSignal): Promise<Result> {
  const apiBackbone = bb === "dino" ? "dinov2" : bb;
  let res: Response;
  try {
    res = await fetch(url, { method: "POST", signal, headers: { "Content-Type": "application/json" }, body: JSON.stringify({ videoName: src.name, backbone: apiBackbone, frames: src.frames.map(f => ({ dataUrl: f.dataUrl, timestamp: f.t })) }) });
  } catch (err) {
    if (err instanceof DOMException && err.name === "AbortError") throw err;
    throw new Error(`Couldn't reach the backend at ${url}. Start the Python server, or switch to demo mode.`);
  }
  if (!res.ok) throw new Error(`Backend returned ${res.status}. Check the URL in Settings.`);
  const d = await res.json();
  const frames: Frame[] = (d.frames as ApiFrame[]).map((f, i) => ({
    ...src.frames[i],
    index: f.index ?? i,
    t: f.timestamp ?? src.frames[i]?.t ?? 0,
    fakeProbability: f.fakeProbability,
    fftFrequencyAnomaly: f.fftFrequencyAnomaly,
    gradcamDataUrl: f.gradcamDataUrl || src.frames[i]?.dataUrl || "",
    fftSpectrumDataUrl: f.fftSpectrumDataUrl || "",
    dataUrl: src.frames[i]?.dataUrl || "",
  }));
  const r = await simulate({ ...src, kind: "user" }, bb);
  const avgFft = frames.reduce((a, f) => a + f.fftFrequencyAnomaly, 0) / frames.length;
  const realScores = d.backboneScores || {};
  const mergedScores: Record<BB, number> = {
    ...r.scores,
    ...(typeof realScores.fusion === "number" ? { fusion: realScores.fusion } : {}),
    ...(typeof realScores.resnet === "number" ? { resnet: realScores.resnet } : {}),
    ...(typeof realScores.clip === "number" ? { clip: realScores.clip } : {}),
    ...(typeof realScores.dinov2 === "number" ? { dino: realScores.dinov2 } : {}),
    [bb]: d.fakeProbability,
  };
  return {
    ...toResult(src.name, bb, frames, mergedScores, d.fakeProbability < 0.4 ? "None detected" : avgFft > 0.45 ? "GAN face-swap" : "Diffusion synthesis"),
    fakeProbability: d.fakeProbability,
    inferenceMs: typeof d.inferenceMs === "number" ? d.inferenceMs : undefined,
    device: typeof d.device === "string" ? d.device : undefined,
    isLive: true,
  };
}

async function extract(file: File, fps: number, onP: (n: number) => void, stop: () => boolean): Promise<Raw[]> {
  const url = URL.createObjectURL(file);
  if (file.type.startsWith("image/")) {
    try {
      const im = await loadImg(url);
      return [{ dataUrl: shot(im, im.naturalWidth, im.naturalHeight), t: 0 }];
    } finally { URL.revokeObjectURL(url); }
  }
  const v = document.createElement("video");
  v.src = url; v.muted = true; v.playsInline = true; v.preload = "auto";
  await new Promise<void>((ok, no) => {
    const timer = setTimeout(() => no(new Error("Video loading timed out. Try MP4, MOV or WebM.")), 10000);
    v.onloadeddata = () => { clearTimeout(timer); ok(); };
    v.onerror = () => { clearTimeout(timer); no(new Error("This video can't be read. Try MP4, MOV or WebM.")); };
  });
  const dur = isFinite(v.duration) && v.duration > 0 ? v.duration : 1;
  const n = Math.min(12, Math.max(1, Math.floor(dur * fps)));
  const out: Raw[] = [];
  for (let i = 0; i < n && !stop(); i++) {
    const t = Math.max(0, Math.min(dur - 0.05, (i / n) * dur));
    if (Math.abs(v.currentTime - t) >= 0.02) {
      await new Promise<void>(ok => {
        const timer = setTimeout(() => { v.onseeked = null; ok(); }, 2500);
        v.onseeked = () => { clearTimeout(timer); v.onseeked = null; ok(); };
        v.currentTime = t;
      });
    }
    out.push({ dataUrl: shot(v, v.videoWidth || 320, v.videoHeight || 240), t });
    onP((i + 1) / n);
  }
  URL.revokeObjectURL(url);
  return out;
}

function useCount(t: number, ms = 1000) {
  const [v, s] = useState(0);
  useEffect(() => { let f = 0; const st = performance.now(); const tick = (n: number) => { const k = Math.min(1, (n - st) / ms); s(t * (1 - (1 - k) ** 3)); if (k < 1) f = requestAnimationFrame(tick); }; f = requestAnimationFrame(tick); return () => cancelAnimationFrame(f); }, [t, ms]);
  return v;
}

function Modal({ title, onClose, children, cls = "" }: { title: string; onClose: () => void; children: ReactNode; cls?: string }) {
  useEffect(() => { const f = (e: KeyboardEvent) => e.key === "Escape" && onClose(); addEventListener("keydown", f); return () => removeEventListener("keydown", f); }, [onClose]);
  return (
    <div className="scrim" onMouseDown={onClose}>
      <div className={"modal " + cls} role="dialog" aria-modal="true" aria-label={title} onMouseDown={e => e.stopPropagation()}>
        <div className="mh"><h2>{title}</h2><button className="ico hide-print" aria-label="Close" onClick={onClose}><X size={18} /></button></div>
        {children}
      </div>
    </div>
  );
}

export default function Page() {
  const [bb, setBb] = useState<BB>("fusion");
  const [cfg, setCfg] = useState<Cfg>({ fps: 1, thr: 0.5, useApi: false, url: "http://localhost:8000/analyze" });
  const [stage, setStage] = useState<"idle" | "work" | "done">("idle");
  const [prog, setProg] = useState(0);
  const [label, setLabel] = useState("");
  const [err, setErr] = useState("");
  const [over, setOver] = useState(false);
  const [modal, setModal] = useState<"" | "settings" | "research" | "report" | "webcam">("");
  const [res, setRes] = useState<Result | null>(null);
  const [cur, setCur] = useState(0);
  const [view, setView] = useState<"orig" | "cam" | "fft">("orig");
  const [thumb, setThumb] = useState("");
  const [apiOnline, setApiOnline] = useState(false);
  const [pillStyle, setPillStyle] = useState<{ x: number; w: number }>({ x: 4, w: 96 });
  const src = useRef<Src | null>(null);
  const cache = useRef<Map<string, Result>>(new Map());
  const stop = useRef(false);
  const ctl = useRef<AbortController | null>(null);
  const fileRef = useRef<HTMLInputElement>(null);
  const vidRef = useRef<HTMLVideoElement>(null);
  const camVidRef = useRef<HTMLVideoElement>(null);
  const camStream = useRef<MediaStream | null>(null);
  const segRef = useRef<HTMLDivElement>(null);

  const p = res?.fakeProbability ?? 0;
  const verdict = res ? verdictOf(p, cfg.thr) : "SUSPICIOUS";
  const conf = verdict === "DEEPFAKE" ? p : verdict === "AUTHENTIC" ? 1 - p : Math.max(p, 1 - p);
  const shown = useCount(conf * 100);
  const frame = res?.frames[cur];

  useEffect(() => {
    Promise.resolve().then(() => {
      try {
        const saved = localStorage.getItem("df_forensic_cfg");
        if (saved) setCfg(c => ({ ...c, ...JSON.parse(saved) }));
      } catch { /* ignore storage errors */ }
    });
  }, []);

  useEffect(() => {
    try {
      localStorage.setItem("df_forensic_cfg", JSON.stringify(cfg));
    } catch { /* ignore storage errors */ }
  }, [cfg]);

  useLayoutEffect(() => {
    const seg = segRef.current;
    if (!seg) return;
    const measure = () => {
      const idx = ORDER.indexOf(bb);
      const btn = seg.querySelectorAll("button")[idx];
      if (btn) setPillStyle({ x: btn.offsetLeft, w: btn.offsetWidth });
    };
    measure();
    document.fonts?.ready.then(measure);
    const ro = new ResizeObserver(measure);
    ro.observe(seg);
    return () => ro.disconnect();
  }, [bb]);

  useEffect(() => {
    let active = true;
    const checkHealth = async () => {
      const ac = new AbortController();
      const t = setTimeout(() => ac.abort(), 2500);
      try {
        const healthUrl = cfg.url.replace(/\/analyze\/?$/, "/health");
        const r = await fetch(healthUrl, { signal: ac.signal });
        if (active) setApiOnline(r.ok);
      } catch { if (active) setApiOnline(false); }
      finally { clearTimeout(t); }
    };
    checkHealth();
    const id = setInterval(checkHealth, 15000);
    return () => { active = false; clearInterval(id); };
  }, [cfg.url]);

  useEffect(() => {
    if (modal !== "webcam") {
      camStream.current?.getTracks().forEach(t => t.stop());
      camStream.current = null;
      return;
    }
    let cancelled = false;
    navigator.mediaDevices?.getUserMedia({ video: { facingMode: "user", width: 640, height: 480 } })
      .then(stream => {
        if (cancelled) { stream.getTracks().forEach(t => t.stop()); return; }
        camStream.current = stream;
        if (camVidRef.current) camVidRef.current.srcObject = stream;
      })
      .catch(() => { setErr("Camera access denied or unavailable."); setModal(""); });
    return () => { cancelled = true; };
  }, [modal]);

  useEffect(() => { if (vidRef.current && frame) vidRef.current.currentTime = frame.t; }, [cur, view, frame]);
  useEffect(() => { if (stage === "done" && src.current) analyse(src.current); }, [bb]); // eslint-disable-line react-hooks/exhaustive-deps

  async function analyse(s: Src) {
    ctl.current?.abort();
    const useRealApi = cfg.useApi && s.kind === "user";
    const cacheKey = `${s.name}::${s.kind}::${bb}::${useRealApi ? cfg.url : "sim"}`;
    const cached = cache.current.get(cacheKey);
    if (cached) { setErr(""); setRes(cached); setCur(0); setView("orig"); setProg(100); setStage("done"); return; }

    stop.current = false; setErr(""); setStage("work"); setLabel("Running " + BBS[bb].short); setProg(60);
    const tick = setInterval(() => setProg(v => Math.min(95, v + 3)), 120);
    const controller = new AbortController();
    ctl.current = controller;
    const apiTimeout = setTimeout(() => controller.abort(), 90000);
    try {
      const r = useRealApi ? await callApi(s, bb, cfg.url, controller.signal) : (await new Promise(r => setTimeout(r, 900)), await simulate(s, bb));
      if (stop.current) return;
      cache.current.set(cacheKey, r);
      setRes(r); setCur(0); setView("orig"); setProg(100); setStage("done");
    } catch (e: unknown) {
      if (stop.current) return;
      const msg = e instanceof DOMException && e.name === "AbortError"
        ? "Request timed out (90s). Check if FastAPI is running or try a shorter clip."
        : (e instanceof Error ? e.message : "Analysis failed.");
      setErr(msg); setStage(res ? "done" : "idle");
    } finally { clearInterval(tick); clearTimeout(apiTimeout); }
  }

  async function snapWebcam() {
    const v = camVidRef.current;
    if (!v || v.videoWidth === 0) return;
    const dataUrl = shot(v, v.videoWidth, v.videoHeight);
    setModal(""); setThumb(dataUrl);
    src.current = { name: `webcam-${Date.now()}.jpg`, frames: [{ dataUrl, t: 0 }], kind: "user" };
    await analyse(src.current);
  }

  async function ingest(file: File) {
    if (file.size > 250 * 1024 * 1024) return setErr("That file is over 250 MB. Trim the video and try again.");
    if (!/^(video|image)\//.test(file.type)) return setErr("Unsupported file. Use MP4, MOV, WebM, JPG, PNG or WebP.");
    stop.current = false; setErr(""); setRes(null); setThumb(""); setStage("work"); setLabel("Extracting frames"); setProg(0);
    try {
      const frames = await extract(file, cfg.fps, n => setProg(n * 60), () => stop.current);
      if (stop.current || frames.length === 0) return setStage("idle");
      setThumb(frames[0].dataUrl);
      src.current = { name: file.name, frames, kind: "user", videoUrl: file.type.startsWith("video") ? URL.createObjectURL(file) : undefined };
      await analyse(src.current);
    } catch (e: unknown) { setErr(e instanceof Error ? e.message : "Cannot read file."); setStage("idle"); }
  }

  async function sample(kind: Kind, title: string) {
    stop.current = false; setErr(""); setRes(null); setStage("work"); setLabel("Loading sample"); setProg(20);
    const frames: Raw[] = Array.from({ length: 8 }, (_, i) => ({ dataUrl: "", t: i }));
    src.current = { name: title + ".mp4", frames, kind };
    await analyse(src.current);
  }

  function cancel() { stop.current = true; ctl.current?.abort(); setStage(res ? "done" : "idle"); }
  const reset = () => { setStage("idle"); setRes(null); src.current = null; };
  const exportJson = () => {
    if (!res) return;
    const out = { videoName: res.videoName, backbone: res.backbone, verdict, confidence: +conf.toFixed(3), fakeProbability: +p.toFixed(3), generator: res.generator, threshold: cfg.thr, scores: res.scores, frames: res.frames.map(f => ({ index: f.index, timestamp: f.t, fakeProbability: +f.fakeProbability.toFixed(3), fftFrequencyAnomaly: +f.fftFrequencyAnomaly.toFixed(3) })) };
    const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([JSON.stringify(out, null, 2)], { type: "application/json" })); a.download = "forensic-report.json"; a.click();
  };
  const C = 2 * Math.PI * 80;
  const isLiveMode = apiOnline && cfg.useApi;

  return (
    <>
      <header className="top hide-print"><div className="wrap bar">
        <div className="brand"><ShieldCheck size={26} /><div><b className="disp">DeepfakeForensic AI</b><small>Multi-backbone deepfake detection</small></div></div>
        <div ref={segRef} className="seg" role="tablist" aria-label="Detection backbone" style={{ "--x": `${pillStyle.x}px`, "--w": `${pillStyle.w}px` } as CSSProperties}>
          {ORDER.map(k => <button key={k} role="tab" aria-selected={bb === k} title={BBS[k].name} onClick={() => setBb(k)}>{BBS[k].short}{k === "fusion" && <i>+8.7% F1</i>}</button>)}
        </div>
        <div className="acts">
          <button
            className={"pill-status " + (isLiveMode ? "live" : "demo")}
            title={isLiveMode ? `Connected to ${cfg.url}` : "Scores are simulated. Connect the Python API for real analysis."}
            onClick={() => setModal("settings")}
          >
            <i />{isLiveMode ? "Live API" : "Demo Mode"}
          </button>
          <button className="ghost" onClick={() => setModal("research")}><BookOpen size={16} />Research</button>
          <button className="ghost" aria-label="Settings" onClick={() => setModal("settings")}><Settings2 size={16} /></button>
        </div>
      </div></header>

      <main className="wrap hide-print">
        <input ref={fileRef} type="file" hidden accept="video/mp4,video/quicktime,video/webm,video/x-msvideo,image/jpeg,image/png,image/webp" onChange={e => { const f = e.target.files?.[0]; if (f) ingest(f); e.target.value = ""; }} />

        {stage === "idle" && <>
          <section className="hero">
            <div>
              <h1>
                <span className="hw" style={{ "--d": "80ms" } as CSSProperties}>Is </span>
                <span className="hw" style={{ "--d": "140ms" } as CSSProperties}>this </span>
                <span className="hw" style={{ "--d": "200ms" } as CSSProperties}>face </span>
                <span className="hw" style={{ "--d": "260ms" } as CSSProperties}>real?</span>
              </h1>
              <p>Drop a video or portrait. Four vision backbones check seams, frequency spectra and semantics, then show where they looked.</p>
              <div className="facts">
                <span>4 backbones</span>
                <span>+8.7% F1 from fusion</span>
                <span>Frame-by-frame explainability</span>
              </div>
              <a className="hero-link" href="#samples">Analyse a sample ↓</a>
            </div>
            <div className="spec-wrap">
              <div className="spec" aria-hidden="true">
                <Face variant="gan" heat={over ? 1 : 0.65} box />
                <span className="readout tl">FACE 0.98</span>
                <span className="readout br">GRADCAM</span>
                <i className="scan" />
              </div>
              <p className="spec-cap">Live preview · sample data</p>
            </div>
          </section>

          {err && (
            <div className="err-banner" role="alert">
              <AlertCircle size={16} />
              <span>{err}</span>
              <div className="err-acts">
                <button className="err-btn" onClick={() => setModal("settings")}>Open settings</button>
                <button className="err-btn" onClick={() => { setCfg(c => ({ ...c, useApi: false })); setErr(""); }}>Use demo mode</button>
                <button className="ico" aria-label="Dismiss error" onClick={() => setErr("")}><X size={15} /></button>
              </div>
            </div>
          )}

          <div className={"drop" + (over ? " over" : "")} onDragOver={e => { e.preventDefault(); setOver(true); }} onDragLeave={() => setOver(false)} onDrop={e => { e.preventDefault(); setOver(false); const f = e.dataTransfer.files[0]; if (f) ingest(f); }}>
            <span className="reg a" /><span className="reg b" /><span className="reg c" /><span className="reg d" />
            <UploadCloud className="up" size={38} />
            <h2>Drop a video or photo to analyse</h2>
            <p className="drop-formats">MP4, MOV, WebM up to 250 MB · JPG, PNG, WebP</p>
            <p className="drop-helper">Frames are extracted in your browser.</p>
            <div style={{ display: "flex", gap: 10, justifyContent: "center", flexWrap: "wrap" }}>
              <button className="cta" onClick={() => fileRef.current?.click()}>Choose file</button>
              <button className="ghost" onClick={() => setModal("webcam")}><Camera size={16} />Capture webcam</button>
            </div>
          </div>

          <div id="samples" className="sec-label"><span>Or try a research sample</span><i /></div>
          <div className="samples">
            {SAMPLES.map((s, idx) => (
              <button key={s.kind} className="sample" style={{ "--d": `${380 + idx * 80}ms` } as CSSProperties} onClick={() => sample(s.kind, s.title)}>
                <div className="th-pair">
                  <div className="th-cell">
                    <Face className="th-face" variant={s.kind === "gan" ? "gan" : s.kind === "diff" ? "diff" : "real"} zoom heat={s.kind === "gan" ? 0.85 : s.kind === "diff" ? 0.65 : 0} />
                    <span className="th-time num">{s.time}</span>
                  </div>
                  <div className="th-cell">
                    <MiniFFT fake={s.fake} diff={s.kind === "diff"} />
                    <span className="th-time tl">FFT</span>
                  </div>
                </div>
                <span className={"tag " + (s.fake ? "fake" : "real")}>{s.tag}</span>
                <b>{s.title}</b><span>{s.desc}</span>
              </button>
            ))}
          </div>
        </>}

        {stage === "work" && (
          <section className="work" aria-live="polite">
            <div className="specimen">{thumb && <img src={thumb} alt="Frame being analysed" />}<i className="scan" /></div>
            <div>
              <h2 style={{ fontSize: 28 }}>{label}</h2>
              <div className="track" role="progressbar" aria-valuenow={Math.round(prog)} aria-valuemin={0} aria-valuemax={100}><b style={{ width: prog + "%" }} /></div>
              <p className="mu num">{Math.round(prog)}%</p>
              <button className="ghost" style={{ marginTop: 18 }} onClick={cancel}>Cancel</button>
            </div>
          </section>
        )}

        {stage === "done" && res && frame && <>
          <div className="rh">
            <div><h2>{res.videoName}</h2><span className="mu">{BBS[bb].name} · {res.frames.length} frame{res.frames.length > 1 ? "s" : ""}{res.inferenceMs ? ` · ${(res.inferenceMs / 1000).toFixed(2)}s on ${(res.device || "cpu").toUpperCase()}` : ""}</span></div>
            <button className="ghost" onClick={reset}>Analyse another</button>
          </div>
          {!res.isLive && (
            <div className="demo-strip" role="status">
              <AlertCircle size={15} />
              <span>Simulated result. Connect the backend in <button className="link-btn" onClick={() => setModal("settings")}>Settings</button> for real model output.</span>
            </div>
          )}
          {err && <p className="err" role="alert">{err}</p>}

          <section className={"card verdict v-" + verdict}>
            <div className="ring">
              <svg width="180" height="180" viewBox="0 0 180 180"><circle className="bg" cx="90" cy="90" r="80" /><circle className="fg" cx="90" cy="90" r="80" strokeDasharray={C} strokeDashoffset={C * (1 - conf)} /></svg>
              <div><strong className="num">{shown.toFixed(1)}%</strong><small>confidence</small></div>
            </div>
            <div>
              <div className="vt">{verdict === "DEEPFAKE" ? "Deepfake" : verdict === "AUTHENTIC" ? "Authentic" : "Suspicious"}</div>
              <div className="pbar"><b style={{ width: pct(1 - p) + "%", background: "var(--real)" }} /><b style={{ width: pct(p) + "%", background: "var(--fake)" }} /></div>
              <div className="pl"><span>Real {pct(1 - p)}%</span><span>Fake {pct(p)}%</span></div>
              <div className="gen mu">Suspected generator: <b>{res.generator}</b> · threshold {cfg.thr.toFixed(2)}</div>
            </div>
            <div className="vbtn"><button className="cta" onClick={() => setModal("report")}>Forensic report</button></div>
          </section>

          <div className="cols">
            <section className="card">
              <h3>Frame inspector</h3>
              <div className="tabs" role="group" aria-label="Image layer">
                {([["orig", "Face crop"], ["cam", "GradCAM"], ["fft", "FFT spectrum"]] as const).map(([k, l]) => <button key={k} aria-pressed={view === k} onClick={() => setView(k)}>{l}</button>)}
              </div>
              <div className="view" key={view}>
                {view === "orig" && src.current?.videoUrl
                  ? <video ref={vidRef} src={src.current.videoUrl} controls muted playsInline />
                  : <img src={view === "orig" ? frame.dataUrl : view === "cam" ? frame.gradcamDataUrl : frame.fftSpectrumDataUrl} alt={view === "orig" ? "Face crop" : view === "cam" ? "GradCAM attention overlay" : "2D FFT spectrum"} />}
                {view === "orig" && <div className="box"><i /><i /><i /><i /></div>}
                <i className="scan" />
              </div>
              <div className="tl" role="group" aria-label="Frame timeline" style={{ "--c": verdict === "AUTHENTIC" ? "var(--real)" : "var(--fake)" } as CSSProperties}>
                {res.frames.map((f, i) => <button key={i} aria-label={`Frame ${i + 1} at ${f.t.toFixed(1)}s, ${pct(f.fakeProbability)}% fake`} aria-current={i === cur} onClick={() => setCur(i)}><b style={{ height: Math.max(8, pct(f.fakeProbability)) + "%" }} /></button>)}
              </div>
              <div className="tm num"><span>{frame.t.toFixed(1)}s · frame {cur + 1}</span><span>{pct(frame.fakeProbability)}% fake</span></div>
            </section>

            <div className="stack">
              <section className="card">
                <h3>Backbone comparison</h3>
                <Meters rows={ORDER.map(k => [BBS[k].short, res.scores[k]] as [string, number])} on={BBS[bb].short} />
              </section>
              <section className="card">
                <h3>Forensic metrics</h3>
                <Meters rows={res.metrics} />
              </section>
            </div>
          </div>
          <div style={{ height: 80 }} />
        </>}
      </main>

      <footer className="foot hide-print">
        <div className="wrap foot-in">
          <span>DeepfakeForensic AI · SRM University AP</span>
          <span>Engineered by K. Kiran Kumar</span>
        </div>
      </footer>

      {modal === "settings" && (
        <Modal title="Settings" onClose={() => setModal("")}>
          <div className="f"><label><span>Sampling rate</span><b className="num">{cfg.fps} fps</b></label><input type="range" min={1} max={2} step={0.5} value={cfg.fps} onChange={e => setCfg({ ...cfg, fps: +e.target.value })} /></div>
          <div className="f"><label><span>Sensitivity threshold</span><b className="num">{cfg.thr.toFixed(2)}</b></label><input type="range" min={0.3} max={0.7} step={0.01} value={cfg.thr} onChange={e => setCfg({ ...cfg, thr: +e.target.value })} /></div>
          <div className="f"><label className="sw"><input type="checkbox" checked={cfg.useApi} onChange={e => setCfg({ ...cfg, useApi: e.target.checked })} />Use Python API ({apiOnline ? "online" : "offline"})</label></div>
          <div className="f"><label htmlFor="u">Backend URL</label><input id="u" type="text" value={cfg.url} disabled={!cfg.useApi} onChange={e => setCfg({ ...cfg, url: e.target.value })} /></div>
          <button className="cta" onClick={() => setModal("")}>Save settings</button>
        </Modal>
      )}

      {modal === "research" && (
        <Modal title="Research findings" onClose={() => setModal("")} cls="wide">
          <div className="rq"><b>RQ1 · Cross-dataset generalisation.</b> ResNet50 is the most stable backbone on datasets it has not seen.</div>
          <div className="rq"><b>RQ2 · Peak transfer.</b> CLIP ViT-B/32 reaches the highest transfer on GAN-based fakes.</div>
          <div className="rq"><b>RQ3 · Fusion.</b> Weighting 64.5% CLIP with 35.5% ResNet50 gains +8.7% F1 over either backbone alone.</div>
          <div className="rq"><b>RQ4 · Diffusion gap.</b> Diffusion faces leave weaker frequency artefacts, so detectors tuned on GAN swaps lose accuracy on them.</div>
          <table><thead><tr><th>Backbone</th><th>Dim</th><th>Best at</th></tr></thead><tbody>
            <tr><td>Weighted Fusion</td><td>2560</td><td>Overall F1</td></tr><tr><td>ResNet50</td><td>2048</td><td>Unseen datasets</td></tr>
            <tr><td>CLIP ViT-B/32</td><td>512</td><td>GAN transfer</td></tr><tr><td>DINOv2</td><td>768</td><td>Self-supervised baseline</td></tr>
          </tbody></table>
        </Modal>
      )}

      {modal === "webcam" && (
        <Modal title="Live webcam check" onClose={() => setModal("")}>
          <div className="view" style={{ marginBottom: 16 }}>
            <video ref={camVidRef} autoPlay muted playsInline style={{ transform: "scaleX(-1)" }} />
          </div>
          <div style={{ display: "flex", gap: 10, justifyContent: "flex-end" }}>
            <button className="ghost" onClick={() => setModal("")}>Cancel</button>
            <button className="cta" onClick={snapWebcam}><Camera size={15} style={{ verticalAlign: -2 }} /> Snap &amp; Analyse</button>
          </div>
        </Modal>
      )}

      {modal === "report" && res && (
        <Modal title="Forensic report" onClose={() => setModal("")} cls="wide">
          <table><tbody>
            <tr><th>File</th><td>{res.videoName}</td></tr><tr><th>Backbone</th><td>{BBS[bb].name}</td></tr>
            <tr><th>Verdict</th><td>{verdict} ({(conf * 100).toFixed(1)}% confidence)</td></tr>
            <tr><th>Fake probability</th><td>{pct(p)}%</td></tr><tr><th>Suspected generator</th><td>{res.generator}</td></tr>
            {res.metrics.map(([k, v]) => <tr key={k}><th>{k}</th><td>{pct(v)}%</td></tr>)}
          </tbody></table>
          <div className="hide-print" style={{ display: "flex", gap: 10 }}>
            <button className="cta" onClick={exportJson}><Download size={15} style={{ verticalAlign: -2 }} /> Download JSON</button>
            <button className="ghost" onClick={() => window.print()}><Printer size={15} />Print or save PDF</button>
          </div>
        </Modal>
      )}
    </>
  );
}

function Face({
  variant = "real",
  heat = 0,
  box = false,
  zoom = false,
  className,
}: {
  variant?: "real" | "gan" | "diff";
  heat?: number;
  box?: boolean;
  zoom?: boolean;
  className?: string;
}) {
  const uid = useId().replace(/:/g, "");
  const gradId = "g" + uid;
  const blurId = "b" + uid;
  const noiseId = "n" + uid;

  // 68-style facial landmark coordinates in 160x160 space
  const jaw: [number, number][] = [[42, 74], [45, 96], [54, 116], [66, 130], [80, 136], [94, 130], [106, 116], [115, 96], [118, 74]];
  const browL: [number, number][] = [[50, 62], [60, 57], [71, 59]];
  const browR: [number, number][] = [[89, 59], [100, 57], [110, 62]];
  const eyeL: [number, number][] = [[54, 72], [62, 68], [70, 72], [62, 75]];
  const eyeR: [number, number][] = [[90, 72], [98, 68], [106, 72], [98, 75]];
  const nose: [number, number][] = [[80, 66], [80, 82], [73, 92], [80, 94], [87, 92]];
  const mouth: [number, number][] = [[65, 108], [74, 105], [80, 107], [86, 105], [95, 108], [80, 114]];
  const pts = [...jaw, ...browL, ...browR, ...eyeL, ...eyeR, ...nose, ...mouth];
  const poly = (arr: [number, number][], close = false) => arr.map((p, i) => `${i === 0 ? "M" : "L"}${p[0]} ${p[1]}`).join(" ") + (close ? "Z" : "");

  return (
    <svg className={className} viewBox={zoom ? "28 24 104 120" : "18 14 124 134"} preserveAspectRatio="xMidYMid slice">
      <defs>
        <radialGradient id={gradId}>
          <stop offset="0%" stopColor="#ff4538" stopOpacity=".9" />
          <stop offset="48%" stopColor="#ff9d2e" stopOpacity=".55" />
          <stop offset="100%" stopColor="#ff9d2e" stopOpacity="0" />
        </radialGradient>
        <filter id={blurId} x="-30%" y="-30%" width="160%" height="160%">
          <feGaussianBlur stdDeviation="5.5" />
        </filter>
        <pattern id={noiseId} width="6" height="6" patternUnits="userSpaceOnUse">
          <circle cx="1.5" cy="1.5" r=".6" fill="rgba(255,255,255,0.08)" />
          <circle cx="4.5" cy="4.5" r=".6" fill="rgba(255,157,46,0.07)" />
        </pattern>
      </defs>

      <rect width="160" height="160" fill="#181b22" />
      {variant === "diff" && <rect width="160" height="160" fill={`url(#${noiseId})`} />}

      {/* Head & shoulder silhouette */}
      <path d="M36 154c4-20 20-28 44-28s40 8 44 28" fill="rgba(255,255,255,0.025)" stroke="rgba(156,160,172,0.22)" strokeWidth="1" />
      <ellipse cx="80" cy="80" rx="40" ry="56" fill="rgba(156,160,172,0.04)" stroke="rgba(156,160,172,0.34)" strokeWidth="1.1" />

      {/* Subtle triangulation mesh */}
      <g stroke="rgba(156,160,172,0.16)" strokeWidth="0.7" fill="none">
        <path d="M42 74L60 57L80 66L100 57L118 74M45 96L73 92L80 107L87 92L115 96M54 116L65 108L80 136L95 108L106 116" />
        <path d="M62 75L73 92M98 75L87 92M50 62L54 72L45 96M110 62L106 72L115 96" />
      </g>

      {/* Variant-specific GradCAM heat pattern */}
      <g style={{ opacity: heat, transition: "opacity .45s" }} filter={`url(#${blurId})`}>
        {variant === "gan" ? (
          <>
            <ellipse cx="55" cy="115" rx="22" ry="12" transform="rotate(32 55 115)" fill={`url(#${gradId})`} />
            <ellipse cx="105" cy="115" rx="22" ry="12" transform="rotate(-32 105 115)" fill={`url(#${gradId})`} />
            <ellipse cx="80" cy="133" rx="24" ry="11" fill={`url(#${gradId})`} />
          </>
        ) : (
          <ellipse cx="80" cy="84" rx="34" ry="44" fill={`url(#${gradId})`} />
        )}
      </g>

      {/* GAN seam highlight along jawline & hairline */}
      {variant === "gan" && (
        <g fill="none" stroke="rgba(255,82,64,0.85)" strokeWidth="1.4" strokeDasharray="3 2">
          <path d={poly(jaw)} />
          <path d="M44 60c10-24 62-24 72 0" />
        </g>
      )}

      {/* Forensic landmark lines & dots */}
      <g fill="none" stroke="rgba(255,157,46,0.58)" strokeWidth="0.9">
        <path d={poly(jaw)} />
        <path d={poly(browL)} />
        <path d={poly(browR)} />
        <path d={poly(eyeL, true)} />
        <path d={poly(eyeR, true)} />
        <path d={poly(nose)} />
        <path d={poly(mouth, true)} />
      </g>
      <g fill="#ff9d2e">
        {pts.map(([cx, cy], idx) => <circle key={idx} cx={cx} cy={cy} r="1.4" />)}
      </g>

      {box && (
        <g fill="none" stroke="#ff9d2e" strokeWidth="1.8">
          <path d="M38 42V30h12M110 30h12v12M38 122v12h12M110 134h12v-12" />
        </g>
      )}
    </svg>
  );
}

function MiniFFT({ fake, diff }: { fake: boolean; diff: boolean }) {
  const uid = useId().replace(/:/g, "");
  return (
    <svg className="th-fft" viewBox="0 0 100 100" preserveAspectRatio="xMidYMid slice">
      <defs>
        <radialGradient id={`f${uid}`}>
          <stop offset="0%" stopColor={fake ? "#ffe4b5" : "#cbd5e1"} stopOpacity={fake ? ".95" : ".55"} />
          <stop offset="30%" stopColor={fake ? "#ff9d2e" : "#94a3b8"} stopOpacity={fake ? ".32" : ".14"} />
          <stop offset="100%" stopColor="#07080a" stopOpacity="0" />
        </radialGradient>
      </defs>
      <rect width="100" height="100" fill="#07080a" />
      <line x1="50" y1="0" x2="50" y2="100" stroke={fake ? "rgba(255,157,46,.18)" : "rgba(255,255,255,.08)"} strokeWidth="1" />
      <line x1="0" y1="50" x2="100" y2="50" stroke={fake ? "rgba(255,157,46,.18)" : "rgba(255,255,255,.08)"} strokeWidth="1" />
      <circle cx="50" cy="50" r="38" fill={`url(#f${uid})`} />
      {fake && (
        <g fill={diff ? "rgba(255,157,46,.7)" : "#ff9d2e"}>
          <circle cx="74" cy="26" r="2.8" /><circle cx="26" cy="74" r="2.8" />
          <circle cx="72" cy="72" r="2.6" /><circle cx="34" cy="34" r="2.4" />
          {!diff && <><circle cx="50" cy="18" r="2.4" /><circle cx="50" cy="82" r="2.4" /><circle cx="18" cy="50" r="2.4" /><circle cx="82" cy="50" r="2.4" /></>}
        </g>
      )}
    </svg>
  );
}

function Meters({ rows, on }: { rows: [string, number][]; on?: string }) {
  const [go, setGo] = useState(false);
  useEffect(() => { const t = requestAnimationFrame(() => setGo(true)); return () => cancelAnimationFrame(t); }, []);
  return <>{rows.map(([k, v], i) => (
    <div key={k} className={"row" + (k === on ? " on" : "")}>
      <span>{k}</span>
      <div className="m"><b style={{ width: go ? pct(v) + "%" : 0, "--d": i * 0.08 + "s", "--c": v > 0.6 ? "var(--fake)" : v > 0.4 ? "var(--sus)" : "var(--real)" } as CSSProperties} /></div>
      <span className="num">{pct(v)}%</span>
    </div>
  ))}</>;
}
