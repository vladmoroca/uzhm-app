import * as ort from "../vendor/ort/ort.wasm.min.mjs";
import { FEAT_DIM, normalizeRaw } from "./features.js";

const BASE = new URL("../", import.meta.url).href;
ort.env.wasm.wasmPaths = BASE + "vendor/ort/";
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;

export const MIN_FRAMES = 15;
export const MAX_FRAMES = 1800;

export class Recognizer {
  static async create() {
    const cfg = await (await fetch(BASE + "model/config.json")).json();
    const session = await ort.InferenceSession.create(BASE + "model/keywords.onnx", {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all",
    });
    return new Recognizer(cfg, session);
  }

  constructor(cfg, session) {
    this.cfg = cfg;
    this.session = session;
  }

  async predictRaw(raw) {
    const feats = normalizeRaw(raw, this.cfg.mean, this.cfg.std);
    const out = await this.session.run({ feats: new ort.Tensor("float32", feats, [1, raw.T, FEAT_DIM]) });
    return Array.from(out.probs.data);
  }
}

export function summarize(vocab, probs, sure, maybe) {
  const ranked = probs.map((p, i) => ({ word: vocab[i], p })).sort((a, b) => b.p - a.p);
  return {
    sure: ranked.filter((x) => x.p >= sure),
    maybe: ranked.filter((x) => x.p >= maybe && x.p < sure).slice(0, 8),
    top: ranked.slice(0, 10),
  };
}

function toBase64(typed) {
  const bytes = new Uint8Array(typed.buffer, typed.byteOffset, typed.byteLength);
  let s = "";
  for (let i = 0; i < bytes.length; i += 0x8000) s += String.fromCharCode.apply(null, bytes.subarray(i, i + 0x8000));
  return btoa(s);
}

function rowsToBase64(rows) {
  const buf = new Float32Array(rows.length * rows[0].length);
  rows.forEach((r, i) => buf.set(r, i * r.length));
  return toBase64(buf);
}

const ROW_SCALE = 1e-4;

async function rowsToCompact(rows) {
  if (typeof CompressionStream === "undefined") return null;
  const buf = new Int16Array(rows.length * rows[0].length);
  let k = 0;
  for (const r of rows) for (const v of r) buf[k++] = Math.max(-32767, Math.min(32767, Math.round(v / ROW_SCALE)));
  const gz = new Blob([buf]).stream().pipeThrough(new CompressionStream("gzip"));
  return toBase64(new Uint8Array(await new Response(gz).arrayBuffer()));
}

export function serverBase(setting) {
  const s = (setting || "").trim().replace(/\/+$/, "");
  return s || new URL(".", location.href).href.replace(/\/+$/, "");
}

const NGROK = { "ngrok-skip-browser-warning": "1" };

async function apiFetch(url, opts) {
  let firstErr = null;
  try {
    const r = await fetch(url, opts);
    if ((r.headers.get("content-type") || "").includes("application/json")) return r;
    firstErr = new Error("сервер повернув не JSON (" + r.status + ")");
  } catch (e) {
    firstErr = e;
  }
  try {
    return await fetch(url, { ...opts, headers: { ...(opts.headers || {}), ...NGROK } });
  } catch (e) {
    throw new Error(`${firstErr?.message || e.message}; з заголовком ngrok: ${e.message}`);
  }
}

export async function serverHealth(base, timeoutMs = 6000) {
  const r = await apiFetch(base + "/api/health", { signal: AbortSignal.timeout(timeoutMs) });
  if (!r.ok) throw new Error("HTTP " + r.status);
  return r.json();
}

export async function recognizeOnline(base, rows, thresholds, timeoutMs = 90000) {
  const body = { n: rows.length, dim: rows[0].length, fps: 30, ...thresholds };
  let compact = null;
  try { compact = await rowsToCompact(rows); } catch { compact = null; }
  if (compact) Object.assign(body, { rows_i16gz_b64: compact, scale: ROW_SCALE });
  else body.rows_b64 = rowsToBase64(rows);
  const r = await apiFetch(base + "/api/recognize", {
    method: "POST",
    headers: { "Content-Type": "text/plain;charset=UTF-8" },
    body: JSON.stringify(body),
    signal: AbortSignal.timeout(timeoutMs),
  });
  if (!r.ok) throw new Error("Сервер відповів " + r.status + ": " + (await r.text()).slice(0, 200));
  return r.json();
}
