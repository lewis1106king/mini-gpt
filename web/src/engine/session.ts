import * as ort from "onnxruntime-web/dist/ort.wasm.min.mjs";

export type ForwardOut = {
  last: Float32Array;
  attns: Float32Array[];
  t: number;
  heads: number;
};

let configured = false;

function configureOrt() {
  if (configured) return;
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.simd = true;
  ort.env.wasm.proxy = false;
  ort.env.wasm.wasmPaths = `${import.meta.env.BASE_URL}ort/`;
  configured = true;
}

export async function fetchWithProgress(url: string, onProgress: (ratio: number) => void): Promise<ArrayBuffer> {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`파일을 받지 못했다 (${response.status})`);
  const total = Number(response.headers.get("content-length") || 0);
  if (!response.body || !total) {
    onProgress(0.4);
    const buf = await response.arrayBuffer();
    onProgress(1);
    return buf;
  }
  const reader = response.body.getReader();
  const chunks: Uint8Array[] = [];
  let received = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    chunks.push(value);
    received += value.byteLength;
    onProgress(Math.min(0.92, received / total));
  }
  const buf = new Uint8Array(received);
  let offset = 0;
  for (const chunk of chunks) {
    buf.set(chunk, offset);
    offset += chunk.byteLength;
  }
  onProgress(0.95);
  return buf.buffer;
}

function halfToFloat(h: number): number {
  const sign = (h & 0x8000) >> 15;
  const exp = (h & 0x7c00) >> 10;
  const frac = h & 0x03ff;
  if (exp === 0) return (sign ? -1 : 1) * 2 ** -14 * (frac / 1024);
  if (exp === 31) return frac ? Number.NaN : sign ? Number.NEGATIVE_INFINITY : Number.POSITIVE_INFINITY;
  return (sign ? -1 : 1) * 2 ** (exp - 15) * (1 + frac / 1024);
}

function asFloat32(tensor: ort.Tensor): Float32Array {
  const data = tensor.data;
  if (data instanceof Float32Array) return data;
  if (tensor.type === "float16" && data instanceof Uint16Array) {
    const out = new Float32Array(data.length);
    for (let i = 0; i < data.length; i++) out[i] = halfToFloat(data[i]);
    return out;
  }
  const out = new Float32Array(data.length);
  for (let i = 0; i < data.length; i++) out[i] = Number(data[i]);
  return out;
}

export async function loadSession(onProgress: (ratio: number) => void): Promise<ort.InferenceSession> {
  configureOrt();
  const buf = await fetchWithProgress(`${import.meta.env.BASE_URL}models/minigpt.onnx`, onProgress);
  onProgress(0.97);
  const session = await ort.InferenceSession.create(buf, {
    executionProviders: ["wasm"],
    graphOptimizationLevel: "all",
  });
  onProgress(1);
  return session;
}

export async function forward(session: ort.InferenceSession, ids: number[]): Promise<ForwardOut> {
  if (ids.length === 0) throw new Error("빈 문맥");
  const input = new ort.Tensor("int64", BigInt64Array.from(ids, (id) => BigInt(id)), [1, ids.length]);
  const out = await session.run({ input_ids: input });
  const logits = out.logits;
  const vocab = logits.dims[2];
  const flat = asFloat32(logits);
  const last = flat.slice((ids.length - 1) * vocab, ids.length * vocab);
  const attns: Float32Array[] = [];
  let heads = 0;
  for (let i = 0; i < 12; i++) {
    const tensor = out[`attn_${i}`];
    if (!tensor) break;
    heads = tensor.dims[1];
    attns.push(asFloat32(tensor));
  }
  return { last, attns, t: ids.length, heads };
}
