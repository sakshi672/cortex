export type Matrix = number[][];
export function softmax(values: number[]): number[] {
  if (!values.length) return [];
  if (values.some((x) => Number.isNaN(x) || x === Infinity))
    throw new Error("Invalid logits");
  const max = Math.max(...values);
  if (max === -Infinity) return values.map(() => 0);
  const exps = values.map((x) => Math.exp(x - max));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((x) => x / sum);
}
export function matmul(a: Matrix, b: Matrix): Matrix {
  if (
    !a.length ||
    !b.length ||
    !b[0]?.length ||
    a.some((r) => r.length !== b.length) ||
    b.some((r) => r.length !== b[0].length) ||
    [...a.flat(), ...b.flat()].some((x) => !Number.isFinite(x))
  )
    throw new Error("Invalid matrix dimensions or values");
  return a.map((row) =>
    b[0].map((_, j) => row.reduce((s, x, k) => s + x * b[k][j], 0)),
  );
}
export function attention(q: Matrix, k: Matrix, v: Matrix, causal = true) {
  if (
    !q.length ||
    !k.length ||
    !v.length ||
    k.length !== v.length ||
    !q[0].length ||
    q.some((r) => r.length !== q[0].length) ||
    k.some((r) => r.length !== q[0].length)
  )
    throw new Error("Invalid attention shapes");
  const scores = matmul(
    q,
    k[0].map((_, i) => k.map((r) => r[i])),
  ).map((r, i) =>
    r.map((x, j) => (causal && j > i ? -Infinity : x / Math.sqrt(q[0].length))),
  );
  const weights = scores.map(softmax);
  return { scores, weights, output: matmul(weights, v) };
}
export function tokenize(text: string) {
  return (text.match(/[\p{L}\p{N}]+|[^\s\p{L}\p{N}]/gu) || []).slice(0, 12);
}
export function embedding(token: string) {
  const h = Array.from(token).reduce(
    (s, c) => (s * 31 + c.codePointAt(0)!) >>> 0,
    7,
  );
  return Array.from({ length: 4 }, (_, i) => Math.sin(h * (i + 1) * 0.013));
}
export function position(p: number, d = 4) {
  return Array.from({ length: d }, (_, i) =>
    i % 2
      ? Math.cos(p / 10000 ** ((i - 1) / d))
      : Math.sin(p / 10000 ** (i / d)),
  );
}
export function cosine(a: number[], b: number[]) {
  if (
    a.length !== b.length ||
    !a.length ||
    [...a, ...b].some((x) => !Number.isFinite(x))
  )
    throw new Error("Invalid vectors");
  const denom = Math.hypot(...a) * Math.hypot(...b);
  return denom ? a.reduce((s, x, i) => s + x * b[i], 0) / denom : 0;
}
export function sampleDistribution(
  logits: number[],
  temperature: number,
  k: number,
  p: number,
) {
  if (
    !Number.isFinite(temperature) ||
    temperature <= 0 ||
    !Number.isInteger(k) ||
    k < 1 ||
    !Number.isFinite(p) ||
    p <= 0 ||
    p > 1
  )
    throw new Error("Invalid sampling parameters");
  const base = softmax(logits.map((x) => x / temperature));
  const ranked = base
    .map((prob, i) => ({ prob, i }))
    .sort((a, b) => b.prob - a.prob)
    .slice(0, k);
  const topSum = ranked.reduce((s, x) => s + x.prob, 0);
  let sum = 0;
  const retained = ranked.filter((x) => {
    if (sum >= p) return false;
    sum += x.prob / topSum;
    return true;
  });
  const norm = retained.reduce((s, x) => s + x.prob, 0);
  return base.map(
    (_, i) => (retained.find((x) => x.i === i)?.prob || 0) / norm,
  );
}
export function seeded(seed: number) {
  let x = seed >>> 0;
  return () => {
    x = (x + 0x6d2b79f5) >>> 0;
    let t = x;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
export function sample(probs: number[], seed: number) {
  const r = seeded(seed)();
  let sum = 0;
  return probs.findIndex((x) => {
    sum += x;
    return r < sum;
  });
}
export function activate(x: number, kind: string) {
  return kind === "ReLU"
    ? Math.max(0, x)
    : kind === "Sigmoid"
      ? 1 / (1 + Math.exp(-x))
      : Math.tanh(x);
}
export function gradientStep(x: number, rate: number) {
  return x - rate * 2 * (x - 1);
}
export const candidates = [
  "clouds",
  "stars",
  "possibility",
  "light",
  "birds",
  "silence",
];
export const logits = [2.8, 2.2, 1.5, 1.2, 0.8, 0.2];
