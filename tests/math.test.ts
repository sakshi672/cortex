import test from "node:test";
import assert from "node:assert/strict";
import {
  activate,
  attention,
  cosine,
  embedding,
  gradientStep,
  matmul,
  position,
  sample,
  sampleDistribution,
  softmax,
  tokenize,
} from "../src/math.ts";
const close = (a: number, b: number) =>
  assert.ok(Math.abs(a - b) < 1e-10, `${a} != ${b}`);
test("matrix multiplication uses independent known outputs", () => {
  assert.deepEqual(
    matmul(
      [
        [1, 2],
        [3, 4],
      ],
      [
        [5, 6],
        [7, 8],
      ],
    ),
    [
      [19, 22],
      [43, 50],
    ],
  );
});
test("matrix invalid dimensions and values rejected", () => {
  assert.throws(() => matmul([[1]], [[2], [3]]));
  assert.throws(() => matmul([[NaN]], [[1]]));
  assert.throws(() => matmul([[1, 2]], [[1], [2, 3]]));
});
test("softmax normalization and numerical stability", () => {
  const p = softmax([1000, 1000]);
  assert.deepEqual(p, [0.5, 0.5]);
  close(softmax([0, Math.log(3)])[1], 0.75);
  assert.deepEqual(softmax([-Infinity, -Infinity]), [0, 0]);
  assert.throws(() => softmax([NaN]));
  assert.throws(() => softmax([Infinity]));
});
test("scaled dot attention matches hand calculation with dk=4", () => {
  const r = attention(
    [[2, 0, 0, 0]],
    [
      [1, 0, 0, 0],
      [0, 0, 0, 0],
    ],
    [[2], [4]],
    false,
  );
  close(r.scores[0][0], 1);
  close(r.weights[0][0], Math.E / (Math.E + 1));
  close(r.output[0][0], (2 * Math.E + 4) / (Math.E + 1));
});
test("causal mask zeros future weights and row sums are 1", () => {
  const r = attention(
    [
      [1, 0],
      [0, 1],
    ],
    [
      [1, 0],
      [0, 1],
    ],
    [
      [2, 3],
      [4, 5],
    ],
  );
  assert.deepEqual(r.weights[0], [1, 0]);
  assert.deepEqual(r.output[0], [2, 3]);
  r.weights.forEach((row) =>
    close(
      row.reduce((a, b) => a + b, 0),
      1,
    ),
  );
});
test("invalid attention shapes rejected", () => {
  assert.throws(() => attention([], [], []));
  assert.throws(() => attention([[1]], [[1]], [[1], [2]]));
});
test("sampling temperature applies to logits before softmax", () => {
  const p = sampleDistribution([Math.log(4), 0], 2, 2, 1);
  close(p[0], 2 / 3);
  close(p[1], 1 / 3);
});
test("top-k retains highest and renormalizes", () => {
  assert.deepEqual(sampleDistribution([1, 3, 2], 1, 1, 1), [0, 1, 0]);
});
test("top-p keeps threshold-crossing candidate and renormalizes", () => {
  const p = sampleDistribution(
    [Math.log(0.6), Math.log(0.3), Math.log(0.1)],
    1,
    3,
    0.8,
  );
  close(p[0], 2 / 3);
  close(p[1], 1 / 3);
  close(p[2], 0);
});
test("top-p is computed after top-k normalization", () => {
  const p = sampleDistribution(
    [Math.log(0.4), Math.log(0.35), Math.log(0.25)],
    1,
    2,
    0.5,
  );
  assert.deepEqual(p, [1, 0, 0]);
});
test("invalid sampling parameters rejected", () => {
  for (const [t, k, p] of [
    [0, 2, 0.9],
    [1, 0, 0.9],
    [1, 2, 0],
    [1, 2, 2],
  ])
    assert.throws(() => sampleDistribution([1, 2], t, k, p));
});
test("seeded draws repeat and stay within retained distribution", () => {
  const p = [0, 0.2, 0.8];
  assert.equal(sample(p, 42), sample(p, 42));
  for (let i = 0; i < 100; i++) assert.ok([1, 2].includes(sample(p, i)));
});
test("cosine orthogonal, parallel, opposite and zero", () => {
  close(cosine([1, 0], [0, 1]), 0);
  close(cosine([1, 2], [2, 4]), 1);
  close(cosine([1, 0], [-1, 0]), -1);
  close(cosine([0, 0], [1, 1]), 0);
  assert.throws(() => cosine([1], [1, 2]));
});
test("activation values and forward pass known output", () => {
  close(activate(-1, "ReLU"), 0);
  close(activate(0, "Sigmoid"), 0.5);
  close(activate(0, "Tanh"), 0);
  const h = [
    activate(0.5 * 2 + 0, "ReLU"),
    activate(0.5 * -0.7 + 0.2, "ReLU"),
    activate(0.5 * 0.4 - 0.1, "ReLU"),
  ];
  close(activate(h[0] * 0.6 - h[1] * 0.4 + h[2] * 0.8, "ReLU"), 0.68);
});
test("quadratic descent decreases loss below rate 1, diverges above", () => {
  close(gradientStep(-2, 0.1), -1.4);
  assert.ok((gradientStep(-2, 0.1) - 1) ** 2 < 9);
  assert.ok((gradientStep(-2, 1.1) - 1) ** 2 > 9);
});
test("tokenization punctuation, Unicode, empty input and cap", () => {
  assert.deepEqual(tokenize("Hello, 世界!"), ["Hello", ",", "世界", "!"]);
  assert.deepEqual(tokenize(""), []);
  assert.equal(tokenize("a ".repeat(50)).length, 12);
});
test("synthetic vectors deterministic; sinusoidal encoding position zero", () => {
  assert.deepEqual(embedding("sky"), embedding("sky"));
  assert.equal(embedding("sky").length, 4);
  assert.deepEqual(position(0), [0, 1, 0, 1]);
});
