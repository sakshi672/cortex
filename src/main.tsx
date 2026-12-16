import React, { lazy, Suspense, useState } from "react";
import { createRoot } from "react-dom/client";
import {
  Activity,
  AudioLines,
  Box,
  Braces,
  Check,
  ChevronDown,
  Command,
  FlaskConical,
  Grid2X2,
  Menu,
  Move,
  Pause,
  Play,
  RotateCcw,
  Scan,
  SlidersHorizontal,
  Sparkles,
  X,
} from "lucide-react";
import {
  activate,
  attention,
  candidates,
  cosine,
  embedding,
  gradientStep,
  logits,
  position,
  sample,
  sampleDistribution,
  softmax,
  tokenize,
} from "./math";
import "./style.css";
const Sculpture = lazy(() => import("./Sculpture"));
const stages = [
  "Input",
  "Tokenization",
  "Embeddings",
  "Position",
  "Attention",
  "Transformer",
  "Probabilities",
  "Generation",
];
const details = [
  "Text is the starting point. Numerical representations are what the system processes.",
  "A simplified Unicode word-and-punctuation tokenizer. Up to 12 tokens; not BPE or a production tokenizer.",
  "Each token maps deterministically to four synthetic numbers. These relationships have not been learned.",
  "Sinusoidal position vectors are added to embeddings, following the representative approach in the original Transformer.",
  "Scaled dot-product attention combines value vectors. Causal masking prevents access to later tokens.",
  "A representative decoder block uses masked attention, a residual addition and normalization, then a feed-forward network and another residual and normalization.",
  "Synthetic logits become a normalized next-token distribution through softmax.",
  "Append a sampled token, then compute again with the extended context. Here the candidate logits remain a fixed teaching example.",
];
function Mark() {
  return (
    <svg
      viewBox="0 0 190 30"
      className="wordmark"
      role="img"
      aria-label="CORTEX"
    >
      <g
        fill="none"
        stroke="currentColor"
        strokeWidth="3.5"
        strokeLinejoin="miter"
      >
        <path d="M24 4H8L3 9v13l5 5h16M36 4h16l4 5v13l-4 5H36l-4-5V9zM68 27V4h16l5 5v5l-5 4H68m12 0 11 9M98 4h25m-12 0v23M154 4h-23v23h23m-23-12h18M163 4l23 23m0-23-23 23" />
      </g>
    </svg>
  );
}
function Range({
  label,
  value,
  min,
  max,
  step = 1,
  onChange,
}: {
  label: string;
  value: number;
  min: number;
  max: number;
  step?: number;
  onChange: (n: number) => void;
}) {
  return (
    <label className="range">
      <span>
        {label}
        <output>{value.toFixed(step < 1 ? 2 : 0)}</output>
      </span>
      <input
        type="range"
        aria-label={label}
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(e) => onChange(+e.target.value)}
      />
    </label>
  );
}
function Bars({ values, original }: { values: number[]; original?: number[] }) {
  return (
    <div className="bars" aria-label="Next-token probability distribution">
      {values.map((p, i) => (
        <div className="bar-row" key={i}>
          <span>{candidates[i]}</span>
          <div className="bar-track">
            {original && <i style={{ width: `${original[i] * 100}%` }} />}
            <b style={{ width: `${p * 100}%` }} />
          </div>
          <code>{(p * 100).toFixed(1)}%</code>
        </div>
      ))}
    </div>
  );
}
function AttentionLab() {
  const [query, setQuery] = useState(3);
  const [causal, setCausal] = useState(true);
  const [q, setQ] = useState(1);
  const [key, setKey] = useState(0.5);
  const words = ["The", "sky", "is", "blue"];
  const Q = [
      [1, 0],
      [0, 1],
      [1, 1],
      [q, 1],
    ],
    K = [
      [1, key],
      [0, 1],
      [1, 1],
      [1, -1],
    ],
    V = [
      [1, 0],
      [0, 2],
      [1, 1],
      [2, -1],
    ];
  const result = attention(Q, K, V, causal);
  return (
    <div className="experiment attention-experiment">
      <div className="experiment-main">
        <div className="experiment-top">
          <span className="eyebrow">SCALED DOT-PRODUCT ATTENTION</span>
          <code>QKᵀ / √dₖ</code>
        </div>
        <div className="heatmap">
          <div className="heatmap-header">
            <span />{" "}
            {words.map((w) => (
              <span key={w}>{w}</span>
            ))}
          </div>
          {result.weights.map((row, i) => (
            <div
              className={`heatmap-row ${i === query ? "selected" : ""}`}
              key={i}
            >
              <button onClick={() => setQuery(i)} aria-pressed={i === query}>
                {words[i]}
              </button>
              {row.map((w, j) => (
                <button
                  key={j}
                  onClick={() => setQuery(i)}
                  aria-label={`${words[i]} to ${words[j]}: ${(w * 100).toFixed(1)} percent`}
                  style={{
                    background: w
                      ? `rgba(115,87,232,${0.08 + w * 0.85})`
                      : "#eeefeb",
                    color: w > 0.5 ? "white" : "#36323f",
                  }}
                >
                  {causal && j > i ? "—" : w.toFixed(2)}
                </button>
              ))}
            </div>
          ))}
        </div>
        <div className="connection">
          <span className="token">{words[query]}</span>
          <div>
            {result.weights[query].map((w, i) => (
              <span
                key={i}
                style={{
                  opacity: w ? 1 : 0.35,
                  borderBottomWidth: Math.max(1, w * 9),
                }}
              >
                {words[i]} <code>{(w * 100).toFixed(0)}%</code>
              </span>
            ))}
          </div>
        </div>
        <p className="note">
          Rows are queries; columns are keys. Select a row. Line weight shows
          the calculated contribution, not an explanation of reasoning.
        </p>
      </div>
      <aside className="inspector">
        <span className="eyebrow">PARAMETER INSPECTOR</span>
        <label className="check">
          <input
            type="checkbox"
            checked={causal}
            onChange={(e) => setCausal(e.target.checked)}
          />
          Causal mask
        </label>
        <Range
          label="Query 4 · component 1"
          value={q}
          min={-3}
          max={3}
          step={0.1}
          onChange={setQ}
        />
        <Range
          label="Key 1 · component 2"
          value={key}
          min={-3}
          max={3}
          step={0.1}
          onChange={setKey}
        />
        <code>
          q = [{Q[query].join(", ")}]<br />
          k₁ = [{K[0].join(", ")}]<br />
          v₁ = [1, 0]
        </code>
        <hr />
        <p>
          Selected row sum{" "}
          <strong>
            {result.weights[query].reduce((a, b) => a + b, 0).toFixed(4)}
          </strong>
        </p>
        <p>
          Weighted output{" "}
          <code>
            [{result.output[query].map((x) => x.toFixed(3)).join(", ")}]
          </code>
        </p>
        <p className="note">
          score₁ ={" "}
          {Number.isFinite(result.scores[query][0])
            ? result.scores[query][0].toFixed(3)
            : "masked"}
          <br />
          softmax(scores) × V
        </p>
        <button
          className="text-button"
          onClick={() => {
            setQ(1);
            setKey(0.5);
            setQuery(3);
            setCausal(true);
          }}
        >
          <RotateCcw size={14} /> Reset experiment
        </button>
      </aside>
    </div>
  );
}
function GenerationLab() {
  const [temp, setTemp] = useState(0.8),
    [k, setK] = useState(6),
    [p, setP] = useState(0.95),
    [seed, setSeed] = useState(42),
    [draw, setDraw] = useState(0);
  const probs = sampleDistribution(logits, temp, k, p);
  return (
    <div className="experiment">
      <div className="experiment-main">
        <div className="experiment-top">
          <span className="eyebrow">SYNTHETIC NEXT-TOKEN DISTRIBUTION</span>
          <span className="legend">
            Original <i /> Adjusted <b />
          </span>
        </div>
        <h3 className="prompt">
          The sky is filled with <em>…</em>
        </h3>
        <Bars values={probs} original={softmax(logits)} />
        <div className="sample-output" aria-live="polite">
          <span className="eyebrow">SAMPLED TOKEN</span>
          <strong>{candidates[sample(probs, seed + draw)]}</strong>
          <button className="button violet" onClick={() => setDraw(draw + 1)}>
            Sample again
          </button>
        </div>
        <p className="note">
          Temperature → top-k → top-p → renormalize → seeded sampling. Lower
          temperature concentrates probabilities; it does not guarantee factual
          accuracy.
        </p>
      </div>
      <aside className="inspector">
        <span className="eyebrow">SAMPLING PARAMETERS</span>
        <Range
          label="Temperature"
          value={temp}
          min={0.1}
          max={2}
          step={0.05}
          onChange={setTemp}
        />
        <Range label="Top-k" value={k} min={1} max={6} onChange={setK} />
        <Range
          label="Top-p"
          value={p}
          min={0.05}
          max={1}
          step={0.05}
          onChange={setP}
        />
        <label className="field">
          Random seed
          <input
            type="number"
            min="0"
            max="100000"
            value={seed}
            onChange={(e) => {
              setSeed(
                Math.max(0, Math.min(100000, Number(e.target.value) || 0)),
              );
              setDraw(0);
            }}
          />
        </label>
        <p>{probs.filter((x) => x > 0).length} candidates retained</p>
        <code>Σ p(token) = {probs.reduce((a, b) => a + b, 0).toFixed(4)}</code>
        <button
          className="text-button"
          onClick={() => {
            setTemp(0.8);
            setK(6);
            setP(0.95);
            setSeed(42);
            setDraw(0);
          }}
        >
          <RotateCcw size={14} /> Reset experiment
        </button>
      </aside>
    </div>
  );
}
function Journey() {
  const [text, setText] = useState("The sky is filled with"),
    [stage, setStage] = useState(0),
    [selected, setSelected] = useState(0);
  const tokens = tokenize(text);
  const vectors = tokens.map(embedding);
  const pos = vectors.map((v, i) => v.map((x, j) => x + position(i)[j]));
  const weights = pos.length ? attention(pos, pos, pos).weights : [];
  return (
    <div className="journey">
      <div className="journey-input">
        <label htmlFor="sentence" className="eyebrow">
          YOUR STARTING POINT · CONCEPT MODE
        </label>
        <div>
          <input
            id="sentence"
            maxLength={120}
            value={text}
            onChange={(e) => {
              setText(e.target.value);
              setSelected(0);
            }}
            aria-label="Sentence to explore"
          />
          <button
            className="button dark"
            onClick={() => setStage((stage + 1) % 8)}
          >
            Run next stage
          </button>
        </div>
        <span className="note">
          Local, deterministic educational example · {tokens.length}/12 tokens
        </span>
      </div>
      <div
        className="stage-tabs"
        role="tablist"
        aria-label="Language processing stages"
      >
        {stages.map((s, i) => (
          <button
            key={s}
            role="tab"
            aria-selected={stage === i}
            id={`stage-${i}`}
            aria-controls="journey-panel"
            onClick={() => setStage(i)}
          >
            <span>{String(i + 1).padStart(2, "0")}</span>
            {s}
          </button>
        ))}
      </div>
      <div
        className="journey-body"
        id="journey-panel"
        role="tabpanel"
        aria-labelledby={`stage-${stage}`}
      >
        <div>
          <span className="eyebrow">
            {String(stage + 1).padStart(2, "0")} / THE LANGUAGE PIPELINE
          </span>
          <h3>
            {stages[stage]}
            <span>.</span>
          </h3>
          <p>{details[stage]}</p>
        </div>
        <div className="journey-viz">
          {!tokens.length ? (
            <p>Enter some text to begin.</p>
          ) : stage === 0 ? (
            <div className="big-input">“{text}”</div>
          ) : stage === 1 ? (
            <div className="token-list">
              {tokens.map((t, i) => (
                <span className="token" key={i}>
                  {t}
                  <small>{i}</small>
                </span>
              ))}
            </div>
          ) : stage === 2 || stage === 3 ? (
            <div className="matrix-display">
              {tokens.map((t, i) => (
                <div key={i}>
                  <span>{t}</span>
                  {(stage === 2 ? vectors : pos)[i].map((v, j) => (
                    <code
                      key={j}
                      style={{
                        background: `rgba(115,87,232,${0.06 + Math.abs(v) * 0.1})`,
                      }}
                    >
                      {v.toFixed(2)}
                    </code>
                  ))}
                </div>
              ))}
            </div>
          ) : stage === 4 ? (
            <>
              <label className="field">
                Query token
                <select
                  value={Math.min(selected, tokens.length - 1)}
                  onChange={(e) => setSelected(+e.target.value)}
                >
                  {tokens.map((t, i) => (
                    <option value={i} key={i}>
                      {t} · {i}
                    </option>
                  ))}
                </select>
              </label>
              <div className="token-list">
                {tokens.map((t, i) => (
                  <span className="token" key={i}>
                    {t}
                    <small>
                      {(
                        weights[Math.min(selected, tokens.length - 1)][i] * 100
                      ).toFixed(1)}
                      %
                    </small>
                  </span>
                ))}
              </div>
            </>
          ) : stage === 5 ? (
            <div className="block-stack">
              {[
                "Masked self-attention",
                "Add + LayerNorm",
                "Feed-forward network",
                "Add + LayerNorm",
              ].map((x, i) => (
                <div key={x}>
                  <span>{i % 2 ? "＋" : "◇"}</span>
                  {x}
                </div>
              ))}
              <small>
                Representative post-norm decoder block · diagram only
              </small>
            </div>
          ) : stage === 6 ? (
            <Bars values={softmax(logits)} />
          ) : (
            <>
              <div className="big-input">
                {text} <em>{candidates[sample(softmax(logits), 42)]}</em>
              </div>
              <button
                className="button violet"
                disabled={tokens.length >= 12}
                onClick={() => {
                  setText(`${text} ${candidates[sample(softmax(logits), 42)]}`);
                  setStage(1);
                }}
              >
                Append token & repeat
              </button>
              <p className="note">
                Fixed synthetic logits. This is not language model inference.
              </p>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
function LearningLab() {
  const [rate, setRate] = useState(0.15),
    [start, setStart] = useState(-2),
    [steps, setSteps] = useState(8);
  const trajectory = [start];
  for (let i = 0; i < steps; i++)
    trajectory.push(gradientStep(trajectory.at(-1)!, rate));
  const x = trajectory.at(-1)!;
  return (
    <div className="experiment">
      <div className="experiment-main">
        <svg
          className="loss-chart"
          viewBox="0 0 600 300"
          role="img"
          aria-label="Quadratic loss curve and calculated gradient descent trajectory"
        >
          <path d="M40 260H570M300 25V275" stroke="#dadcd7" fill="none" />
          <path
            d={`M${Array.from({ length: 101 }, (_, i) => {
              const a = -3 + i * 0.08;
              return `${60 + (a + 3) * 60},${260 - Math.min(240, (a - 1) ** 2 * 14)}`;
            }).join(" L")}`}
            stroke="#7357e8"
            strokeWidth="3"
            fill="none"
          />
          {trajectory.map((v, i) => (
            <circle
              key={i}
              cx={60 + (v + 3) * 60}
              cy={260 - Math.min(240, (v - 1) ** 2 * 14)}
              r={i === steps ? 7 : 4}
              fill={i === steps ? "#7357e8" : "#a6edce"}
            />
          ))}
          <text x="320" y="290">
            parameter x
          </text>
        </svg>
        <p>
          Loss <strong>{((x - 1) ** 2).toFixed(6)}</strong> · x{" "}
          <strong>{x.toFixed(4)}</strong> · gradient{" "}
          <strong>{(2 * (x - 1)).toFixed(4)}</strong>
        </p>
        <p className="note">
          A one-dimensional quadratic: L(x) = (x − 1)². Points show actual
          updates. Values outside the chart are clipped. Modern model training
          has far more dimensions.
        </p>
      </div>
      <aside className="inspector">
        <Range
          label="Learning rate"
          value={rate}
          min={0.01}
          max={1.1}
          step={0.01}
          onChange={setRate}
        />
        <Range
          label="Starting parameter"
          value={start}
          min={-3}
          max={4}
          step={0.1}
          onChange={setStart}
        />
        <Range
          label="Optimization steps"
          value={steps}
          min={0}
          max={30}
          onChange={setSteps}
        />
        <code>x ← x − η · 2(x − 1)</code>
        <p className="note">Try a rate above 1 to see divergence.</p>
        <button
          className="text-button"
          onClick={() => {
            setRate(0.15);
            setStart(-2);
            setSteps(8);
          }}
        >
          <RotateCcw size={14} /> Reset experiment
        </button>
      </aside>
    </div>
  );
}
function NeuralLab() {
  const [x, setX] = useState(0.6),
    [w, setW] = useState(0.8),
    [b, setB] = useState(0.1),
    [fn, setFn] = useState("Tanh");
  const hidden = [
    activate(x * w + b, fn),
    activate(x * -0.7 + 0.2, fn),
    activate(x * 0.4 - 0.1, fn),
  ];
  const out = activate(
    hidden[0] * 0.6 + hidden[1] * -0.4 + hidden[2] * 0.8,
    fn,
  );
  return (
    <div className="experiment">
      <div className="experiment-main">
        <svg
          className="network-chart"
          viewBox="0 0 600 280"
          role="img"
          aria-label="A one-input, three-hidden-unit, one-output network with calculated activations"
        >
          {hidden.map((_, i) => (
            <g key={i}>
              <line
                x1="90"
                y1="140"
                x2="300"
                y2={60 + i * 80}
                stroke="#7357e8"
                strokeWidth={i === 0 ? Math.abs(w) * 3 + 1 : 2}
              />
              <line
                x1="300"
                y1={60 + i * 80}
                x2="510"
                y2="140"
                stroke="#a0b9ac"
                strokeWidth="2"
              />
            </g>
          ))}
          {[
            [90, 140, x],
            [300, 60, hidden[0]],
            [300, 140, hidden[1]],
            [300, 220, hidden[2]],
            [510, 140, out],
          ].map(([cx, cy, v], i) => (
            <g key={i}>
              <circle
                cx={cx}
                cy={cy}
                r="34"
                fill={i === 4 ? "#a6edce" : "#eeebfa"}
                stroke="#7357e8"
              />
              <text x={cx} y={cy + 5} textAnchor="middle">
                {v.toFixed(2)}
              </text>
            </g>
          ))}
        </svg>
        <p>
          Actual forward pass · output <strong>{out.toFixed(5)}</strong>
        </p>
        <svg
          viewBox="0 0 400 100"
          className="activation-curve"
          role="img"
          aria-label={`${fn} activation curve`}
        >
          <path d="M0 50H400M200 0V100" stroke="#ddd" />
          <path
            d={`M${Array.from({ length: 101 }, (_, i) => `${i * 4},${50 - activate((i - 50) / 15, fn) * 25}`).join(" L")}`}
            fill="none"
            stroke="#7357e8"
            strokeWidth="2"
          />
        </svg>
        <p className="note">
          Solid lines are fixed weights. Adjust the first connection and its
          hidden bias. This network is not trained.
        </p>
      </div>
      <aside className="inspector">
        <Range
          label="Input x"
          value={x}
          min={-2}
          max={2}
          step={0.05}
          onChange={setX}
        />
        <Range
          label="First weight"
          value={w}
          min={-2}
          max={2}
          step={0.05}
          onChange={setW}
        />
        <Range
          label="First bias"
          value={b}
          min={-2}
          max={2}
          step={0.05}
          onChange={setB}
        />
        <label className="field">
          Activation
          <select value={fn} onChange={(e) => setFn(e.target.value)}>
            {["ReLU", "Sigmoid", "Tanh"].map((x) => (
              <option key={x}>{x}</option>
            ))}
          </select>
        </label>
        <code>
          h = f(Wx + b)
          <br />y = f([.6, −.4, .8] · h)
        </code>
        <button
          className="text-button"
          onClick={() => {
            setX(0.6);
            setW(0.8);
            setB(0.1);
            setFn("Tanh");
          }}
        >
          <RotateCcw size={14} /> Reset network
        </button>
      </aside>
    </div>
  );
}
function EmbeddingLab() {
  const words = [
    "network",
    "model",
    "tree",
    "river",
    "music",
    "design",
    "ocean",
    "system",
  ];
  const [a, setA] = useState("network"),
    [b, setB] = useState("model");
  return (
    <div className="experiment">
      <div className="experiment-main">
        <svg
          viewBox="0 0 600 320"
          className="embedding-chart"
          role="img"
          aria-label="First two coordinates of synthetic four-dimensional vectors"
        >
          {[80, 160, 240].map((y) => (
            <line key={y} x1="30" x2="570" y1={y} y2={y} stroke="#e1e3de" />
          ))}
          {words.map((w) => {
            const v = embedding(w);
            return (
              <g
                key={w}
                onClick={() => setA(w)}
                role="button"
                tabIndex={0}
                onKeyDown={(e) => {
                  if (e.key === "Enter" || e.key === " ") setA(w);
                }}
                aria-label={`Select ${w}`}
              >
                <circle
                  cx={300 + v[0] * 220}
                  cy={160 + v[1] * 120}
                  r={w === a || w === b ? 9 : 5}
                  fill={w === b ? "#8ac4aa" : "#7357e8"}
                />
                <text x={314 + v[0] * 220} y={164 + v[1] * 120}>
                  {w}
                </text>
              </g>
            );
          })}
        </svg>
        <p>
          Cosine similarity{" "}
          <strong>{cosine(embedding(a), embedding(b)).toFixed(4)}</strong>
        </p>
        <p className="note">
          Synthetic 4D vectors, not learned semantics. Plot shows the first two
          coordinates; cosine uses all four. No claim about real word meaning is
          implied.
        </p>
      </div>
      <aside className="inspector">
        {[
          [a, setA],
          [b, setB],
        ].map(([v, set], i) => (
          <label className="field" key={i}>
            Vector {i ? "B" : "A"}
            <select
              value={v as string}
              onChange={(e) => (set as (s: string) => void)(e.target.value)}
            >
              {words.map((w) => (
                <option key={w}>{w}</option>
              ))}
            </select>
          </label>
        ))}
        <code>cos(a,b) = a·b / (‖a‖‖b‖)</code>
        <button
          className="text-button"
          onClick={() => {
            setA("network");
            setB("model");
          }}
        >
          <RotateCcw size={14} /> Reset vectors
        </button>
      </aside>
    </div>
  );
}
const experiments = [
  {
    id: "language",
    name: "Language pipeline",
    icon: Braces,
    component: Journey,
  },
  {
    id: "attention",
    name: "Attention",
    icon: Grid2X2,
    component: AttentionLab,
  },
  {
    id: "generation",
    name: "Generation",
    icon: Sparkles,
    component: GenerationLab,
  },
  {
    id: "embeddings",
    name: "Embedding space",
    icon: Box,
    component: EmbeddingLab,
  },
  {
    id: "neural",
    name: "Neural networks",
    icon: Activity,
    component: NeuralLab,
  },
  {
    id: "learning",
    name: "Gradient descent",
    icon: SlidersHorizontal,
    component: LearningLab,
  },
];
function Dashboard() {
  const [active, setActive] = useState("attention");
  const exp = experiments.find((x) => x.id === active)!;
  return (
    <div className="dashboard">
      <aside className="lab-sidebar">
        <span className="eyebrow">EXPERIMENTS</span>
        {experiments.map((e) => (
          <button
            className={active === e.id ? "active" : ""}
            key={e.id}
            onClick={() => setActive(e.id)}
          >
            <e.icon size={17} />
            {e.name}
          </button>
        ))}
        <p className="note">
          Browser-local calculations.
          <br />
          No API keys. No model downloads.
        </p>
      </aside>
      <main className="lab-content">
        <div className="section-heading">
          <div>
            <span className="eyebrow">CORTEX INTELLIGENCE LAB</span>
            <h1>
              {exp.name}
              <span>.</span>
            </h1>
          </div>
          <span className="pill">Educational model</span>
        </div>
        <exp.component />
      </main>
    </div>
  );
}
function Home() {
  const [paused, setPaused] = useState(false),
    [stage, setStage] = useState(4),
    [mode, setMode] = useState("Signals"),
    [reset, setReset] = useState(0);
  return (
    <>
      <section className="hero" id="architecture">
        <div className="hero-grid">
          <div className="hero-copy">
            <div className="eyebrow hero-eyebrow">
              <span className="tiny-symbol">✳</span> INSIDE THE ARCHITECTURE OF
              INTELLIGENCE
            </div>
            <h1>
              Intelligence,
              <br />
              made <em>visible.</em>
            </h1>
            <p>
              Beyond the black box. Explore the structures
              <br className="desktop-br" /> that turn information into
              understanding.
            </p>
            <div className="hero-actions">
              <a className="button dark" href="#language">
                Enter the Architecture <Box size={16} />
              </a>
              <a className="text-button" href="/lab">
                Open Intelligence Lab <FlaskConical size={16} />
              </a>
            </div>
            <div className="hero-footnote">
              <span className="pill">C1</span>
              <span>
                A conceptual architecture.
                <br />A new perspective on intelligence.
              </span>
            </div>
          </div>
          <div className="hero-art">
            <div className="art-top">
              <span className="eyebrow">
                CORTEX C1 / COMPUTATIONAL ARCHITECTURE
              </span>
              <span className="live-label">
                <i />
                {paused ? "PAUSED" : "LIVE EXPLORATION"}
              </span>
            </div>
            <Suspense
              fallback={
                <div className="scene-loading">
                  Initializing computational geometry…
                </div>
              }
            >
              <Sculpture
                paused={paused}
                stage={stage}
                mode={mode}
                reset={reset}
                onStage={setStage}
              />
            </Suspense>
            <div className="art-annotation annotation-top">
              <span>TRANSFORMER BLOCKS</span>
              <code>Attention(Q, K, V)</code>
            </div>
            <div className="art-annotation annotation-bottom">
              <span>{stages[stage].toUpperCase()}</span>
              <code>{stage === 4 ? "softmax(QKᵀ / √dₖ)V" : "x ∈ ℝᵈ"}</code>
            </div>
            <div className="scene-controls">
              <div>
                <button
                  aria-label={
                    paused ? "Resume visualization" : "Pause visualization"
                  }
                  onClick={() => setPaused(!paused)}
                >
                  {paused ? <Play size={16} /> : <Pause size={16} />}
                </button>
                <button
                  aria-label="Reset camera"
                  onClick={() => setReset(reset + 1)}
                >
                  <RotateCcw size={16} />
                </button>
                <span />
                <select
                  aria-label="Visualization mode"
                  value={mode}
                  onChange={(e) => setMode(e.target.value)}
                >
                  {["Signals", "Layers", "Structure"].map((m) => (
                    <option key={m}>{m}</option>
                  ))}
                </select>
                <select
                  aria-label="Inspect processing stage"
                  value={stage}
                  onChange={(e) => setStage(Number(e.target.value))}
                >
                  {stages.slice(0, 7).map((name, i) => (
                    <option value={i} key={name}>
                      {name}
                    </option>
                  ))}
                </select>
              </div>
              <span>
                <Move size={13} /> Drag to explore · Scroll to zoom
              </span>
            </div>
          </div>
        </div>
        <div className="hero-bottom">
          <span>
            <i /> AN EXPLORATION, NOT A BLACK BOX.
          </span>
          <a href="#manifesto">
            SCROLL TO DISCOVER <ChevronDown size={14} />
          </a>
          <span className="coordinate">
            INFORMATION → REPRESENTATION → PREDICTION
          </span>
        </div>
      </section>
      <div className="discipline-strip">
        <span>COMPUTATIONAL INTELLIGENCE</span>
        <span>NEURAL ARCHITECTURES</span>
        <span>LANGUAGE & REPRESENTATION</span>
        <span>MACHINE PERCEPTION</span>
        <span>OPEN EXPLORATION</span>
      </div>
      <section className="manifesto section" id="manifesto">
        <div>
          <span className="eyebrow">INTELLIGENCE IS A PROCESS.</span>
          <p className="manifesto-side">
            Every prediction begins
            <br />
            with a connection.
          </p>
        </div>
        <div>
          <h2>
            Information becomes
            <br />
            <span>representation.</span>
            <br />
            Connections become
            <br />
            <em>possibilities.</em>
          </h2>
          <p>
            Intelligence isn’t a single moment. It’s a sequence of
            transformations. We make those transformations tangible, so you can
            explore the mathematics behind the machine.
          </p>
          <div className="process-words">
            {[
              "Information",
              "Representation",
              "Connection",
              "Prediction",
              "Intelligence",
            ].map((w, i) => (
              <span
                key={w}
                style={{ "--delay": `${i * 0.15}s` } as React.CSSProperties}
              >
                {w}
              </span>
            ))}
          </div>
        </div>
      </section>
      <section className="section language-section" id="language">
        <div className="section-heading">
          <div>
            <span className="eyebrow">FROM WORDS TO PREDICTIONS</span>
            <h2>
              One sentence.
              <br />A world of computation.
            </h2>
          </div>
          <p>
            Follow a sentence through the architecture.
            <br />
            Change the input. Explore every transformation.
          </p>
        </div>
        <Journey />
      </section>
      <section className="dark-section section" id="intelligence">
        <div className="section-heading">
          <div>
            <span className="eyebrow">BEYOND THE BLACK BOX.</span>
            <h2>
              Less mystery.
              <br />
              More understanding.
            </h2>
          </div>
          <p>
            Get closer to the principles.
            <br />
            Every experiment is an invitation to explore.
          </p>
        </div>
        <div className="lab-cards">
          {[
            {
              icon: Grid2X2,
              title: "Not every connection\ncarries equal weight.",
              label: "ATTENTION LAB",
              text: "Queries, keys and values. See how weighted relationships change a representation.",
              hash: "attention",
              graphic: "matrix",
            },
            {
              icon: AudioLines,
              title: "One input. Many\npossible futures.",
              label: "GENERATION LAB",
              text: "Temperature, top-k and top-p. Explore the mathematics of possibility.",
              hash: "generation",
              graphic: "probability",
            },
            {
              icon: Activity,
              title: "Connections\nthat learn.",
              label: "NEURAL NETWORKS",
              text: "Change a weight. Trace the signal. Watch a forward pass unfold.",
              hash: "neural",
              graphic: "network",
            },
          ].map((c, i) => (
            <a className="lab-card" key={c.label} href={`#${c.hash}`}>
              <div className={`card-graphic ${c.graphic}`}>
                {Array.from({ length: i === 0 ? 36 : 24 }, (_, j) => (
                  <i
                    key={j}
                    style={
                      {
                        "--i": j,
                        opacity: 0.18 + ((j * 7) % 11) / 13,
                      } as React.CSSProperties
                    }
                  />
                ))}
              </div>
              <span className="eyebrow">
                <c.icon size={14} />
                {c.label}
              </span>
              <h3>{c.title}</h3>
              <p>{c.text}</p>
              <span className="card-link">
                Explore experiment <span>＋</span>
              </span>
            </a>
          ))}
        </div>
      </section>
      <section className="section" id="attention">
        <div className="section-heading">
          <div>
            <span className="eyebrow">THE MATHEMATICS OF CONNECTION</span>
            <h2>Attention, in detail.</h2>
          </div>
          <p>
            A functional scaled dot-product experiment.
            <br />
            Real calculations. Illustrative vectors.
          </p>
        </div>
        <AttentionLab />
      </section>
      <section className="section generation-section" id="generation">
        <div className="section-heading">
          <div>
            <span className="eyebrow">A DISTRIBUTION OF POSSIBILITIES</span>
            <h2>Shape what comes next.</h2>
          </div>
          <p>
            Change the sampling parameters.
            <br />
            See the probability landscape respond.
          </p>
        </div>
        <GenerationLab />
      </section>
      <section className="section" id="neural">
        <div className="section-heading">
          <div>
            <span className="eyebrow">FOLLOW THE SIGNAL</span>
            <h2>Connections that compute.</h2>
          </div>
          <p>A small network. Every activation calculated.</p>
        </div>
        <NeuralLab />
      </section>
      <section className="section learning-section" id="learning">
        <div className="section-heading">
          <div>
            <span className="eyebrow">HOW A MODEL LEARNS</span>
            <h2>Shaped through iteration.</h2>
          </div>
          <p>Follow the gradient toward a minimum.</p>
        </div>
        <LearningLab />
      </section>
      <section className="section vision-section" id="vision">
        <span className="eyebrow">A PERSPECTIVE ON MACHINE PERCEPTION</span>
        <div className="vision-grid">
          <h2>
            Different inputs.
            <br />
            Numerical representations.
          </h2>
          <div>
            <p>
              Text can become token vectors. Images can become sequences of
              encoded patches. Audio can become time-frequency features. The
              preprocessing depends on the modality and the architecture.
            </p>
            <div className="modality-row">
              <span>
                <Braces />
                Text / tokens
              </span>
              <span>
                <Scan />
                Image / patches
              </span>
              <span>
                <AudioLines />
                Audio / features
              </span>
            </div>
            <p className="note">
              Conceptual overview only. C1 is fictional; this project does not
              run multimodal inference. Architectures vary in how they align or
              combine representations.
            </p>
          </div>
        </div>
      </section>
      <section className="section research" id="research">
        <div>
          <span className="eyebrow">
            BUILT ON PRINCIPLES. OPEN TO EXPLORATION.
          </span>
          <h2>
            Curiosity, with
            <br />a scientific foundation.
          </h2>
          <p>
            Our demonstrations build on established ideas, with their
            simplifications in plain sight.
          </p>
          <a className="button dark" href="/lab">
            Enter Intelligence Lab <FlaskConical size={16} />
          </a>
        </div>
        <div className="reference-list">
          {[
            [
              "Attention Is All You Need",
              "Vaswani et al. · 2017",
              "https://arxiv.org/abs/1706.03762",
            ],
            [
              "Natural Language Processing with Deep Learning",
              "Stanford CS224N",
              "https://web.stanford.edu/class/cs224n/",
            ],
            [
              "How to generate text",
              "Hugging Face · sampling guide",
              "https://huggingface.co/blog/how-to-generate",
            ],
            [
              "Technical notes & limitations",
              "Equations, provenance and assumptions",
              "/TECHNICAL_REFERENCES.md",
            ],
          ].map(([title, sub, url]) => (
            <a
              key={title}
              href={url}
              target={url.startsWith("https") ? "_blank" : undefined}
              rel="noreferrer"
            >
              <span>
                {title}
                <small>{sub}</small>
              </span>
              <span>＋</span>
            </a>
          ))}
        </div>
      </section>
      <section className="closing">
        <span className="eyebrow">CORTEX C1</span>
        <h2>
          Inside the architecture
          <br />
          of <em>possibility.</em>
        </h2>
        <a href="/lab" className="button dark">
          Explore Intelligence <Command size={16} />
        </a>
      </section>
    </>
  );
}
function App() {
  const [menu, setMenu] = useState(false);
  const lab = location.pathname.startsWith("/lab");
  const nav = [
    ["Architecture", "architecture"],
    ["Language Lab", "language"],
    ["Neural Networks", "neural"],
    ["Intelligence Lab", "intelligence"],
    ["Vision", "vision"],
    ["Learning", "learning"],
    ["Research", "research"],
  ];
  return (
    <>
      <a href="#main" className="skip-link">
        Skip to content
      </a>
      <header className="header">
        <a href="/" aria-label="CORTEX home">
          <Mark />
        </a>
        <nav className={menu ? "nav open" : "nav"} aria-label="Main navigation">
          {nav.map(([label, id]) => (
            <a
              key={id}
              href={id === "intelligence" ? "/lab" : `${lab ? "/" : ""}#${id}`}
              onClick={() => setMenu(false)}
            >
              {label}
            </a>
          ))}
        </nav>
        <a className="header-cta" href="/lab">
          <span>Explore Intelligence</span>
          <span>＋</span>
        </a>
        <button
          className="menu-toggle"
          aria-label={menu ? "Close navigation" : "Open navigation"}
          aria-expanded={menu}
          onClick={() => setMenu(!menu)}
        >
          {menu ? <X /> : <Menu />}
        </button>
      </header>
      <div id="main">{lab ? <Dashboard /> : <Home />}</div>
      <footer className="footer">
        <div className="footer-top">
          <a href="/" aria-label="CORTEX home">
            <Mark />
          </a>
          <span>Intelligence, made visible.</span>
          <a href="/TECHNICAL_REFERENCES.md">Technical references</a>
        </div>
        <p>
          CORTEX is an independent conceptual design and educational
          visualization project. C1 is a fictional AI architecture.
          Demonstrations are simplified educational models unless explicitly
          identified as real model inference.
        </p>
        <div className="footer-bottom">
          <span>
            © {new Date().getFullYear()} CORTEX · A conceptual exploration.
          </span>
          <span>
            <Check size={12} /> No paid APIs · All calculations run locally
          </span>
        </div>
      </footer>
    </>
  );
}
createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>,
);
