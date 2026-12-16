# Implementation report

## Delivered scope

Standalone React/TypeScript project in the existing empty `cortex` workspace. No files in any other project were changed.

- Original modular SVG CORTEX wordmark, C1 mark and connected-information symbol.
- Porcelain and ink editorial homepage with custom procedural graphics, manifesto, experiment links, scientific sources and visible project disclosure.
- Lazy-loaded Three.js sculpture with instanced nodes, connected layers, distinct input blocks/output columns, signal animation, orbit/zoom controls, clickable stages, three visualization modes, pause and camera reset.
- Eight-stage input-to-generation journey, Unicode token teaching model, deterministic 4D embeddings, sinusoidal positions, causal attention visualization, representative transformer block diagram, probabilities and repeated token append.
- Functional Attention Lab with editable query/key components, query selection, causal mask, heatmap, weighted connections, row normalization and output vectors.
- Functional Generation Lab with original/adjusted distributions, temperature, top-k, top-p, seed, candidate retention and repeatable sampling.
- Standalone `/lab` dashboard with six working modules: language, attention, generation, embeddings, neural networks and gradient descent.
- Additional experiments: original-vector cosine comparison, untrained feed-forward network with activation curves, quadratic optimization trajectory.
- Responsive CSS, native controls, focus states, skip link, text/numeric chart alternatives, reduced-motion handling and WebGL SVG fallback.
- README, design system, asset provenance, technical references and static deployment configuration.

## Actual verification

- Dependency installation: passed after approved execution outside the Windows sandbox; npm reported zero vulnerabilities.
- Production build: passed (`tsc -b && vite build`).
- TypeScript: passed as the first phase of the production build.
- ESLint: passed with no findings.
- Final regression after seeded-sampling and accessibility changes: production build, TypeScript, lint and all 17 mathematical tests passed again.
- HTTP checks: homepage, `/lab` and `/TECHNICAL_REFERENCES.md` each returned 200 from the local Vite server.
- Mathematical tests: 17 passed, 0 failed. Covers matrix products, shape validation, stable softmax, attention scaling, causal masking, row normalization, output vectors, temperature, top-k, top-p, filter order, reproducible sampling, cosine, activations, a known forward pass, gradient descent, Unicode tokenization and positional encoding.
- Browser UI inspection: attempted. Browser integration host was unavailable; native Chrome app access then timed out waiting for approval. No rendered screenshots were obtained.
- Desktop/mobile layouts, console errors, WebGL failure behavior, animation controls and reduced-motion behavior therefore remain unverified in a real browser. Their code paths are implemented; a successful build is not claimed as browser verification.

## Performance observations

Final production build: HTML 0.67 KB, CSS 28.10 KB (6.86 KB gzip), main JS 264.91 KB (82.13 KB gzip), lazy 3D chunk 513.50 KB (129.47 KB gzip). Vite warns that the 3D chunk exceeds 500 KB uncompressed. No frame-rate or Lighthouse benchmark was measured.

Only one WebGL scene is mounted. Pixel ratio caps at 1.65; instanced rendering covers repeated nodes. Rendering skips offscreen and hidden documents. Reduced motion freezes signal progression. Font loading is optional with local fallbacks. The lab route does not mount the sculpture. GPU geometry and materials are disposed on unmount.

## Scientific assumptions and limitations

All vectors, attention examples and candidate logits are synthetic. No model weights or real inference are included. The input journey recomputes embeddings/positions/attention from text, while output logits intentionally remain a fixed teaching distribution. The transformer block is diagrammatic. The 3D sculpture is an abstraction and is not driven by attention matrix values. The embedding chart is a 2D coordinate slice of synthetic 4D vectors. The neural network supports forward propagation, not training. Optimization is a 1D quadratic example.

## Not implemented

Real Model Mode, BPE tokenizer, real embeddings, 3D embedding navigation, classification training, local image upload/convolution, object detection, executable multimodal architecture, retrieval, inference infrastructure simulation, generative asset interface/export and four campaign posters. The Vision section is a labelled conceptual explanation. No navigation control advertises a nonexistent functional experiment.

## Recommended follow-up

Complete browser QA at desktop and 390px width; check WebGL context loss and reduced motion with browser emulation, keyboard traversal and console. Profile the sculpture on a low-power phone before increasing visual complexity. Add convolution as the next self-contained P1 experiment. Add genuine model inference only with provenance, explicit download size/progress and opt-in loading. Split the single application component file into feature folders if the scope grows.
