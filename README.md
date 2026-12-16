# CORTEX — Intelligence, made visible.

A standalone, browser-local educational website for a fictional AI research brand. C1 is fictional. The project prioritizes the P0 experience and selected small P1 experiments. No API keys, backend, accounts, model weights or inference services.

## Run

Requires Node 22+ and npm. In PowerShell use `npm.cmd` if script execution policy blocks `npm`.

```sh
npm install
npm run dev
npm run test
npm run lint
npm run typecheck
npm run build
npm run preview
```

The dev server defaults to http://127.0.0.1:5173. `/` contains the editorial homepage and experiments; `/lab` is the standalone experiment workspace. Server fallback must send application routes to index.html.

## Design and technology

Porcelain editorial grids, a custom path-based modular wordmark, ink typography and violet computational geometry. React 19, TypeScript, Vite, Three.js, custom CSS, Lucide icons. No UI component framework. Google Fonts are optional network requests with system fallbacks; computation and visualizations work without them.

## Structure

- `src/main.tsx`: navigation, editorial sections, reusable experiment components and lab route.
- `src/math.ts`: pure mathematical logic shared by visuals and tests.
- `src/Sculpture.tsx`: dynamically imported WebGL renderer and orbit controls.
- `src/style.css`: design tokens, desktop, tablet, mobile, focus and motion styles.
- `tests/math.test.ts`: independently known numeric expectations.
- `public/brand`: editable SVG identity assets.
- `public/TECHNICAL_REFERENCES.md`: served educational equations and provenance.

The sculpture is an artistic abstraction, not an activation viewer. Instanced nodes reduce geometry submissions; device pixel ratio is capped at 1.65. Offscreen and hidden documents stop rendering. Geometry, observers and animation frames are cleaned up on unmount. WebGL creation/context loss has an SVG fallback. Reduced motion stops signal movement and removes transitions.

## Computational scope

Unicode word/punctuation tokenization (12 token teaching cap); synthetic deterministic 4D vectors; sinusoidal positional encoding; scaled dot-product attention with causal masks; sampling with temperature, top-k then top-p; synthetic cosine comparison; adjustable 1→3→1 forward pass; quadratic gradient descent. The transformer block is a structural illustration, not implemented transformer inference. The generation journey uses fixed synthetic logits independent of input. The separate attention and sampling labs expose their full numeric state.

## Deployment

Build with `npm run build`, then serve `dist/` on any static host. Configure history fallback to `/index.html` for `/lab`. On Netlify `public/_redirects` is copied automatically. On Vercel the included `vercel.json` routes non-file requests to the application. No secrets or server environment variables are required. No deployment has been performed by creating the local source.

## Optional models and limitations

Model Mode, real embeddings, vision convolution/upload, retrieval, infrastructure simulation, and generative export are not implemented. They should be added only with documented provenance, explicit loading controls and resource budgets. No pretend model outputs, benchmark claims or generated citations are included. See IMPLEMENTATION_REPORT.md for actual verification and limits.
