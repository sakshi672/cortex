# Technical references, equations and limitations

Reviewed during implementation on 7 December 2026. All project demonstrations use synthetic values unless stated otherwise. No pretrained model is loaded.

## Sources

- Vaswani et al., [Attention Is All You Need](https://arxiv.org/html/1706.03762v7), sections 3.1–3.5: scaled dot-product attention, causal decoder masking, residuals, normalization and sinusoidal positions.
- Stanford [CS224N](https://web.stanford.edu/class/cs224n/) and [Transformer lecture](https://web.stanford.edu/class/cs224n/slides_w25/cs224n-2025-lecture08-transformers.pdf): educational context on transformer components.
- Patrick von Platen, Hugging Face, [How to generate text](https://huggingface.co/blog/how-to-generate): temperature, top-k, nucleus sampling and autoregressive factorization.
- Hugging Face [generation strategies](https://huggingface.co/docs/transformers/main/en/generation_strategies): decoding strategies. This project implements the math directly without Transformers runtime.

## Attention

Q has shape n×d, K m×d, V m×dv. Scores S = QKᵀ / sqrt(d). Causal self-attention masks j > i with negative infinity before row-wise softmax. A = softmax(S); output = AV. Every ordinary row sums to 1. An entirely masked row returns zero weights rather than NaN. Invalid matrix dimensions/nonfinite values throw. Softmax subtracts the maximum score for stability.

The Attention Lab has explicit Q=[[1,0],[0,1],[1,1],[q,1]], K=[[1,k],[0,1],[1,1],[1,-1]], V=[[1,0],[0,2],[1,1],[2,-1]]. Sliders control q and k. Selected query, scores, weights and output all use the same attention result. Attention weights are contributions within this example, not definitive explanations of a model's reasoning.

## Language journey

Tokenization is Unicode letters/numbers grouped into words plus separate punctuation. It ignores whitespace, caps at 12 tokens and is explicitly not BPE. A string hash feeds deterministic sine values, producing four-dimensional synthetic embeddings with no learned semantics. Positional encoding uses PE(p,2i)=sin(p/10000^(2i/d)) and PE(p,2i+1)=cos(p/10000^(2i/d)), d=4. Other transformer architectures may use different position methods.

Attention uses the positioned vectors directly as Q, K and V (identity projections), with causal masking. The block diagram is a representative post-normalization decoder: attention → add and normalize → feed-forward → add and normalize. It does not execute a trained transformer block or expose real model activations. Synthetic logits [2.8,2.2,1.5,1.2,0.8,0.2] correspond to clouds, stars, possibility, light, birds and silence. They remain fixed when text changes. Appending a token shows the iterative structure only; it is not conditional language inference.

## Sampling

Apply temperature to logits: z'=z/T, T>0. Softmax produces probabilities. Sort descending; top-k keeps k candidates and renormalizes. Top-p then keeps the smallest prefix whose cumulative normalized mass reaches p, including the crossing candidate. Renormalize again before sampling. This explicitly chosen order matters when filters combine. A seeded 32-bit Mulberry32 generator provides reproducible demonstration draws; it is not a cryptographic generator. Sampling does not evaluate factual truth.

## Secondary experiments

Cosine similarity is a·b/(||a|| ||b||); a zero vector returns 0 by convention. Synthetic 4D embeddings are plotted using the first two coordinates, not a learned dimensionality reduction. Cosine uses all four coordinates.

The untrained network is 1→3→1. Hidden weights [w,-0.7,0.4], biases [b,0.2,-0.1], output weights [0.6,-0.4,0.8], output bias 0. All layers use the chosen activation: ReLU=max(0,x), sigmoid=1/(1+exp(-x)), tanh. No backpropagation or training is implied.

Gradient descent uses L(x)=(x-1)^2, gradient 2(x-1), update x←x-η·2(x-1). For 0<η<1 it converges; η=1 oscillates unless at the minimum; η>1 diverges. The chart clips values beyond its bounds. This 1D example does not represent an observable LLM loss landscape.

## Artistic and fictional elements

C1 and CORTEX are fictional. The 3D sculpture shows seven abstract connected planes and instanced nodes. Connections and pulses are designed geometry, not attention weights or a model trace. Stage selection changes highlighted geometry. It is not coupled to laboratory matrix values. Vision is editorial only; no images are processed. No accuracy, latency, training corpus or parameter-count claims are made.
