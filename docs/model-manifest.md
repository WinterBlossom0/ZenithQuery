# Model Manifest

## Inference Model

- **Model**: Qwen3-4B (Apache 2.0, 4B parameters)
- **HuggingFace ID**: `Qwen/Qwen3-4B`
- **Profile**: `Qwen3-4B-Instruct`
- **Runtime**: `transformers` with 4-bit NF4 quantization (bitsandbytes)
- **VRAM**: ~2.2 GB with NF4 weights
- **Context**: 32,768 tokens
- **Prompt format**: ChatML (`<|im_start|>system\n...<|im_end|>`)
- **Target**: CUDA GPU (no CPU fallback — strict mode)

### Why Qwen3-4B

- Outperforms Mistral-7B and Phi-4 on reasoning benchmarks (2026)
- 4B params fits comfortably in 6GB VRAM with NF4
- Apache 2.0 license — fully open
- Native 32K context window
- Strong medical reasoning via chain-of-thought

## Retrieval Encoder

- **Model**: `NeuML/pubmedbert-base-embeddings`
- **Runtime**: `sentence-transformers`
- **Embedding dimension**: 768
- **Training**: PubMed title-abstract pairs

## TurboQuant KV Cache Compression

- **Source**: arXiv:2504.19874 (Google Research)
- **Compression**: ~2.9x at 3.5 bits/channel
- **Method**: Residual quantization with QJL transform
- **Pin**: `TURBO_QUANT_SOURCE=google-research/turboquant-arxiv-2504.19874`

## Validation

- Download script fails fast on missing/denied model access.
- No alternate repository fallback is allowed (strict mode).
- GPU required — `RuntimeError` raised if no CUDA device available.
