# ZenithQuery

Medical diagnostic RAG system with production-grade quantization for 16GB GPUs.

## Architecture

### LLM Engine
- **Mistral-7B-Instruct-v0.3** with dual quantization:
  - **NF4 4-bit weights**: ~3.6GB vs 14GB BF16 (bitsandbytes)
  - **TurboQuant KV cache**: 3.5 bits/channel (~2.9x compression on attention states)
- Reference: [TurboQuant arXiv:2504.19874](https://arxiv.org/abs/2504.19874)

### Retrieval
- **Embedding**: PubMedBERT (768-dim, medical domain)
- **Vector Index**: FAISS (production) / TurboVec (when available)
- **Two-layer retrieval**: 
  1. Guideline knowledge base
  2. Episodic resolved-case memory

### Reasoning
- Dual-hypothesis: `suspected diagnosis` vs `dangerous mimic`
- Self-correcting chain-of-thought
- Provenance-first responses with exact source citations

## Requirements

- Python 3.13
- Node.js 20+
- NVIDIA GPU with CUDA
- ~16GB VRAM

## Quick Start

```bash
# Backend
pip install -r requirements.txt
python run.py

# Frontend (in another terminal)
cd frontend && npm run dev
```

## TurboVec Integration

[TurboVec](https://github.com/RyanCodrai/turbovec) is a faster alternative to FAISS built on TurboQuant.
It provides 12-20% speedup over FAISS on ARM and matches/beats on x86.

**Installation** (requires Rust toolchain):
```bash
pip install turbovec
```

**Usage**:
```python
from turbovec import TurboQuantIndex

index = TurboQuantIndex(dim=768, bit_width=4)
index.add(embeddings)
index.write("index.tq")
```

**Note**: TurboVec requires Rust to build. On Windows, use WSL or Linux. FAISS is used as fallback.

## API Endpoints

| Endpoint | Description |
|----------|-------------|
| `GET /health` | Health check |
| `POST /diagnose` | Primary diagnosis endpoint |
| `POST /session/create` | Create patient session |
| `POST /session/turn` | Add conversation turn |
| `POST /session/resolve` | Mark case as resolved |

## Production Safety

- No fallback models in production mode
- No regex-based clinical extraction
- Explicit uncertainty reporting when evidence insufficient
- Every clinical claim includes source attribution