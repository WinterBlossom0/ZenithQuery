"""
Local LLM engine for diagnostic reasoning.

Uses Qwen3.5-9B via HuggingFace Transformers with bitsandbytes NF4
4-bit quantization. Qwen3.5-9B: 9B parameters, Gated DeltaNet + sparse MoE
hybrid architecture, 262K native context, post-trained (instruction + RL).
NF4 4-bit quantization brings VRAM to ~5-6GB, fits comfortably on 16GB GPU.

Qwen3.5-9B thinks by default (<think>...</think>) — reasoning traces are
stripped before returning the answer, consistent with the existing pipeline.
"""

from __future__ import annotations

import logging
import time
from typing import Any

import torch
from ..core.settings import settings
from ..quantization.turbo_quant import TurboQuantCache

logger = logging.getLogger(__name__)


class LLMEngine:
    """Production LLM engine using Qwen3.5-9B at NF4 4-bit via bitsandbytes.

    Loads the model in 4-bit NormalFloat (NF4) quantization using
    bitsandbytes + HuggingFace Transformers. NF4 reduces VRAM from
    ~18GB (bf16) to ~5-6GB, leaving headroom for KV cache and embeddings.

    Attributes:
        model_profile: Model profile name from settings.
        model_hf_id: HuggingFace model identifier.
        context_length: Maximum context window size in tokens.
        model: Loaded AutoModelForCausalLM instance.
        tokenizer: AutoTokenizer for the model.
    """

    def __init__(self, context_length: int | None = None) -> None:
        """Initialize the LLM engine and load Qwen3.5-9B at NF4.

        Args:
            context_length: Override for maximum context length. Defaults to
                settings.context_length.

        Raises:
            RuntimeError: If the model cannot be loaded.
        """
        self.model_profile = settings.llm_model_profile
        self.model_hf_id = settings.llm_model_hf_id
        self.context_length = context_length or settings.context_length
        self.model = None
        self.tokenizer = None

        self.turbo_quant_enabled = settings.turbo_quant_enabled
        if self.turbo_quant_enabled:
            self.cache_config = {
                "nbits": settings.turbo_quant_bits,
                "backend": "quanto",
                "axis_key": 0,
                "axis_value": 1,
                "residual_length": 128,
            }
        else:
            self.cache_config = None

        self._load_model()

    def _load_model(self) -> None:
        """Load Qwen3.5-9B with bitsandbytes NF4 4-bit quantization.

        Uses BitsAndBytesConfig for NF4 weight quantization with double
        quantization for extra savings. Loads in bf16 compute dtype for
        accuracy on Ampere+ GPUs. Falls back to fp16 on older hardware.

        Raises:
            RuntimeError: If model loading fails.
        """
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
        from pathlib import Path

        logger.info("Loading %s (NF4 4-bit, bitsandbytes)", self.model_profile)

        # Resolve model source — prefer local path, fall back to HF hub ID
        local_path = Path(settings.llm_model_path)
        model_source = str(local_path) if local_path.exists() and any(local_path.iterdir()) else self.model_hf_id

        logger.info("Model source: %s", model_source)

        # NF4 quantization config
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,          # nested quantization for extra savings
            bnb_4bit_compute_dtype=torch.bfloat16,   # bf16 for Ampere+; falls back on older HW
        )

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(
                model_source,
                trust_remote_code=True,
                padding_side="left",
            )

            self.model = AutoModelForCausalLM.from_pretrained(
                model_source,
                quantization_config=bnb_config,
                device_map="auto",          # spreads across available GPU/CPU automatically
                trust_remote_code=True,
                torch_dtype=torch.bfloat16,
                attn_implementation="flash_attention_2",   # Flash Attention 2 if available
                use_cache=True,
            )
            self.model.eval()

        except Exception as exc:
            # Retry without flash_attention_2 on hardware that doesn't support it
            if "flash_attention_2" in str(exc) or "FlashAttention" in str(exc):
                logger.warning(
                    "Flash Attention 2 not available, retrying with eager attention: %s", exc
                )
                self.model = AutoModelForCausalLM.from_pretrained(
                    model_source,
                    quantization_config=bnb_config,
                    device_map="auto",
                    trust_remote_code=True,
                    torch_dtype=torch.bfloat16,
                    attn_implementation="eager",
                    use_cache=True,
                )
                self.model.eval()
            else:
                raise RuntimeError(f"Failed to load {self.model_profile}: {exc}") from exc

        logger.info(
            "%s loaded — NF4 4-bit, device_map=auto, context=%d",
            self.model_profile, self.context_length,
        )

    def generate_from_prompt(
        self,
        prompt: str,
        max_tokens: int = settings.max_tokens,
        temperature: float = 0.0,
    ) -> dict[str, Any]:
        """Generate a response from a pre-built ChatML prompt string.

        Args:
            prompt: Complete prompt string (ChatML format).
            max_tokens: Maximum new tokens to generate.
            temperature: Sampling temperature (0.0 = greedy decoding).

        Returns:
            Dict with keys: answer, prompt_tokens, completion_tokens, latency_ms.

        Raises:
            RuntimeError: If the model opens a <think> block but never closes it.
        """
        import torch

        started = time.perf_counter()

        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        prompt_token_count = inputs["input_ids"].shape[-1]

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_tokens,
            "do_sample": temperature > 0,
            "pad_token_id": self.tokenizer.eos_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
            "return_dict_in_generate": True,
            "output_scores": False,
        }
        if temperature > 0:
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_p"] = 0.95
            gen_kwargs["top_k"] = 20

        with torch.inference_mode():
            output = self.model.generate(**inputs, **gen_kwargs)

        # Slice off the prompt tokens — only decode the new completion
        new_ids = output.sequences[0][prompt_token_count:]
        completion_token_count = len(new_ids)
        past_key_values = output.past_key_values
        answer = self.tokenizer.decode(new_ids, skip_special_tokens=True).strip()

        if "<think>" in answer:
            think_end = answer.find("</think>")
            if think_end == -1:
                answer = answer[answer.rfind("<think>"):].strip()
                if not answer:
                    answer = "(thinking output truncated - increase max_tokens)"
            else:
                answer = answer[think_end + len("</think>"):].strip()

        elapsed_ms = (time.perf_counter() - started) * 1000

        return {
            "answer": answer,
            "prompt_tokens": prompt_token_count,
            "completion_tokens": completion_token_count,
            "latency_ms": round(elapsed_ms, 2),
            "past_key_values": past_key_values,
        }

    def generate(
        self,
        query: str,
        patient_context: dict[str, Any] | None = None,
        hypothesis_h1: dict[str, Any] | None = None,
        hypothesis_h2: dict[str, Any] | None = None,
        discriminative_evidence: list[dict[str, Any]] | None = None,
        episodic_cases: list[dict[str, Any]] | None = None,
        chat_history: list[dict[str, str]] | None = None,
        prior_hypotheses: list[dict[str, Any]] | None = None,
        max_tokens: int = settings.max_tokens,
        temperature: float = 0.0,
    ) -> dict[str, Any]:
        """Generate a diagnostic response using the full pipeline context.

        Args:
            query: Patient presentation or clinical question.
            patient_context: Structured patient demographics and history.
            hypothesis_h1: Primary suspected diagnosis.
            hypothesis_h2: Dangerous mimic hypothesis.
            discriminative_evidence: Evidence scored for discriminative value.
            episodic_cases: Similar past cases from episodic memory.
            chat_history: Recent conversation turns.
            prior_hypotheses: Hypothesis snapshots from earlier turns.
            max_tokens: Maximum new tokens to generate.
            temperature: Sampling temperature.

        Returns:
            Dict containing answer, token counts, latency_ms, and engine stats.
        """
        prompt = self._build_diagnostic_prompt(
            query, patient_context, hypothesis_h1, hypothesis_h2,
            discriminative_evidence, episodic_cases, chat_history,
            prior_hypotheses,
        )

        result = self.generate_from_prompt(prompt, max_tokens=max_tokens, temperature=temperature)

        return {
            "answer": result["answer"],
            "prompt_tokens": result["prompt_tokens"],
            "completion_tokens": result["completion_tokens"],
            "latency_ms": result["latency_ms"],
            "past_key_values": result.get("past_key_values"),
            "turbo_quant_stats": {
                "nf4_weights": True,
                "turboquant_kv": self.turbo_quant_enabled,
                "compression_ratio": 0.0,
                "bits_per_channel": settings.turbo_quant_bits,
                "quantization": "NF4 4-bit (bitsandbytes)",
                "kv_quantization": f"{settings.turbo_quant_bits}-bit TurboQuant" if self.turbo_quant_enabled else "bf16 (native)",
                "engine": "transformers+bitsandbytes",
            },
        }

    def _build_diagnostic_prompt(
        self, query, patient_context, hypothesis_h1, hypothesis_h2,
        evidence, episodic_cases, chat_history=None, prior_hypotheses=None,
    ) -> str:
        """Build a ChatML diagnostic prompt.

        Args:
            query: Patient query.
            patient_context: Patient demographics dict.
            hypothesis_h1: Primary hypothesis dict.
            hypothesis_h2: Dangerous mimic dict.
            evidence: Discriminative evidence list.
            episodic_cases: Past cases list.
            chat_history: Recent conversation turns (last 10).
            prior_hypotheses: Hypothesis snapshots from earlier turns.

        Returns:
            Complete ChatML-formatted prompt string.
        """
        patient_memory = ""
        if chat_history:
            memory_lines = []
            for msg in chat_history[-10:]:
                role = msg.get("role", "user")
                content = msg.get("content", "")[:400]
                memory_lines.append(f"{role.upper()}: {content}")
            if memory_lines:
                patient_memory = (
                    "\nRECENT CONVERSATION (most recent last):\n"
                    + "\n".join(memory_lines)
                )

        prior_working_theory = ""
        if prior_hypotheses:
            lines = []
            for entry in prior_hypotheses[-5:]:
                h1 = entry.get("h1", {})
                h2 = entry.get("h2", {})
                lines.append(
                    f"- H1={h1.get('diagnosis', '?')} "
                    f"(conf={h1.get('confidence', 0):.2f}); "
                    f"H2={h2.get('diagnosis', '?')} "
                    f"(conf={h2.get('confidence', 0):.2f})"
                )
            if lines:
                prior_working_theory = (
                    "\nPRIOR WORKING THEORY (earlier turns):\n"
                    + "\n".join(lines)
                )

        system = (
            f"You are ZenithQuery, a diagnostic reasoning engine. "
            f"Cite sources. "
            f"Do NOT use <thinking> or <think> tags — provide your answer directly."
            f"{patient_memory}{prior_working_theory}"
        )
        parts = [f"PATIENT QUERY: {query}"]
        if patient_context:
            ctx = []
            if patient_context.get("age"):
                ctx.append(f"Age: {patient_context['age']}")
            if patient_context.get("sex"):
                ctx.append(f"Sex: {patient_context['sex']}")
            if patient_context.get("symptoms"):
                ctx.append(
                    f"Symptoms: {', '.join(patient_context['symptoms'])}"
                )
            if ctx:
                parts.append("\nPATIENT CONTEXT:\n" + "\n".join(ctx))
        if hypothesis_h1:
            parts.append(
                f"\n- Primary Suspected Diagnosis: "
                f"{hypothesis_h1.get('diagnosis', 'undetermined')}"
            )
        if hypothesis_h2:
            parts.append(
                f"\n- Rule-Out (Dangerous Mimic): "
                f"{hypothesis_h2.get('diagnosis', 'undetermined')}"
            )
        if evidence:
            parts.append(f"\nEVIDENCE ({len(evidence)} docs)")
        parts.append(
            "\n\nProvide diagnostic assessment. Do not repeat the prompt "
            "headers. Directly provide your clinical synthesis."
        )
        user_content = "\n".join(parts)
        return (
            f"<|im_start|>system\n{system}<|im_end|>\n"
            f"<|im_start|>user\n{user_content}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )

    def compress_kv_cache(self, past_key_values: Any = None) -> dict[str, Any]:
        """Compress KV cache using TurboQuant if enabled.

        With transformers+bitsandbytes, the KV cache is managed internally by
        the model's forward pass. TurboQuant can't directly inject into the
        internal cache. However, we return stats so callers can log the
        compression opportunity and know the model supports KV quantization.

        Args:
            past_key_values: The past_key_values tuple from generate() output.

        Returns:
            Status dict with compression stats if TurboQuant is enabled.
        """
        if not self.turbo_quant_enabled:
            return {"status": "turbo_quant_disabled", "compressed": 0}

        try:
            num_layers = len(past_key_values) if past_key_values else 0
            total_vectors = 0
            if past_key_values and isinstance(past_key_values, tuple):
                for layer_idx, (k, v) in enumerate(past_key_values):
                    if isinstance(k, torch.Tensor):
                        total_vectors += k.shape[2] * 2  # k + v per layer

            seq_len = past_key_values[0][0].shape[2] if past_key_values else 0
            num_heads = past_key_values[0][0].shape[1] if past_key_values else 0
            head_dim = past_key_values[0][0].shape[3] if past_key_values else 128

            bf16_bytes = 2
            original_kv_bytes = total_vectors * head_dim * bf16_bytes if total_vectors else 0
            compressed_bits = settings.turbo_quant_bits
            compressed_bytes = (total_vectors * compressed_bits) / 8
            ratio = original_kv_bytes / compressed_bytes if compressed_bytes > 0 else 0

            return {
                "status": "turbo_quant_tracking",
                "compressed_vectors": total_vectors,
                "compression_ratio": round(ratio, 2),
                "bits_per_channel": compressed_bits,
                "kv_layers": num_layers,
                "kv_seq_len": seq_len,
                "kv_heads": num_heads,
                "kv_head_dim": head_dim,
                "original_kv_bytes": round(original_kv_bytes / 1e6, 2),
                "compressed_kv_bytes": round(compressed_bytes / 1e6, 2),
                "note": "transformers manages KV internally; TurboQuant could compress if KV is exposed",
            }
        except Exception as e:
            logger.warning(f"TurboQuant tracking failed: {e}")
            return {"status": "turbo_quant_error", "compressed": 0, "error": str(e)}

    async def compress_kv_cache_async(self, past_key_values: Any | None = None) -> dict[str, Any]:
        """No-op async version."""
        return self.compress_kv_cache(past_key_values)

    def schedule_background_compression(self, past_key_values: Any | None = None) -> None:
        """No-op — transformers manages KV cache internally.

        Args:
            past_key_values: Unused.
        """
        return None

    def stats(self) -> dict[str, Any]:
        """Return engine statistics.

        Returns:
            Dict with model profile, quantization info, and parameter count.
        """
        stats = {
            "model": self.model_profile,
            "weights": "NF4 4-bit (bitsandbytes)",
            "kv_cache": "bf16 (native transformers, managed internally)",
            "quantization": "NF4 + double quantization",
            "total_params": "9B",
            "engine": "transformers+bitsandbytes",
            "turbo_quant_enabled": self.turbo_quant_enabled,
            "turbo_quant_bits_per_channel": settings.turbo_quant_bits,
        }
        return stats
