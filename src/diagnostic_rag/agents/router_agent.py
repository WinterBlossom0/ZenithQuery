"""
Router Agent - Triage via structured JSON from LLM

Decides whether to call RAG tool or answer directly.
Uses the shared LLMEngine to output a structured JSON decision.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from ..core.settings import settings
from ..inference.llm_engine import LLMEngine

logger = logging.getLogger(__name__)


SYSTEM_PROMPT = (
    "You are ZenithQuery's routing agent. Classify the user query and respond "
    "with ONLY a valid JSON object. No markdown, no explanation, no <think> blocks.\n\n"
    "Respond with this exact JSON schema:\n"
    '{"call_rag": <true|false>, "needs_clarification": <true|false>, "clarifying_question": "<question or empty string>", "reason": "<short reason>"}\n\n'
    "call_rag = true for ANY medical content: symptoms, diagnoses, treatments, "
    "drugs, clinical questions, lab results, imaging, age/sex + symptom combos, "
    "follow-up answers to prior clinical questions, severity ratings, durations, "
    "body part mentions, pain descriptions. When in doubt, set call_rag=true.\n"
    "call_rag = false ONLY for: pure greetings (\"hi\"), farewells (\"bye\"), "
    "thanks, or small talk with zero medical content.\n"
    "needs_clarification = true ONLY when the very first user message is a single "
    "non-specific word with no symptoms, no body part, no duration (e.g. \"help me\" "
    "or \"I'm sick\"). If there is conversation history, ALWAYS set "
    "needs_clarification=false and let the RAG pipeline handle follow-ups."
)


class RouterAgent:
    """Router Agent that triages queries via structured JSON from the LLM.

    Decides whether a query requires full RAG retrieval or can be answered
    directly. Uses the shared LLMEngine to produce a structured JSON
    decision containing call_rag, needs_clarification, and reason fields.

    Attributes:
        engine: Shared LLMEngine instance for text generation.
    """

    def __init__(self, engine: LLMEngine) -> None:
        """Initialize the router agent.

        Args:
            engine: Shared LLMEngine instance.
        """
        self.engine = engine

    def _compress_kv(self, result: dict[str, Any]) -> None:
        """Post-generation KV cache compression tracking.

        Args:
            result: Dict returned by generate_from_prompt containing past_key_values.
        """
        pkv = result.get("past_key_values")
        if pkv is not None:
            stats = self.engine.compress_kv_cache(pkv)
            if stats.get("status") != "turbo_quant_disabled":
                logger.debug(
                    "Router KV: %s layers, %s vectors, %.1fx compress, %.2fMB → %.2fMB",
                    stats.get("kv_layers", 0),
                    stats.get("compressed_vectors", 0),
                    stats.get("compression_ratio", 0),
                    stats.get("original_kv_bytes", 0),
                    stats.get("compressed_kv_bytes", 0),
                )

    def decide(
        self,
        query: str,
        chat_history: list[dict[str, str]] | None = None,
    ) -> dict[str, Any]:
        """Classify a query and decide whether to invoke RAG.

        Delegates to the LLM. The LLM sees the last 10 turns so it can
        distinguish a cold-start query from a follow-up answer.

        Args:
            query: User query text.
            chat_history: Recent turns. Up to the last 10 are passed to
                the LLM as explicit context so it routes follow-ups
                (short answers to prior clarifying questions) the same
                way it routes the original question — to RAG.

        Returns:
            Dict with keys: call_rag, needs_clarification,
            clarifying_question, and reason.

        Raises:
            ValueError: If the LLM returns unparseable output.
        """
        history_block = ""
        if chat_history:
            turns = chat_history[-10:]
            lines = [
                f"{t.get('role', 'user').upper()}: {t.get('content', '')[:400]}"
                for t in turns
            ]
            history_block = (
                "\nRECENT CONVERSATION (most recent last). Treat the "
                "current query as a follow-up continuing this exchange:\n"
                + "\n".join(lines)
                + "\n"
            )

        prompt = (
            f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
            f"<|im_start|>user\n{history_block}Query: {query}\n\nJSON:<|im_end|>\n"
            f"<|im_start|>assistant\n{{"
        )
        result = self.engine.generate_from_prompt(prompt, max_tokens=settings.max_tokens)
        self._compress_kv(result)
        raw = "{" + result["answer"]
        decision = self._parse_decision(raw)
        if decision.get("needs_clarification"):
            decision["call_rag"] = False
        return decision

    def _parse_decision(self, text: str) -> dict[str, Any]:
        """Parse the LLM's JSON decision output.

        Handles Qwen3.6 ``<think>...</think>`` reasoning blocks and
        optional markdown code fences around the JSON object.

        Args:
            text: Raw LLM output.

        Returns:
            Dict with keys ``call_rag``, ``needs_clarification``,
            ``clarifying_question``, ``reason``.

        Raises:
            ValueError: If no valid JSON object can be extracted or
                ``json.loads`` fails. Strict mode — no fallbacks.
        """
        text = text.strip()
        # Qwen3 thinking mode: strip <think>...</think> block
        if "<think>" in text:
            think_end = text.find("</think>")
            if think_end != -1:
                text = text[think_end + len("</think>"):].strip()
            else:
                text = text.split("<think>")[-1].strip()
        if text.startswith("```"):
            lines = text.split("\n")
            text = "\n".join(lines[1:-1]) if lines[-1].startswith("```") else text[3:]
            text = text.strip()
        start = text.find("{")
        end = -1
        if start != -1:
            depth = 0
            for i in range(start, len(text)):
                if text[i] == '{':
                    depth += 1
                elif text[i] == '}':
                    depth -= 1
                    if depth == 0:
                        end = i
                        break
        if start == -1 or end == -1:
            raise ValueError(
                f"Strict Mode Violation: Router LLM produced no JSON object. "
                f"Raw output (first 200 chars): {text[:200]}"
            )

        try:
            obj = json.loads(text[start:end + 1])
            return {
                "call_rag": bool(obj["call_rag"]),
                "needs_clarification": bool(obj.get("needs_clarification", False)),
                "clarifying_question": str(obj.get("clarifying_question", "")),
                "reason": str(obj.get("reason", "llm_decision")),
            }
        except (json.JSONDecodeError, KeyError) as e:
            raise ValueError(
                f"Strict Mode Violation: Invalid JSON from router LLM: {e}"
            ) from e

def ask_clarifying_question(self, query: str) -> str:
        """Ask the user a clarifying question to disambiguate a vague query.

        Args:
            query: The original user query.

        Returns:
            A short clarifying question string.
        """
        prompt = (
            f"<|im_start|>system\nYou are ZenithQuery. Ask one short clarifying question when the user request is too vague to route safely. "
            f"Do not answer the medical question yet.<|im_end|>\n<|im_start|>user\nQuery: {query}\n\nReturn only the clarifying question.<|im_end|>\n<|im_start|>assistant\n"
        )
        result = self.engine.generate_from_prompt(prompt, max_tokens=settings.max_tokens)
        self._compress_kv(result)
        return result["answer"].strip()

    def answer_direct(self, query: str) -> str:
        """Generate a direct conversational response without RAG.

        Used for casual queries (greetings, thanks) that do not require
        medical knowledge retrieval.

        Args:
            query: User query text.

        Returns:
            A friendly, concise response string.
        """
        prompt = (
            f"<|im_start|>system\nYou are ZenithQuery, a helpful medical assistant. "
            f"Give a friendly, concise response.<|im_end|>\n<|im_start|>user\n{query}<|im_end|>\n<|im_start|>assistant\n"
        )
        result = self.engine.generate_from_prompt(prompt, max_tokens=settings.max_tokens)
        self._compress_kv(result)
        return result["answer"].strip()

    def answer_direct(self, query: str) -> str:
        """Generate a direct conversational response without RAG.

        Used for casual queries (greetings, thanks) that do not require
        medical knowledge retrieval.

        Args:
            query: User query text.

        Returns:
            A friendly, concise response string.
        """
        prompt = (
            f"<|im_start|>system\nYou are ZenithQuery, a helpful medical assistant. "
            f"Give a friendly, concise response.<|im_end|>\n<|im_start|>user\n{query}<|im_end|>\n<|im_start|>assistant\n"
        )
        result = self.engine.generate_from_prompt(prompt, max_tokens=settings.max_tokens)
        return result["answer"].strip()

    def get_greeting(self) -> str:
        """Generate a greeting response.

        Returns:
            A friendly greeting string from the assistant.
        """
        return self.answer_direct("hello")
