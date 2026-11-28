"""DeepEval metrics configuration for LangChain RAG evaluation.

Uses the runtime Chat LLM configured in the project via config.get_chatllm().
"""

import sys
from pathlib import Path
from typing import Optional, List

# Ensure repo root is in sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from deepeval.models.base_model import DeepEvalBaseLLM
from deepeval.metrics import (
    AnswerRelevancyMetric,
    FaithfulnessMetric,
    ContextualRelevancyMetric,
    GEval,
)
from deepeval.test_case import SingleTurnParams
from config import get_chatllm


class ConfigChatLLM(DeepEvalBaseLLM):
    """Custom DeepEval LLM judge wrapper around config.get_chatllm().

    Dynamically inherits whatever LLM provider and model is configured in the
    workspace at runtime (e.g., Google Gemini, OpenAI, Ollama, etc.).
    """

    def __init__(self, *args, **kwargs):
        self._llm = get_chatllm()
        model_name = getattr(self._llm, "model_name", None) or getattr(
            self._llm, "model", "config-runtime-llm"
        )
        super().__init__(model=str(model_name), *args, **kwargs)

    def load_model(self):
        return self._llm

    def _extract_text(self, res) -> str:
        content = getattr(res, "content", res)
        if isinstance(content, list):
            return "".join(
                c.get("text", "") if isinstance(c, dict) else str(c)
                for c in content
            )
        return str(content)

    def generate(self, prompt: str, schema=None) -> str:
        llm = self.load_model()
        if schema is not None and hasattr(llm, "with_structured_output"):
            try:
                return llm.with_structured_output(schema).invoke(prompt)
            except Exception:
                pass
        res = llm.invoke(prompt)
        return self._extract_text(res)

    async def a_generate(self, prompt: str, schema=None) -> str:
        llm = self.load_model()
        if schema is not None and hasattr(llm, "with_structured_output"):
            try:
                return await llm.with_structured_output(schema).ainvoke(prompt)
            except Exception:
                pass
        res = await llm.ainvoke(prompt)
        return self._extract_text(res)

    def get_model_name(self) -> str:
        return self.name or "config-runtime-llm"


# Instantiate the evaluation judge model
eval_judge_llm = ConfigChatLLM()

# Core RAG Metrics
answer_relevancy = AnswerRelevancyMetric(
    threshold=0.7,
    model=eval_judge_llm,
    include_reason=True,
)

faithfulness = FaithfulnessMetric(
    threshold=0.7,
    model=eval_judge_llm,
    include_reason=True,
)

contextual_relevancy = ContextualRelevancyMetric(
    threshold=0.3,
    model=eval_judge_llm,
    include_reason=True,
)

# Custom GEval for Reva Assistant Rule Adherence
reva_rule_adherence = GEval(
    name="RevaRuleAdherence",
    criteria=(
        "Evaluate adherence to the Reva assistant contract:\n"
        "1. Grounding / Fallback: If the question cannot be answered using the provided context, "
        "the response MUST state strictly: 'We don't have any knowledge related to [topic].'\n"
        "2. Citations: If information is found in context, the response should cite the source at the end "
        "in the exact format: `(Filename: <name>, Page: <num>)`. It must NEVER expose internal file paths, "
        "UUIDs, or vector database internals.\n"
        "3. Conciseness: Responses must be direct, factual, and free of conversational fluff."
    ),
    evaluation_params=[
        SingleTurnParams.INPUT,
        SingleTurnParams.ACTUAL_OUTPUT,
        SingleTurnParams.EXPECTED_OUTPUT,
    ],
    threshold=0.7,
    model=eval_judge_llm,
)

# Standard evaluation metric lists
RAG_EVAL_METRICS = [
    faithfulness,
    answer_relevancy,
    contextual_relevancy,
    reva_rule_adherence,
]

# Fast smoke run metrics (relevancy + rule adherence)
SMOKE_METRICS = [
    answer_relevancy,
    faithfulness,
    reva_rule_adherence,
]
