"""LLM-as-judge grading with structured outputs.

The judge compares the agent's answer with a reference answer. Structured outputs
guarantee a parseable verdict, and the rubric is explicit so grades are reproducible.
"""

from __future__ import annotations

from typing import Any, Literal

import anthropic
from pydantic import BaseModel, Field

JUDGE_PROMPT = """\
You are grading an AI assistant's answer against a reference answer written by a domain expert.

<question>{question}</question>
<reference_answer>{reference}</reference_answer>
<assistant_answer>{answer}</assistant_answer>

Grade with this rubric:
- correct: states every key fact in the reference (numbers must match; formatting may differ) \
and contains no contradicting claims.
- partially_correct: gets the main point but misses or misstates a secondary detail.
- incorrect: wrong, missing the main point, or contradicts the reference.

If the reference says the information is not available, the answer is correct only if it \
clearly says the knowledge base does not contain it, without inventing an answer.

Also report whether the answer abstained (said it could not find the information).
"""


class Verdict(BaseModel):
    reasoning: str = Field(description="One or two sentences explaining the grade.")
    grade: Literal["correct", "partially_correct", "incorrect"]
    abstained: bool

    @property
    def score(self) -> float:
        return {"correct": 1.0, "partially_correct": 0.5, "incorrect": 0.0}[self.grade]


class LLMJudge:
    def __init__(self, model: str, client: Any | None = None):
        self.model = model
        self.client = client if client is not None else anthropic.Anthropic()

    def grade(self, question: str, reference: str, answer: str) -> Verdict:
        response = self.client.beta.messages.parse(
            model=self.model,
            max_tokens=4000,
            output_config={"effort": "low"},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            messages=[
                {
                    "role": "user",
                    "content": JUDGE_PROMPT.format(question=question, reference=reference, answer=answer),
                }
            ],
            output_format=Verdict,
        )
        if response.stop_reason == "refusal" or response.parsed_output is None:
            return Verdict(reasoning="Judge did not return a verdict.", grade="incorrect", abstained=False)
        return response.parsed_output
