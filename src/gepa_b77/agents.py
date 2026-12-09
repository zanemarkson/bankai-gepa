"""
Classifier agent + Critic (for RSI) agent. Prompts are loaded from skills/.
"""

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from .config import load_skill


class Prediction(BaseModel):
    rationale: str = Field(description="One short sentence explaining the choice.")
    label: str = Field(description="Exactly one label from the list.")


class Proposal(BaseModel):
    diagnosis: str = Field(description="Why the failures happened (2-4 sentences).")
    new_instruction: str = Field(description="The complete improved instruction.")


class Classifier:
    def __init__(self, llm, labels: list[str], concurrency: int = 8):
        self.chain = llm.with_structured_output(Prediction)
        self.labels, self.cfg = labels, {"max_concurrency": concurrency}

    def __call__(self, instruction: str, rows: list[dict]) -> list[dict]:
        system = f"{instruction}\n\n## Labels\n" + "\n".join(self.labels)
        outs = self.chain.batch(
            [[SystemMessage(system), HumanMessage(r["text"])] for r in rows], self.cfg, return_exceptions=True
        )
        recs = []
        for r, o in zip(rows, outs):
            pred, why = (o.label.strip(), o.rationale) if isinstance(o, Prediction) else ("<error>", str(o)[:200])
            recs.append({**r, "pred": pred, "rationale": why, "score": int(pred == r["label"])})
        return recs


class Critic:
    def __init__(self, llm, labels: list[str]):
        self.chain = llm.with_structured_output(Proposal)
        self.template = load_skill("critic")[1]
        self.labels = labels

    def __call__(self, instruction: str, records: list[dict]) -> Proposal:
        examples = "\n\n".join(
            f"{'✓' if r['score'] else '✗'} Query: {r['text']}\n  Gold: {r['label']} | Predicted: {r['pred']}\n"
            f"  Classifier rationale: {r['rationale']}"
            for r in records
        )
        prompt = self.template.format(
            current_instruction=instruction, examples=examples, labels=", ".join(self.labels)
        )
        return self.chain.invoke([HumanMessage(prompt)])
