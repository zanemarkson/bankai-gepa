"""GEPA loop as a LangGraph state machine.

seed ─► propose ─(minibatch improved?)─► evaluate ─┐
           ▲  └──────────── no ─────────────────────┤
           └──────────── iters left ────────────────┘──► finalize

- propose : Pareto-select a parent, run it on a train minibatch, critic reflects on
            the trace and writes a child instruction, child is run on the same minibatch.
- evaluate: accepted child is scored on the full Pareto (val) set and joins the pool.
- finalize: best candidate by val accuracy; seed vs best are scored on held-out test.
"""
import random
from collections import Counter
from operator import add
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph

from .agents import Classifier, Critic
from .config import load_skill


class State(TypedDict, total=False):
    pool: list[dict]                       # candidates: id, parent, iter, instruction, diagnosis, val_scores, val_acc
    history: Annotated[list[dict], add]    # one event per iteration
    iteration: int
    pending: dict                          # child awaiting full val evaluation
    result: dict


def acc(scores: list[int]) -> float:
    return sum(scores) / max(len(scores), 1)


def pareto_select(pool: list[dict], rng: random.Random) -> dict:
    """GEPA selection: keep non-dominated candidates that are best on >=1 val instance,
    sample proportionally to how many instances they win."""
    n = len(pool[0]["val_scores"])
    best = [max(c["val_scores"][i] for c in pool) for i in range(n)]
    wins = Counter(c["id"] for i in range(n) if best[i] for c in pool if c["val_scores"][i] == best[i])

    def dominated(c):
        return any(
            d is not c and all(x >= y for x, y in zip(d["val_scores"], c["val_scores"])) and d["val_scores"] != c["val_scores"]
            for d in pool
        )

    front = [c for c in pool if wins[c["id"]] and not dominated(c)] or pool
    return rng.choices(front, weights=[wins[c["id"]] or 1 for c in front])[0]


def build_graph(  data: dict, task_llm, critic_llm, max_iters: int, minibatch: int
                , concurrency: int, seed: int):
    rng = random.Random(seed)
    classify = Classifier(task_llm, data["labels"], concurrency)
    critic = Critic(critic_llm, data["labels"])

    def seed_node(_: State):
        instruction = load_skill("classifier")[1]
        scores = [r["score"] for r in classify(instruction, data["val"])]
        c0 = dict(id=0, parent=None, iter=0, instruction=instruction
                  , diagnosis="(seed)", val_scores=scores, val_acc=acc(scores))
        print(f"[seed] val acc = {c0['val_acc']:.3f}")
        return {"pool": [c0], "iteration": 0}

    def propose(s: State):
        it = s["iteration"] + 1
        parent = pareto_select(s["pool"], rng)
        batch = rng.sample(data["train"], minibatch)
        p_recs = classify(parent["instruction"], batch)
        prop = critic(parent["instruction"], p_recs)
        c_recs = classify(prop.new_instruction, batch)
        p_mb, c_mb = acc([r["score"] for r in p_recs]), acc([r["score"] for r in c_recs])
        ok = c_mb > p_mb
        print(f"[iter {it:>2}] parent #{parent['id']} mb {p_mb:.2f} -> child {c_mb:.2f}  {'ACCEPT' if ok else 'reject'}")
        event = dict(iter=it, parent=parent["id"], parent_mb=p_mb, child_mb=c_mb, accepted=ok,
                     diagnosis=prop.diagnosis, instruction=prop.new_instruction)
        pending = dict(parent=parent["id"], iter=it, instruction=prop.new_instruction, diagnosis=prop.diagnosis) if ok else None
        return {"iteration": it, "pending": pending, "history": [] if ok else [event]}

    def evaluate(s: State):
        c = dict(s["pending"], id=len(s["pool"]))
        c["val_scores"] = [r["score"] for r in classify(c["instruction"], data["val"])]
        c["val_acc"] = acc(c["val_scores"])
        print(f"           -> candidate #{c['id']} val acc = {c['val_acc']:.3f}")
        event = dict(iter=c["iter"], parent=c["parent"], accepted=True, child_id=c["id"], val_acc=c["val_acc"],
                     diagnosis=c["diagnosis"], instruction=c["instruction"])
        return {"pool": s["pool"] + [c], "pending": None, "history": [event]}

    def finalize(s: State):
        pool = s["pool"]
        best = max(pool, key=lambda c: (c["val_acc"], -c["id"]))
        test = {}
        for c in {0: pool[0], best["id"]: best}.values():
            recs = classify(c["instruction"], data["test"])
            test[c["id"]] = dict(acc=acc([r["score"] for r in recs]),
                                 errors=Counter(f"{r['label']} -> {r['pred']}" for r in recs if not r["score"]).most_common(10))
        print(f"[final] seed test {test[0]['acc']:.3f}  |  best #{best['id']} test {test[best['id']]['acc']:.3f}")
        return {"result": {"best_id": best["id"], "test": test}}

    def next_step(s: State):
        return "propose" if s["iteration"] < max_iters else "finalize"

    g = StateGraph(State)
    for name, fn in [("seed", seed_node), ("propose", propose), ("evaluate", evaluate), ("finalize", finalize)]:
        g.add_node(name, fn)
    g.add_edge(START, "seed")
    g.add_edge("seed", "propose")
    g.add_conditional_edges("propose", lambda s: "evaluate" if s.get("pending") else next_step(s),
                            ["evaluate", "propose", "finalize"])
    g.add_conditional_edges("evaluate", next_step, ["propose", "finalize"])
    g.add_edge("finalize", END)
    return g.compile()
