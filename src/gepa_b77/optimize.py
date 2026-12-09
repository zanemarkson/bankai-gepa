"""Run GEPA and save runs/<timestamp>/{run.json, classifier.SKILL.md}."""
import json
import os
import shutil
from datetime import datetime

from .config import RUNS_DIR, env_int, get_llm, load_skill, render_skill
from .data import load_splits
from .gepa import build_graph


def main():
    cfg = dict(max_iters=env_int("MAX_ITERS", 12), minibatch=env_int("MINIBATCH", 16),
               concurrency=env_int("CONCURRENCY", 8), seed=env_int("SEED", 0))
    data = load_splits(env_int("N_TRAIN", 400), env_int("N_VAL", 154), env_int("N_TEST", 500), cfg["seed"])
    (task_llm, task_name), (critic_llm, critic_name) = get_llm("task"), get_llm("critic")
    print(f"task={task_name} critic={critic_name} | train/val/test = "
          f"{len(data['train'])}/{len(data['val'])}/{len(data['test'])}")

    graph = build_graph(data, task_llm, critic_llm, **cfg)
    state = graph.invoke({}, {"recursion_limit": 4 * cfg["max_iters"] + 10})

    out = RUNS_DIR / datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True)
    pool = [{k: v for k, v in c.items() if k != "val_scores"} for c in state["pool"]]
    run = dict(config=cfg, models=dict(task=task_name, critic=critic_name),
               sizes={k: len(data[k]) for k in ("train", "val", "test")},
               pool=pool, history=state["history"], **state["result"])
    (out / "run.json").write_text(json.dumps(run, indent=2, ensure_ascii=False, default=str), encoding="utf-8")

    meta, _ = load_skill("classifier")
    best = next(c for c in pool if c["id"] == run["best_id"])
    meta["description"] = f"GEPA-optimized (candidate #{best['id']}, val {best['val_acc']:.3f}, {task_name})"
    (out / "classifier.SKILL.md").write_text(render_skill(meta, best["instruction"]), encoding="utf-8")

    latest = RUNS_DIR / "latest"
    shutil.rmtree(latest, ignore_errors=True)
    shutil.copytree(out, latest)
    print(f"saved -> {os.path.relpath(out)}  (run `uv run gepa-demo`)")


if __name__ == "__main__":
    main()
