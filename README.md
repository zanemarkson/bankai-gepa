# GEPA × Banking77

GEPA-style RSI (reflective prompt evolution) with LangGraph, used to tune a Banking77 intent classifier's prompt.
Batch-only, no user interaction; when it finishes, `gepa-demo` shows the whole evolution.

## Quick start

You need to deal with `.env` on your own ...

```bash
uv sync
uv run gepa-optimize        # run GEPA -> runs/<ts>/ and runs/latest/
uv run gepa-demo            # show results (or: uv run gepa-demo runs/<ts>)
```

## Layout
```
skills/
  classifier/SKILL.md   # classifier seed instruction (the object GEPA evolves)
  critic/SKILL.md       # critic / reflection prompt ({current_instruction} {examples} {labels})
src/gepa_b77/
  config.py    # load_dotenv, model factory (GPT-5.6 / Gemini 3.8 Flash), skill loader
  data.py      # Banking77 (PolyAI CSV, cached under data/); stratified val = Pareto set
  agents.py    # Classifier (structured output) + Critic
  gepa.py      # LangGraph: seed -> propose -> evaluate -> … -> finalize
  optimize.py  # entry point, writes run.json + classifier.SKILL.md
  demo.py      # report
```

## The GEPA loop
1. **Seed**: load `skills/classifier`, score on val (the Pareto set).
2. **Propose**: pick a parent from the **Pareto frontier** (non-dominated candidates that are best on at least one val example, sampled by win count) -> run it on a train minibatch -> the **critic** reads the trace (gold / pred / rationale) and writes a new instruction -> run the child on the same minibatch (technically this is GEPA-1).
3. **Gate**: if the child does better on the minibatch, go to **evaluate** (full val, joins the pool); otherwise reject.
4. **Finalize**: best = highest val accuracy; run seed and best on the held-out **test** set.

Metric: classification accuracy (exact label match). The label list and output schema are added by code and are not part of the evolved text.

## Demo output
I. original prompt + val/test accuracy -> II. per-iteration table (minibatch delta, accept/reject, critic diagnosis) -> III. diff of each step along the best prompt's lineage -> IV.final prompt, seed vs best results, top remaining confusions.

## Changing prompts
- Just edit `skills/*/SKILL.md`; no code changes needed.
- Literal `{}` in the critic template must be written as `{{}}` (it is filled in with `str.format`).
- To adopt the optimized prompt: `cp runs/latest/classifier.SKILL.md skills/classifier/SKILL.md`.

## Cost / budget
Set in `.env`: `MAX_ITERS`, `MINIBATCH`, `N_VAL`, `N_TEST`. Rough call count:
`N_VAL + iters×2×MINIBATCH + accepted×N_VAL + 2×N_TEST`.
Model IDs are read from `OPENAI_MODEL` / `GEMINI_MODEL`, so you can change them if the official names differ.
