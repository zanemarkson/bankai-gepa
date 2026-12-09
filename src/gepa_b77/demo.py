"""Report a finished run: seed prompt & metrics -> prompt evolution -> final prompt & results."""
import difflib
import json
import sys
from pathlib import Path

# OK this is super extra ... but why not ... Not easy to set up though ...
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from .config import RUNS_DIR

con = Console()


def diff(a: str, b: str) -> Text:
    t = Text()
    for line in difflib.unified_diff(a.splitlines(), b.splitlines(), lineterm="", n=0):
        if line.startswith(("---", "+++", "@@")):
            continue
        t.append(line + "\n", style="green" if line.startswith("+") else "red")
    return t


def trajectory(pool: dict, cid: int) -> list[int]:
    chain = []
    while cid is not None:
        chain.append(cid)
        cid = pool[cid]["parent"]
    return chain[::-1]


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else RUNS_DIR / "latest"
    run = json.loads((path / "run.json").read_text(encoding="utf-8"))
    pool = {c["id"]: c for c in run["pool"]}
    seed, best = pool[0], pool[run["best_id"]]
    test = {int(k): v for k, v in run["test"].items()}

    con.rule(f"[bold]GEPA x Banking77[/]  task={run['models']['task']}  critic={run['models']['critic']}")
    con.print(f"sizes {run['sizes']}  |  config {run['config']}\n")

    # I. Original prompt + metrics
    con.print(Panel(seed["instruction"], title="I. Original prompt (skills/classifier)", border_style="yellow"))
    con.print(f"   val acc [bold]{seed['val_acc']:.3f}[/]   test acc [bold]{test[0]['acc']:.3f}[/]\n")

    # II. Every iteration. Print out and present.
    t = Table(title="II. Optimization epochs")
    for col in ("iter", "parent", "minibatch Δ", "decision", "val acc", "critic diagnosis"):
        t.add_column(col, overflow="fold")
    for e in run["history"]:
        mb = f"{e['parent_mb']:.2f}->{e['child_mb']:.2f}" if "parent_mb" in e else "↑"
        dec = f"[green]accept -> #{e['child_id']}[/]" if e["accepted"] else "[red]reject[/]"
        t.add_row(str(e["iter"]), f"#{e['parent']}", mb, dec, f"{e['val_acc']:.3f}" if "val_acc" in e else "–",
                  e["diagnosis"][:160])
    con.print(t)

    # III. How the prompt changed along the winning trajectory
    chain = trajectory(pool, best["id"])
    con.print(f"\nIII. trajectory of best prompt: {' -> '.join(f'#{i}' for i in chain)}")
    for a, b in zip(chain, chain[1:]):
        c = pool[b]
        con.print(Panel(diff(pool[a]["instruction"], c["instruction"]),
                        title=f"#{a} -> #{b}  (iter {c['iter']}, val {pool[a]['val_acc']:.3f} -> {c['val_acc']:.3f})",
                        subtitle=c["diagnosis"][:120], border_style="cyan"))

    # IV. Final prompt + results
    con.print(Panel(best["instruction"], title=f"IV. Final prompt (#{best['id']})", border_style="green"))
    r = Table(title="Results")
    for col in ("prompt", "val acc", "test acc"):
        r.add_column(col)
    r.add_row("seed #0", f"{seed['val_acc']:.3f}", f"{test[0]['acc']:.3f}")
    r.add_row(f"best #{best['id']}", f"{best['val_acc']:.3f}", f"{test[best['id']]['acc']:.3f}")
    con.print(r)
    gain = test[best["id"]]["acc"] - test[0]["acc"]
    con.print(f"test accuracy Δ = [bold {'green' if gain >= 0 else 'red'}]{gain:+.3f}[/]")
    con.print("Top remaining confusions (gold -> pred):")
    for pair, n in test[best["id"]]["errors"]:
        con.print(f"  {n:>3}  {pair}")
    con.print(f"\nOptimized skill: {path / 'classifier.SKILL.md'}  (copy to skills/classifier/SKILL.md to adopt)")


if __name__ == "__main__":
    main()
