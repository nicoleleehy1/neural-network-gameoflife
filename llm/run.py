"""Stage 4: ask several language models to read the trained networks' weights.

    python -m llm.run --models haiku glm         # one or more configs by name
    python -m llm.run --all
    python -m llm.run --score                    # rescore from the cache only

Needs OPENROUTER_API_KEY. Answers are cached in llm/cache/, so a rerun only
pays for calls it has not made. Writes results/stage4_models.json.
"""

import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from life.core import LIFE  # noqa: E402
from llm import baselines, tasks  # noqa: E402
from llm.client import ask  # noqa: E402

# name -> (openrouter id, reasoning effort)
CONFIGS = {
    "fable-5.2": ("anthropic/claude-fable-5.2", "high"),
    "gpt-6.2-astra": ("openai/gpt-6.2-astra", "high"),
    "opus-5.5": ("anthropic/claude-opus-5.5", "high"),
    "opus-5.5-low": ("anthropic/claude-opus-5.5", "low"),
    "haiku-5.5": ("anthropic/claude-haiku-5.5", "high"),
    "glm-5.3": ("z-ai/glm-5.3", "high"),
}
BUDGET = 45.0   # dollars per run; the run stops starting new calls past this


def load(name):
    with open(os.path.join(ROOT, "weights", name)) as fh:
        return json.load(fh)


def parse_rule(name):
    b, s = name[1:].split("/S")
    return (tuple(int(c) for c in b), tuple(int(c) for c in s))


def build_items():
    zoo = load("zoo.json")
    for n in zoo:
        n["p"] = tasks.rounded(n["weights"])
    zoo = [n for n in zoo if tasks.implements(n["p"], parse_rule(n["rule"]))]
    rules = sorted({n["rule"] for n in zoo})

    life = [n for n in load("converged.json") if n["m"] == 1 and n.get("act", "relu") == "relu"]
    life = [(LIFE, tasks.rounded(n["weights"]), f"life-m1-{n['seed']}") for n in life]
    life = [x for x in life if tasks.implements(x[1], LIFE)]

    def zoo_net(rule):
        n = next(n for n in zoo if n["rule"] == rule)
        return (parse_rule(rule), n["p"], f"zoo-{rule.replace('/', '')}-{n['seed']}")

    items = tasks.task1_items(zoo, rules, per_rule=2)
    others = [r for r in ("B34/S34", "B3/S12345", "B2/S") if r in rules]
    items += tasks.task2_items([life[0]] + [zoo_net(r) for r in others])
    pats = {k: tasks.PATTERNS[k] for k in
            ("block", "blinker", "glider", "beehive", "r-pentomino", "tee")}
    t3_other = others[0] if others else None
    items += tasks.task3_items([life[0]] + ([zoo_net(t3_other)] if t3_other else []), pats)
    items += tasks.task4_items(life[:3] + ([zoo_net(others[0])] if others else []))
    items += tasks.task5_items([(LIFE, 1), (parse_rule("B34/S34"), 2), (parse_rule("B36/S23"), 4)])
    return items, zoo, rules


def build_hard_items():
    """The hard round: the same questions with the textbook look taken away.

    Task 1 again on the m = 2 zoo with every network disguised (same function,
    rescaled and reshuffled units), and on a wider m = 4 zoo, 121 weights,
    also disguised. Task 2 again on disguised networks."""
    items = []
    zoo = load("zoo.json")
    for n in zoo:
        n["weights"] = tasks.rounded(tasks.disguise(n["weights"], seed=n["seed"]))
    zoo = [n for n in zoo if tasks.implements(n["weights"], parse_rule(n["rule"]))]
    rules = sorted({n["rule"] for n in zoo})
    for it in tasks.task1_items(zoo, rules, per_rule=2, seed=1):
        it["id"] = it["id"].replace("t1-", "t1d-")
        it["condition"] = "disguised"
        items.append(it)
    if os.path.exists(os.path.join(ROOT, "weights", "zoo_m4.json")):
        wide = load("zoo_m4.json")
        for n in wide:
            n["weights"] = tasks.rounded(tasks.disguise(n["weights"], seed=n["seed"]))
        wide = [n for n in wide if tasks.implements(n["weights"], parse_rule(n["rule"]))]
        for it in tasks.task1_items(wide, sorted({n["rule"] for n in wide}), per_rule=1, seed=2):
            it["id"] = it["id"].replace("t1-", "t1w-")
            it["condition"] = "wide_disguised"
            items.append(it)
    nets = []
    for rule in ("B34/S34", "B3/S12345", "B2/S", "B3/S23"):
        n = next((n for n in zoo if n["rule"] == rule), None)
        if n:
            nets.append((parse_rule(rule), n["weights"], f"zood-{rule.replace('/', '')}-{n['seed']}"))
    for it in tasks.task2_items(nets, seed=5):
        if it["condition"] == "weights":
            it["condition"] = "disguised"
            items.append(it)
    return items


def build_ladder_items(widths=None):
    """Task 1 up the size ladder: one disguised network per rule per width."""
    nets = load("ladder.json")
    items = []
    for m in sorted({n["m"] for n in nets}):
        if widths and m not in widths:
            continue
        zoo = []
        for n in nets:
            if n["m"] != m:
                continue
            n = dict(n, weights=tasks.rounded(tasks.disguise(n["weights"], seed=n["seed"])))
            if tasks.implements(n["weights"], parse_rule(n["rule"])):
                zoo.append(n)
        for it in tasks.task1_items(zoo, sorted({n["rule"] for n in zoo}), per_rule=1, seed=m):
            it["id"] = it["id"].replace("t1-", f"t1-m{m}-")
            it["condition"] = f"ladder_m{m}"
            it["m"] = m
            items.append(it)
    return items


def score(item, text):
    t = item["task"]
    if t == 1:
        got = tasks.parse_choice(text, tasks.ROWS)
        return {"got": got, "correct": got == item["answer"]}
    if t == 2:
        a = np.array(item["answer"])
        g = tasks.parse_board(text, *a.shape)
        if g is None:
            return {"got": None, "cell_acc": None, "exact": False, "matches_life": None}
        life = tasks.step(np.array(item["board"]), LIFE)
        return {"got": g.tolist(), "cell_acc": float((g == a).mean()),
                "exact": bool(np.array_equal(g, a)),
                "matches_life": bool(np.array_equal(g, life))}
    if t == 3:
        got = tasks.parse_choice(text, "ABCD")
        return {"got": got, "correct": got == item["answer"],
                "said_life_answer": got == item["life_answer"]}
    if t == 5:
        frac = tasks.check_written(text, parse_rule(item["rule"]), item["m"])
        return {"parsed": frac is not None, "frac_512": frac, "exact": frac == 1.0}
    if t == 4:
        try:
            blob = text[text.rindex("```json") + 7:]
            blob = json.loads(blob[:blob.index("```")])
            units = blob["units"]
        except (ValueError, KeyError, TypeError):
            return {"parsed": False, "fields": 0.0, "units_exact": 0.0, "summary": None}
        # the model may list the units in either order; score the better one
        best = None
        for order in (units, units[::-1]):
            hits, exact = 0, 0
            for want, have in zip(item["answer"], order):
                ok = [bool(have.get("equal")) == want["equal"],
                      have.get("centre") == want["centre"],
                      sorted(have.get("active_c0") or []) == want["active_c0"],
                      sorted(have.get("active_c1") or []) == want["active_c1"]]
                hits += sum(ok)
                exact += all(ok)
            if len(order) != len(item["answer"]):
                hits = exact = 0
            cand = (hits / (4 * len(item["answer"])), exact / len(item["answer"]))
            best = max(best or cand, cand)
        return {"parsed": True, "fields": best[0], "units_exact": best[1],
                "summary": blob.get("summary")}


def run(config, items, spent, max_tokens=64000, workers=6):
    model, effort = CONFIGS[config]

    def one(it):
        if spent[0] > BUDGET:
            return {"text": "", "error": "budget", "cost": 0.0}
        r = ask(model, it["prompt"], effort, max_tokens=max_tokens)
        spent[0] += r.get("cost") or 0.0
        return r

    with ThreadPoolExecutor(workers) as pool:
        answers = list(pool.map(one, items))
    rows = []
    for it, r in zip(items, answers):
        rows.append({"id": it["id"], "task": it["task"], "condition": it.get("condition", "weights"),
                     "rule": it["rule"], "answer": it["answer"],
                     "tokens": r.get("completion_tokens"), "cost": r.get("cost"),
                     "error": r.get("error"), "finish": r.get("finish"), **score(it, r.get("text", ""))})
    return rows


def summarise(rows):
    """Scores over the calls that came back. A call that failed (no credit,
    rate limit) is left out and counted, never scored as wrong."""
    out = {"failed_calls": sum(bool(r["error"]) for r in rows)}
    rows = [r for r in rows if not r["error"]]
    for t, cond in ((1, "weights"), (1, "disguised"), (1, "wide_disguised"),
                    (2, "weights"), (2, "english"), (2, "disguised"), (3, "weights"),
                    (3, "english"), (4, "weights")):
        sel = [r for r in rows if r["task"] == t and r["condition"] == cond]
        if not sel:
            continue
        key = f"task{t}_{cond}"
        if t in (1, 3):
            out[key] = float(np.mean([r["correct"] for r in sel]))
        elif t == 2:
            out[key] = float(np.mean([r["cell_acc"] or 0.0 for r in sel]))
            out[key + "_exact"] = float(np.mean([r["exact"] for r in sel]))
            nl = [r for r in sel if r["rule"] != "B3/S23"]
            if nl:
                out[key + "_said_life_on_other_rules"] = float(np.mean([bool(r["matches_life"]) for r in nl]))
        else:
            out[key] = float(np.mean([r["fields"] for r in sel]))
            out[key + "_units_exact"] = float(np.mean([r["units_exact"] for r in sel]))
    sel = [r for r in rows if r["task"] == 5]
    if sel:
        out["task5_written_exact"] = float(np.mean([r["exact"] for r in sel]))
        out["task5_written_frac"] = float(np.mean([r["frac_512"] or 0.0 for r in sel]))
    out["ran_out_of_tokens"] = float(np.mean([r.get("finish") == "length" for r in rows]))
    out["cost"] = round(sum(r["cost"] or 0.0 for r in rows), 4)
    out["mean_tokens"] = float(np.mean([r["tokens"] or 0 for r in rows]))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=[])
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--hard", action="store_true", help="the disguised and wide round")
    ap.add_argument("--tasks", nargs="*", type=int, help="only these tasks (to save money)")
    ap.add_argument("--ladder", nargs="*", type=int, help="task 1 up the size ladder, at these widths")
    ap.add_argument("--rules", nargs="*", help="ladder: only these rules")
    ap.add_argument("--budget", type=float, help="dollars for this run")
    ap.add_argument("--max-tokens", type=int, default=64000)
    a = ap.parse_args()
    names = list(CONFIGS) if a.all else a.models

    if a.ladder is not None:
        items = build_ladder_items(a.ladder)
        if a.rules:
            items = [i for i in items if i["rule"] in a.rules]
        if a.budget:
            BUDGET = a.budget
        print(f"{len(items)} ladder items per model")
        path = os.path.join(ROOT, "results", "stage4_ladder_models.json")
        prev = json.load(open(path)) if os.path.exists(path) else {"models": {}}
        spent = [0.0]
        for name in names:
            rows = run(name, items, spent, a.max_tokens, workers=3)
            old = {r["id"]: r for r in prev["models"].get(name, {}).get("rows", [])}
            old.update({r["id"]: r for r in rows})
            rows = list(old.values())
            summary = {}
            for r_ in rows:
                if r_["error"]:
                    continue
                m = int(r_["id"].split("-")[1][1:])
                summary.setdefault(m, []).append(r_["correct"])
            prev["models"][name] = {"openrouter_id": CONFIGS[name][0], "effort": CONFIGS[name][1],
                                    "accuracy_by_m": {str(m): float(np.mean(v)) for m, v in sorted(summary.items())},
                                    "n_by_m": {str(m): len(v) for m, v in sorted(summary.items())},
                                    "cost": round(sum(r_["cost"] or 0 for r_ in rows), 4),
                                    "rows": rows}
            print(name, json.dumps(prev["models"][name]["accuracy_by_m"]), f"${spent[0]:.2f}")
        with open(path, "w") as fh:
            json.dump(prev, fh, indent=1)
        sys.exit()

    if a.hard:
        items = build_hard_items()
        print(f"{len(items)} hard items per model")
        path = os.path.join(ROOT, "results", "stage4_hard.json")
        prev = json.load(open(path)) if os.path.exists(path) else {"models": {}}
        spent = [0.0]
        for name in names:
            rows = run(name, items, spent)
            prev["models"][name] = {"openrouter_id": CONFIGS[name][0], "effort": CONFIGS[name][1],
                                    "summary": summarise(rows), "rows": rows}
            print(name, json.dumps(prev["models"][name]["summary"]))
        prev["items"] = [{k: v for k, v in i.items() if k != "prompt"} for i in items]
        with open(path, "w") as fh:
            json.dump(prev, fh, indent=1)
        print(f"spent this run: ${spent[0]:.2f}")
        sys.exit()

    items, zoo, rules = build_items()
    print(f"{len(items)} items per model; zoo has {len(zoo)} networks over {len(rules)} rules")

    path = os.path.join(ROOT, "results", "stage4_models.json")
    prev = json.load(open(path)) if os.path.exists(path) else {"models": {}}
    spent = [0.0]
    for name in names:
        mine = [i for i in items if not a.tasks or i["task"] in a.tasks]
        rows = run(name, mine, spent)
        s = summarise(rows)
        prev["models"][name] = {"openrouter_id": CONFIGS[name][0], "effort": CONFIGS[name][1],
                                "summary": s, "rows": rows}
        print(name, json.dumps(s))

    t1 = [i for i in items if i["task"] == 1]
    prev["baselines"] = {
        "task1": {"chance": 1 / len(rules),
                  "nearest_neighbour": baselines.nearest_neighbour([n["p"] for n in zoo], [n["rule"] for n in zoo]),
                  "softmax_regression": baselines.softmax_regression([n["p"] for n in zoo], [n["rule"] for n in zoo]),
                  "zoo_size": len(zoo)},
        "task2": baselines.board_baselines([i for i in items if i["task"] == 2 and i["condition"] == "weights"]),
        "task3": baselines.fate_baselines([i for i in items if i["task"] == 3 and i["condition"] == "weights"]),
    }
    prev["items"] = [{k: v for k, v in i.items() if k != "prompt"} for i in items]
    prev["n_items"] = {f"task{t}": sum(i["task"] == t for i in items) for t in (1, 2, 3, 4, 5)}
    with open(path, "w") as fh:
        json.dump(prev, fh, indent=1)
    print("baselines", json.dumps(prev["baselines"]))
    print(f"spent this run: ${spent[0]:.2f}")
