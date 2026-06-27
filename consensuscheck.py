#!/usr/bin/env python3
"""
ConsensusCheck — fact-stability checker across multiple agent runs.

Run the same agent N times on the same input. ConsensusCheck compares
the outputs and reports which facts are stable (appear in most runs)
vs. which are volatile (change per run — a hallucination signal).

Also computes:
  • Fact stability score (% of facts that appear in >50% of runs)
  • Most stable facts (high-confidence truth)
  • Most volatile facts (likely hallucinations or stylistic variation)

Pure Python standard library. Zero dependencies.

Domains: agent reliability · hallucination detection · QA · evaluation.
"""
import argparse, json, re, sys
from collections import Counter


STOPWORDS = set("the a an and or but if then of to in on at by for with is are was were be been being this that these those it its".split())


def extract_facts(text):
    """Extract factual claims: capitalized entities, numbers, and key-value patterns."""
    facts = set()

    # Capitalized multi-word entities
    for m in re.finditer(r"\b([A-Z][a-z]+(?:\s[A-Z][a-z]+){1,4})\b", text):
        facts.add(m.group(1).strip())

    # Numbers with context (dates, amounts, percentages)
    for m in re.finditer(r"\b(\d[\d,.]*)\s*(dollars?|USD|years?|months?|days?|hours?|percent|%|people|users)", text, re.I):
        facts.add(m.group(0).strip())

    # Key-value patterns (e.g., "temperature is 72 degrees")
    for m in re.finditer(r"\b([a-z_]+)\s+(is|was|of)\s+(\d[\d,.]*)", text):
        facts.add(f"{m.group(1)}={m.group(3)}")

    return facts


def analyze(outputs):
    """Compare N outputs for fact stability."""
    if not outputs:
        return {"error": "no outputs"}
    n = len(outputs)
    all_facts = Counter()
    fact_sources = {}

    for i, o in enumerate(outputs):
        text = o.get("text", "") if isinstance(o, dict) else str(o)
        facts = extract_facts(text)
        for f in facts:
            all_facts[f] += 1
            fact_sources.setdefault(f, []).append(i)

    # Categorize by stability
    stable = []    # appears in >50% of runs
    volatile = []  # appears in only 1 run (likely hallucination)
    medium = []    # appears in 2+ but not majority

    for fact, count in all_facts.items():
        entry = {"fact": fact, "count": count, "pct": round(count / n * 100, 1)}
        if count > n / 2:
            stable.append(entry)
        elif count == 1:
            volatile.append(entry)
        else:
            medium.append(entry)

    stable.sort(key=lambda x: x["count"], reverse=True)
    volatile.sort(key=lambda x: x["count"])

    return {
        "runs": n,
        "total_facts": len(all_facts),
        "stable_count": len(stable),
        "volatile_count": len(volatile),
        "stability_score": round(len(stable) / max(1, len(all_facts)), 3),
        "stable": stable[:15],
        "volatile": volatile[:15],
        "medium": medium[:10],
    }


def cmd_check(args):
    data = json.load(open(args.input, encoding="utf-8"))
    outputs = data if isinstance(data, list) else data.get("outputs", [])
    result = analyze(outputs)

    if args.format == "json":
        print(json.dumps(result, indent=2))
    else:
        print(f"  Fact Stability: {result['stability_score']:.0%}  "
              f"({result['stable_count']} stable / {result['volatile_count']} volatile "
              f"across {result['runs']} runs)")
        if result["stable"]:
            print(f"\n  🟢 STABLE FACTS (appear in >50% of runs):")
            for f in result["stable"][:8]:
                print(f"    {f['fact'][:70]}  ({f['count']}/{result['runs']})")
        if result["volatile"]:
            print(f"\n  🔴 VOLATILE (single-run — likely hallucination):")
            for f in result["volatile"][:8]:
                print(f"    {f['fact'][:70]}  (1/{result['runs']})")
    return 0


def main():
    p = argparse.ArgumentParser(prog="consensuscheck", description=__doc__)
    p.add_argument("--input", required=True, help="JSON array of agent outputs")
    p.add_argument("--format", choices=["text", "json"], default="text")
    p.set_defaults(func=cmd_check)
    args = p.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
