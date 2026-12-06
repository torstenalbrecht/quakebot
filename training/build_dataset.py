"""Aufgezeichnete Spielentscheidungen -> Trainingsdatensatz (Chat-Format) für
ein spezialisiertes Quake-Taktik-LLM.

Drei Quellen für die "richtige" Antwort, kombinierbar:
  1. Ergebnis-Filter: nur Entscheidungen behalten, die gut ausgingen
     (Belohnung im oberen Quantil je Modus)        -> --top 0.4
  2. Lehrer-Modell: ein großes LLM (z.B. Claude) beschriftet die Situationen
     neu, das kleine Modell lernt dessen Urteil   -> --teacher anthropic:claude-sonnet-5-5
  3. Präferenzpaare für DPO: gleiche Karte + ähnliche Lage, gutes vs. schlechtes
     Ergebnis                                       -> --dpo dpo.jsonl

  python training/build_dataset.py daten*.jsonl --top 0.4 --out sft.jsonl
"""
from __future__ import annotations

import argparse
import glob
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from quakebot.strategist import SYSTEM_PROMPT, make_backend, parse_json  # noqa: E402


def load(patterns):
    rows = []
    for pat in patterns:
        for f in glob.glob(pat):
            with open(f, encoding="utf-8") as fh:
                rows += [json.loads(line) for line in fh if line.strip()]
    return rows


def answer(choice: str, aggression: float, reason: str = "") -> str:
    return json.dumps({"ziel": choice, "aggression": round(aggression, 2), "grund": reason, "chat": ""},
                      ensure_ascii=False)


def explain(row) -> str:
    """Short reason derived from the chosen option's text (no LLM needed)."""
    m = re.search(rf"^\s+{re.escape(row['choice'])}: (.+?), \d+ Einheiten", row["prompt"], re.M)
    return (m.group(1)[:60] if m else "")


def example(prompt: str, completion: str) -> dict:
    return {"messages": [{"role": "system", "content": SYSTEM_PROMPT},
                         {"role": "user", "content": prompt},
                         {"role": "assistant", "content": completion}]}


def situation_key(row) -> tuple:
    """Coarse bucket of 'the same situation' for DPO pairs."""
    p = row["prompt"]
    hp = int(re.search(r"Gesundheit (-?\d+)", p).group(1))
    enemy = "(sichtbar)" in p
    return row["map"], row["mode"], hp // 34, enemy, tuple(sorted(row["options"][:5]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--out", default="sft.jsonl")
    ap.add_argument("--top", type=float, default=0.4, help="Anteil der besten Entscheidungen je Modus")
    ap.add_argument("--teacher", default=None, help="LLM-Backend, das die Lagen neu beschriftet")
    ap.add_argument("--teacher-max", type=int, default=2000)
    ap.add_argument("--dpo", default=None, help="zusätzlich Präferenzpaare schreiben")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    random.seed(args.seed)

    rows = load(args.inputs)
    print(f"{len(rows)} Entscheidungen geladen")
    by_mode = defaultdict(list)
    for r in rows:
        by_mode[r["mode"]].append(r)

    sft = []
    for mode, rs in by_mode.items():
        rs.sort(key=lambda r: -r["reward"])
        keep = rs[: max(1, int(len(rs) * args.top))]
        cut = keep[-1]["reward"]
        print(f"  {mode}: {len(rs)} -> {len(keep)} behalten (Belohnung >= {cut})")
        sft += [example(r["prompt"], answer(r["choice"], r["aggression"], explain(r))) for r in keep]

    if args.teacher:
        backend = make_backend(args.teacher)
        sample = random.sample(rows, min(args.teacher_max, len(rows)))
        ok = 0
        for i, r in enumerate(sample):
            try:
                d = parse_json(backend.complete(SYSTEM_PROMPT, r["prompt"]))
                if d.get("ziel") in r["options"]:
                    sft.append(example(r["prompt"], answer(d["ziel"], float(d.get("aggression", 0.6)),
                                                           str(d.get("grund", ""))[:80])))
                    ok += 1
            except Exception as e:  # keep going on single failures
                print(f"  Lehrer-Fehler: {e}")
            if i % 100 == 0:
                print(f"  Lehrer {i}/{len(sample)}")
        print(f"  Lehrer-Beispiele: {ok}")

    random.shuffle(sft)
    with open(args.out, "w", encoding="utf-8") as f:
        for ex in sft:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    print(f"{len(sft)} SFT-Beispiele -> {args.out}")

    if args.dpo:
        buckets = defaultdict(list)
        for r in rows:
            buckets[situation_key(r)].append(r)
        pairs = 0
        with open(args.dpo, "w", encoding="utf-8") as f:
            for rs in buckets.values():
                rs.sort(key=lambda r: -r["reward"])
                best, worst = rs[0], rs[-1]
                if len(rs) < 2 or best["choice"] == worst["choice"] or best["reward"] - worst["reward"] < 2:
                    continue
                f.write(json.dumps({
                    "prompt": [{"role": "system", "content": SYSTEM_PROMPT},
                               {"role": "user", "content": best["prompt"]}],
                    "chosen": [{"role": "assistant", "content": answer(best["choice"], best["aggression"])}],
                    "rejected": [{"role": "assistant", "content": answer(worst["choice"], worst["aggression"])}],
                }, ensure_ascii=False) + "\n")
                pairs += 1
        print(f"{pairs} DPO-Paare -> {args.dpo}")


if __name__ == "__main__":
    main()
