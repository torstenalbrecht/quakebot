# Ein eigenes Quake-Taktik-LLM

Ziel: ein kleines, schnelles Modell (1,5–3 Mrd. Parameter), das genau eine Sache
kann: aus der Lagebeschreibung des Bots die beste Option wählen. Es ist schneller
und billiger als ein großes Allzweckmodell. Mit guten Daten trifft es in dieser
Aufgabe auch bessere Entscheidungen, weil es die Folgen von Millionen echter
Spielsekunden gesehen hat. Bewiesen ist das noch nicht, siehe Schritt 5.

Ein LLM komplett von Null zu trainieren lohnt sich nicht: Sprache und Logik
bringt ein vortrainiertes Modell schon mit. Wir bringen ihm nur Quake bei.

## 1. Daten sammeln (läuft unbeaufsichtigt)

```bash
# 4 Bots, alle zeichnen auf, 20 % zufällige Zielwahl für Vielfalt
quakebot dm-bots  --map lqdm8 --bots 3 --llm none --record daten/dm8.jsonl --explore-rate 0.2 --duration 3600
quakebot campaign --map e1m1 --llm none --record daten/e1m1.jsonl --explore-rate 0.2 --duration 3600
```

Jede Zeile enthält: Lagebeschreibung (genau der Prompt), Optionen, gewählte
Option, und **was in den 10 s danach passierte** (Frags, Tode, Gesundheit,
Items, Monster, Secrets, Level geschafft) plus eine Belohnung daraus.
Mit 4 Bots kommen etwa 10.000 Entscheidungen pro Stunde zusammen.
Ziel für ein erstes Modell: 50.000–200.000 Entscheidungen über mehrere Karten.

## 2. Datensatz bauen

```bash
python training/build_dataset.py "daten/*.jsonl" --top 0.4 --out sft.jsonl --dpo dpo.jsonl
# optional: ein großes Modell als Lehrer (Distillation)
python training/build_dataset.py "daten/*.jsonl" --top 0.3 \
       --teacher anthropic:claude-sonnet-5-5 --teacher-max 3000 --out sft.jsonl
```

- `--top`: nur die erfolgreichsten Entscheidungen (Verhaltensklonen mit Filter)
- `--teacher`: das große Modell beschriftet Lagen neu, das kleine lernt dessen Urteil
- `--dpo`: Paare „gleiche Lage, gutes vs. schlechtes Ergebnis“ für Präferenz-Training

## 3. Fine-Tuning (GPU nötig)

```bash
pip install torch "transformers>=4.45" "trl>=0.12" "peft>=0.13" datasets accelerate
python training/finetune.py --data sft.jsonl --base Qwen/Qwen2.5-1.5B-Instruct --out quake-tactics
python training/finetune.py --dpo dpo.jsonl --base quake-tactics/merged --out quake-tactics-dpo   # optional
```

1,5B mit LoRA: ~1 h auf einer 24-GB-Karte für 100k Beispiele. Ohne eigene GPU:
GPU-Server stundenweise mieten (z. B. Hetzner GEX, RunPod, Lambda).

## 4. In Ollama einbinden

```bash
git clone https://github.com/ggml-org/llama.cpp
python llama.cpp/convert_hf_to_gguf.py quake-tactics/merged --outfile quake-tactics.gguf --outtype q8_0
ollama create quake-tactics -f training/Modelfile
quakebot dm-bots --map lqdm8 --bots 3 --llm ollama:quake-tactics
```

## 5. Bewerten

Gleiche Karte, gleiche Gegner, mehrere Läufe, Frag-Differenz vergleichen:

```bash
for llm in none ollama:qwen2.5:7b ollama:quake-tactics; do
  for i in 1 2 3; do quakebot dm-bots --map lqdm8 --bots 3 --llm $llm --duration 300 | tail -5; done
done
```

## Kreislauf

Das neue Modell spielt mit `--record` weiter → bessere Daten → nächste Runde.
Das ist eine einfache Form von Reinforcement Learning auf der Entscheidungsebene.

## Und die Reflexe?

Zielen, Ausweichen und Bewegung sind keine Sprachaufgabe. Dafür wäre ein kleines
neuronales Netz mit Reinforcement Learning (PPO) das richtige Werkzeug, trainiert
über dieselbe `Command`-Schnittstelle in `reflex.py`. Das ist ein separates,
größeres Projekt (Millionen Spielschritte, schnellere-als-Echtzeit-Server).
