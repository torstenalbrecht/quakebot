# Your own Quake tactics LLM

Goal: a small, fast model (1.5–3 billion parameters) that can do exactly one thing: pick the best option from the bot's
situation report. It is faster and cheaper than a large general-purpose model. With good data it also makes better decisions
at this task, because it has seen the consequences of millions of real seconds of play. That is not proven yet, see step 5.

Training an LLM completely from scratch isn't worthwhile: a pretrained model already brings language and logic. We only
teach it Quake.

## 1. Collect data (runs unattended)

```bash
# 4 bots, all recording, 20 % random goal choice for variety
quakebot dm-bots  --map lqdm8 --bots 3 --llm none --record daten/dm8.jsonl --explore-rate 0.2 --duration 3600
quakebot campaign --map e1m1 --llm none --record daten/e1m1.jsonl --explore-rate 0.2 --duration 3600
```

Each line contains: situation report (exactly the prompt), options, chosen option, and **what happened in the following
10 s** (frags, deaths, health, items, monsters, secrets, level completed) plus a reward derived from it.
With 4 bots you get about 10,000 decisions per hour.
Target for a first model: 50,000–200,000 decisions across several maps.

## 2. Build the dataset

```bash
python training/build_dataset.py "daten/*.jsonl" --top 0.4 --out sft.jsonl --dpo dpo.jsonl
# optional: a large model as teacher (distillation)
python training/build_dataset.py "daten/*.jsonl" --top 0.3 \
       --teacher anthropic:claude-sonnet-5-5 --teacher-max 3000 --out sft.jsonl
```

- `--top`: only the most successful decisions (behaviour cloning with a filter)
- `--teacher`: the large model relabels situations, the small one learns its judgement
- `--dpo`: pairs "same situation, good vs. bad outcome" for preference training

## 3. Fine-tuning (GPU required)

```bash
pip install torch "transformers>=4.45" "trl>=0.12" "peft>=0.13" datasets accelerate
python training/finetune.py --data sft.jsonl --base Qwen/Qwen2.5-1.5B-Instruct --out quake-tactics
python training/finetune.py --dpo dpo.jsonl --base quake-tactics/merged --out quake-tactics-dpo   # optional
```

1.5B with LoRA: ~1 h on a 24 GB card for 100k examples. Without your own GPU: rent a GPU server by the hour
(e.g. Hetzner GEX, RunPod, Lambda).

## 4. Use it in Ollama

```bash
git clone https://github.com/ggml-org/llama.cpp
python llama.cpp/convert_hf_to_gguf.py quake-tactics/merged --outfile quake-tactics.gguf --outtype q8_0
ollama create quake-tactics -f training/Modelfile
quakebot dm-bots --map lqdm8 --bots 3 --llm ollama:quake-tactics
```

## 5. Evaluate

Same map, same opponents, several runs, compare the frag difference:

```bash
for llm in none ollama:qwen2.5:7b ollama:quake-tactics; do
  for i in 1 2 3; do quakebot dm-bots --map lqdm8 --bots 3 --llm $llm --duration 300 | tail -5; done
done
```

## The loop

The new model keeps playing with `--record` → better data → next round.
That is a simple form of reinforcement learning at the decision level.

## And the reflexes?

Aiming, dodging and movement are not language tasks. The right tool for them would be a small neural network with
reinforcement learning (PPO), trained through the same `Command` interface in `reflex.py`. That is a separate, larger
project (millions of game steps, a server running faster than real time).
