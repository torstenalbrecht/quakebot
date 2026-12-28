# quakebot – an LLM plays Quake 1

A bot that connects to a Quake server like a normal player and plays
either the **campaign** or **deathmatch**, against **bots** or against
**human players**.

```
quakebot campaign   --map e1m1 --difficulty 1                 # campaign
quakebot dm-bots    --map dm4 --bots 3                        # deathmatch against bots
quakebot dm-players --server 203.0.113.7:26000                # join a server with humans
quakebot dm-players --host --map dm4 --slots 8                # host it yourself, friends join
```

## Why not "just an LLM"?

An LLM needs 0.3–3 seconds per decision; Quake demands reactions in
milliseconds. Hence two layers:

| Layer | Rate | What it does |
|---|---|---|
| **LLM strategist** (`strategist.py`) | every ~3 s, in a background thread | gets a text situation report (HP, ammo, score, visible enemies, items, locked doors + hint texts, switches and what they trigger) and picks a goal via JSON **from a numbered list**, plus aggression and optionally a chat line |
| **Reflex layer** (`reflex.py`) | 20 Hz | aiming with lead for projectiles, weapon choice by distance, circle strafing, dodging, respawn, path following |

The LLM can't invent coordinates: it only picks IDs that the code has
validated beforehand. If the LLM fails or is too slow, the bot keeps playing with the
built-in heuristic.

## How the bot sees the world

No screen and no engine patch:

- **`net.py` / `protocol.py`**: a complete NetQuake client in pure Python
  (protocol 15, FitzQuake 666, RMQ 999). Works against Quakespasm, vkQuake,
  Ironwail, QSS and other NetQuake servers.
- **`bsp.py`**: reads the map (BSP29/BSP2, also from `pak0.pak`/`pak1.pak`/`.pk3`):
  collision hulls for line of sight, entity lump for items, switches, doors, exits.
- **`nav.py`**: A* path planner directly on the collision geometry (16-unit grid):
  stairs, jumping up to 45 units, long jumps over pits, swimming in
  water/slime, lava is avoided. **Lifts** (`func_plat` and doors moving
  upwards): the bot steps on and waits. **Teleporters**
  (`trigger_teleport` → destination; only triggered teleporters are ignored). Doors that only open via a switch
  count as closed until the bot sees that they have moved.
  `func_wall`s are taken into account depending on mode/difficulty.
- **`world.py`**: enemies (players/monsters, corpses are recognised), item status
  including respawn estimate, goal list for the LLM.

## Installation

Python standard library only, no dependencies:

```bash
pip install .
```

You need a Quake engine for the server and game data:

- **Your own Quake** (Steam/GOG): `--basedir /path/to/Quake` (the folder with `id1/pak0.pak`).
  Then the original maps `e1m1`, `dm4` etc. work.
- **Completely free**: `scripts/build_librequake.sh` builds Quakespasm and the
  LibreQuake data (progs.dat + maps `lqdm1…4`, `lqdm8`, `lqdm11`, `lq_e1m1…3`).
  The free texture WADs aren't compiled in the process; that doesn't matter for bots,
  but human players will see missing textures. For proper visuals,
  download a LibreQuake release or use your own Quake.

```bash
OUT=$HOME/quake bash scripts/build_librequake.sh
quakebot dm-bots --engine ~/quake/quakespasm --basedir ~/quake/qroot --map lqdm1 --bots 3
```

Or with Docker: `docker compose up --build` (see `docker-compose.yml`). In the container the
bot runs as user 1000, not as root. If you mount a folder for recordings, that user must be
allowed to write to it: `mkdir -p daten && sudo chown 1000 daten`, then
`-v ./daten:/app/daten` and `--record daten/dm8.jsonl`.

## LLM backends

`--llm` or the environment variable `QUAKEBOT_LLM`:

| Value | Note |
|---|---|
| `ollama:qwen2.5:7b` (default) | local, `OLLAMA_URL` (default `http://localhost:11434`); ~7B is enough, the decisions are small |
| `anthropic:claude-haiku-5-5` | set `ANTHROPIC_API_KEY`; fast, solves campaign puzzles much better |
| `openai:<model>` | any OpenAI-compatible endpoint (llama.cpp, vLLM, LM Studio) via `OPENAI_BASE_URL` |
| `none` | pure heuristic, no LLM |

`--think 3` = seconds between decisions. For the campaign a stronger
model pays off; for deathmatch speed matters more.

## Options (selection)

| Option | Effect |
|---|---|
| `--skill 0..1` | Aiming speed/accuracy. Fair against humans: 0.4–0.6 |
| `--aggression 0..1` | Starting value; the LLM adjusts it continuously |
| `--chat` | LLM may chat in the game (`say`) |
| `--bots N`, `--bot-skill`, `--bot-llm` | Opponents in `dm-bots` mode (without an LLM by default) |
| `--slots N` | Free slots for humans/spectators on the local server |
| `--game lq1` | Mod directory |
| `--duration 300` | Stop after N seconds and print the result |
| `--record data.jsonl` | Save every decision + outcome after 10 s as training data |
| `--explore-rate 0.2` | Share of random goal choices, so the data also contains alternatives |

## Training your own Quake LLM

The `training/` folder contains the complete pipeline: collect data with `--record`,
filter it with `build_dataset.py` (outcome filter, teacher model, DPO pairs),
train a small model (e.g. Qwen2.5-1.5B) via LoRA with `finetune.py`,
load it into Ollama as GGUF. Details: `training/README.md`.

To watch or join: start Quake, open the console, `connect <server-ip>:26000`.

## Tested

Against Quakespasm 0.97.1 as a dedicated server with LibreQuake data:

- **Deathmatch** (`lqdm1`, LLM bot against 3 heuristic bots, 2 min):
  LLM bot 15 frags / 12 deaths, opponents 4–10 frags. Collects weapons, armour and
  megahealth, respawns, switches weapons.
- **Lifts/teleporters** (`lqdm8`, `lqdm11`): bot with fixed goals that can only be reached via
  lift or teleporter: 6/6 reached (lifts with 672 and 400
  units of travel, 4 teleporter destinations).
- **Campaign** (`lq_e1m1`): the bot explores the start area with long jumps and
  stairs and fights monsters. This LibreQuake level, however, starts with
  a chain of puzzles (gate opens "from the other side", slime channel).
  That is exactly the part a good LLM should solve via the door/switch hints.
  Not tested with the original maps (`e1m1`), since they are commercial.
- The LLM integration was tested with a simulated Ollama endpoint
  (background thread, JSON parsing, fallback), not with a real model.

## Known limits / next steps

- Several bots on one machine: NetQuake servers kick a client
  when a second one connects from the same IP. Locally each bot therefore binds
  to its own loopback address (127.0.0.2, .3 …). That works on Linux
  and in Docker. Against remote servers, one bot per IP.
- `func_train` (platforms on tracks) and teleporters/lifts that can only be activated
  by a trigger are not used.
- The reflex layer is rule-based. It can later be replaced by a policy trained with
  reinforcement learning (same `Command` interface).
- QuakeWorld servers (different protocol) are not supported.

## Structure

```
quakebot/
  net.py         UDP transport, reliable/unreliable, handshake
  protocol.py    parse server messages, build clc_move
  state.py       game state
  bsp.py         maps, PAK/PK3, collision, entities
  nav.py         waypoints, grid A*, jumps, swimming, doors
  knowledge.py   monsters, items, weapons
  world.py       enemies/items/goals, text situation for the LLM
  reflex.py      20 Hz control
  strategist.py  LLM backends + prompt
  agent.py       one bot = one client
  cli.py         modes
training/
  build_dataset.py   recordings -> SFT/DPO dataset
  finetune.py        LoRA training (GPU)
  Modelfile          Ollama import
```
