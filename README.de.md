[English](README.md) · **Deutsch**

# quakebot – ein LLM spielt Quake 1

Ein Bot, der sich wie ein normaler Spieler mit einem Quake-Server verbindet und
wählbar die **Story** spielt oder **Deathmatch** – gegen **Bots** oder gegen
**menschliche Spieler**.

```
quakebot campaign   --map e1m1 --difficulty 1                 # Story
quakebot dm-bots    --map dm4 --bots 3                        # Deathmatch gegen Bots
quakebot dm-players --server 203.0.113.7:26000                # einem Server mit Menschen beitreten
quakebot dm-players --host --map dm4 --slots 8                # selbst hosten, Freunde joinen
```

## Warum nicht „nur ein LLM“?

Ein LLM braucht pro Entscheidung 0,3–3 Sekunden, Quake verlangt Reaktionen in
Millisekunden. Deshalb zwei Ebenen:

| Ebene | Takt | Was sie tut |
|---|---|---|
| **LLM-Stratege** (`strategist.py`) | alle ~3 s, im Hintergrund-Thread | bekommt eine Textlage (HP, Munition, Punktestand, sichtbare Gegner, Items, verschlossene Türen + Hinweistexte, Schalter und was sie auslösen) und wählt per JSON ein Ziel **aus einer nummerierten Liste**, dazu Aggression und optional einen Chat-Spruch |
| **Reflex-Schicht** (`reflex.py`) | 20 Hz | Zielen mit Vorhalt für Projektile, Waffenwahl nach Distanz, Circle-Strafing, Ausweichen, Respawn, Wegfolgen |

Das LLM kann keine Koordinaten erfinden: es wählt nur IDs, die der Code vorher
geprüft hat. Fällt das LLM aus oder ist zu langsam, spielt der Bot mit der
eingebauten Heuristik weiter.

## Wie der Bot die Welt sieht

Ohne Bildschirm und ohne Engine-Patch:

- **`net.py` / `protocol.py`** – vollständiger NetQuake-Client in reinem Python
  (Protokoll 15, FitzQuake 666, RMQ 999). Läuft gegen Quakespasm, vkQuake,
  Ironwail, QSS und andere NetQuake-Server.
- **`bsp.py`** – liest die Karte (BSP29/BSP2, auch aus `pak0.pak`/`pak1.pak`/`.pk3`):
  Kollisions-Hulls für Sichtlinien, Entity-Lump für Items, Schalter, Türen, Ausgänge.
- **`nav.py`** – A*-Pfadplaner direkt auf der Kollisionsgeometrie (16er-Gitter):
  Treppen, Hochspringen bis 45 Einheiten, Weitsprünge über Gruben, Schwimmen in
  Wasser/Schleim, Lava wird gemieden. **Lifte** (`func_plat` und nach oben
  fahrende Türen): Bot stellt sich drauf und wartet. **Teleporter**
  (`trigger_teleport` → Ziel; nur ausgelöste Teleporter werden ignoriert). Türen, die nur per Schalter aufgehen,
  gelten als geschlossen, bis der Bot sieht, dass sie sich bewegt haben.
  `func_wall`s werden je nach Modus/Schwierigkeit berücksichtigt.
- **`world.py`** – Gegner (Spieler/Monster, Leichen werden erkannt), Item-Status
  inkl. Respawn-Schätzung, Ziel-Liste für das LLM.

## Installation

Nur Python-Standardbibliothek, keine Abhängigkeiten:

```bash
pip install .
```

Du brauchst eine Quake-Engine für den Server und Spieldaten:

- **Eigenes Quake** (Steam/GOG): `--basedir /pfad/zu/Quake` (der Ordner mit `id1/pak0.pak`).
  Dann funktionieren die Original-Maps `e1m1`, `dm4` usw.
- **Komplett frei**: `scripts/build_librequake.sh` baut Quakespasm und die
  LibreQuake-Daten (progs.dat + Maps `lqdm1…4`, `lqdm8`, `lqdm11`, `lq_e1m1…3`).
  Die freien Texturen-WADs werden dabei nicht kompiliert – für Bots egal,
  menschliche Mitspieler sehen dann aber fehlende Texturen. Für schöne Optik
  ein LibreQuake-Release herunterladen oder eigenes Quake nutzen.

```bash
OUT=$HOME/quake bash scripts/build_librequake.sh
quakebot dm-bots --engine ~/quake/quakespasm --basedir ~/quake/qroot --map lqdm1 --bots 3
```

Oder per Docker: `docker compose up --build` (siehe `docker-compose.yml`).

## LLM-Backends

`--llm` bzw. Umgebungsvariable `QUAKEBOT_LLM`:

| Wert | Hinweis |
|---|---|
| `ollama:qwen2.5:7b` (Standard) | lokal, `OLLAMA_URL` (Default `http://localhost:11434`); ~7B reicht, die Entscheidungen sind klein |
| `anthropic:claude-haiku-5-5` | `ANTHROPIC_API_KEY` setzen; schnell, löst Story-Rätsel deutlich besser |
| `openai:<modell>` | jeder OpenAI-kompatible Endpunkt (llama.cpp, vLLM, LM Studio) über `OPENAI_BASE_URL` |
| `none` | reine Heuristik, kein LLM |

`--think 3` = Sekunden zwischen Entscheidungen. Bei Story lohnt ein stärkeres
Modell, bei Deathmatch zählt eher Geschwindigkeit.

## Optionen (Auswahl)

| Option | Wirkung |
|---|---|
| `--skill 0..1` | Zielgeschwindigkeit/-genauigkeit. Gegen Menschen fair: 0.4–0.6 |
| `--aggression 0..1` | Startwert, das LLM passt ihn laufend an |
| `--chat` | LLM darf im Spiel chatten (`say`) |
| `--bots N`, `--bot-skill`, `--bot-llm` | Gegner im Modus `dm-bots` (standardmäßig ohne LLM) |
| `--slots N` | freie Plätze für Menschen/Zuschauer auf dem lokalen Server |
| `--game lq1` | Mod-Verzeichnis |
| `--duration 300` | nach N Sekunden beenden und Ergebnis ausgeben |
| `--record daten.jsonl` | jede Entscheidung + Ergebnis nach 10 s als Trainingsdaten speichern |
| `--explore-rate 0.2` | Anteil zufälliger Zielwahl, damit die Daten auch Alternativen enthalten |

## Eigenes Quake-LLM trainieren

Der Ordner `training/` enthält die komplette Pipeline: Daten mit `--record`
sammeln, mit `build_dataset.py` filtern (Ergebnis-Filter, Lehrer-Modell, DPO-Paare),
mit `finetune.py` ein kleines Modell (z. B. Qwen2.5-1.5B) per LoRA trainieren,
als GGUF in Ollama laden. Details: `training/README.md`.

Zuschauen oder mitspielen: Quake starten, Konsole, `connect <server-ip>:26000`.

## Getestet

Gegen Quakespasm 0.97.1 als Dedicated Server mit LibreQuake-Daten:

- **Deathmatch** (`lqdm1`, LLM-Bot gegen 3 Heuristik-Bots, 2 min):
  LLM-Bot 15 Frags / 12 Tode, Gegner 4–10 Frags. Sammelt Waffen, Rüstung und
  Megahealth, respawnt, wechselt Waffen.
- **Lifte/Teleporter** (`lqdm8`, `lqdm11`): Bot mit festen Zielen, die nur per
  Lift oder Teleporter erreichbar sind: 6/6 erreicht (Lift mit 672 und 400
  Einheiten Hub, 4 Teleporterziele).
- **Story** (`lq_e1m1`): Bot erkundet den Startbereich mit Weitsprüngen und
  Treppen und bekämpft Monster. Dieser LibreQuake-Level startet allerdings mit
  einer Rätselkette (Tor öffnet sich „von der anderen Seite“, Schleimkanal).
  Das ist genau der Teil, den ein gutes LLM über die Tür-/Schalter-Hinweise
  lösen soll. Mit den Original-Maps (`e1m1`) nicht getestet, da kommerziell.
- Die LLM-Anbindung wurde mit einem simulierten Ollama-Endpunkt getestet
  (Hintergrund-Thread, JSON-Parsing, Fallback), nicht mit einem echten Modell.

## Bekannte Grenzen / nächste Schritte

- Mehrere Bots auf einem Rechner: NetQuake-Server werfen einen Client raus,
  wenn sich ein zweiter von derselben IP verbindet. Lokal bindet daher jeder Bot
  an eine eigene Loopback-Adresse (127.0.0.2, .3 …). Das funktioniert unter Linux
  bzw. in Docker. Gegen entfernte Server also ein Bot pro IP.
- `func_train` (Plattformen auf Bahnen) und nur per Trigger aktivierbare
  Teleporter/Lifte werden nicht genutzt.
- Die Reflex-Schicht ist regelbasiert. Sie lässt sich später durch eine per
  Reinforcement Learning trainierte Policy ersetzen (gleiche `Command`-Schnittstelle).
- QuakeWorld-Server (anderes Protokoll) werden nicht unterstützt.

## Aufbau

```
quakebot/
  net.py         UDP-Transport, reliable/unreliable, Handshake
  protocol.py    Server-Nachrichten parsen, clc_move bauen
  state.py       Spielzustand
  bsp.py         Karten, PAK/PK3, Kollision, Entities
  nav.py         Wegpunkte, Grid-A*, Sprünge, Schwimmen, Türen
  knowledge.py   Monster, Items, Waffen
  world.py       Gegner/Items/Ziele, Text-Lage fürs LLM
  reflex.py      20-Hz-Steuerung
  strategist.py  LLM-Backends + Prompt
  agent.py       ein Bot = ein Client
  cli.py         Modi
training/
  build_dataset.py   Aufzeichnungen -> SFT/DPO-Datensatz
  finetune.py        LoRA-Training (GPU)
  Modelfile          Ollama-Import
```
