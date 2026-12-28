"""Command line: choose story or deathmatch (vs. bots or vs. human players).

  quakebot campaign   --map e1m1 --difficulty 1
  quakebot dm-bots    --map dm4 --bots 3
  quakebot dm-players --server 1.2.3.4:26000      (join a server with humans)
  quakebot dm-players --host --map dm4            (host one, humans join you)
"""
from __future__ import annotations

import argparse
import os
import shutil
import signal
import subprocess
import sys
import threading
import time

from .agent import Agent
from .reflex import Style
from .strategist import Strategist, make_backend

BOT_NAMES = ["Ranger", "Grunt", "Fiend", "Vore", "Ogre", "Zombie", "Scrag", "Knight"]


def start_server(args, deathmatch: bool, maxclients: int) -> subprocess.Popen:
    engine = args.engine or os.environ.get("QUAKE_ENGINE") or shutil.which("quakespasm")
    if not engine:
        sys.exit("No Quake engine found: specify --engine /path/to/quakespasm")
    cmd = [engine, "-dedicated", str(maxclients), "-basedir", args.basedir, "-port", str(args.port)]
    if args.game:
        cmd += ["-game", args.game]
    if deathmatch:
        cmd += ["+deathmatch", "1", "+fraglimit", str(args.fraglimit), "+timelimit", str(args.timelimit),
                "+skill", "1"]
    else:
        cmd += ["+deathmatch", "0", "+coop", "0", "+skill", str(args.difficulty)]
    cmd += ["+map", args.map]
    log = open(os.path.join(args.logdir, "server.log"), "w")
    print(f"[server] {' '.join(cmd)}")
    # A list without a shell: every value stays a single argument. The engine is chosen by whoever starts the bot.
    # nosemgrep: dangerous-subprocess-use-tainted-env-args
    proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                            cwd=args.basedir)
    time.sleep(2.0)
    if proc.poll() is not None:
        sys.exit("The server exited immediately – see server.log")
    return proc


def basedirs(args) -> list[str]:
    dirs = []
    if args.game:
        dirs.append(os.path.join(args.basedir, args.game))
    dirs.append(os.path.join(args.basedir, "id1"))
    return dirs


def llm_bot(args, host, port) -> Agent:
    backend = make_backend(args.llm)
    strat = Strategist(backend, interval=args.think) if backend else Strategist(None)
    return Agent(host, port, args.name, basedirs(args), strat,
                 Style(aggression=args.aggression, skill=args.skill), color=(12, 12), chat=args.chat,
                 difficulty=getattr(args, "difficulty", 1), record=args.record,
                 explore_rate=args.explore_rate)


def run_agents(agents: list[Agent], duration):
    threads = [threading.Thread(target=a.run, kwargs={"duration": duration}, daemon=True) for a in agents]
    for i, t in enumerate(threads):
        t.start()
        time.sleep(0.5 if i == 0 else 0.3)
    try:
        while any(t.is_alive() for t in threads):
            time.sleep(0.5)
    except KeyboardInterrupt:
        for a in agents:
            a.running = False
        for t in threads:
            t.join(2)


def summary(agents: list[Agent]):
    print("\n=== Result ===")
    for a in agents:
        s = a.state
        frags = s.scores[s.my_slot].frags if 0 <= s.my_slot < len(s.scores) else 0
        extra = (f"Monster {s.monsters_killed}/{s.monsters_total}, Levels {a.stats['levels']}"
                 if a.campaign else f"Frags {frags}")
        llm = ""
        if a.strategist and a.strategist.backend:
            llm = f", LLM-Aufrufe {a.strategist.calls} (Fehler {a.strategist.failures})"
        print(f"{a.name:10s} {extra}, deaths {a.stats['deaths']}{llm}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="quakebot", description="LLM-controlled Quake 1 bot")
    sub = p.add_subparsers(dest="mode", required=True)

    def common(sp):
        sp.add_argument("--llm", default=os.environ.get("QUAKEBOT_LLM", "ollama:qwen2.5:7b"),
                        help="ollama:<model> | anthropic:<model> | openai:<model> | none")
        sp.add_argument("--think", type=float, default=3.0, help="seconds between LLM decisions")
        sp.add_argument("--name", default="LLM-Bot")
        sp.add_argument("--skill", type=float, default=0.7, help="aim accuracy/reaction 0..1")
        sp.add_argument("--aggression", type=float, default=0.6)
        sp.add_argument("--chat", action="store_true", help="the LLM may chat in the game")
        sp.add_argument("--basedir", default=os.environ.get("QUAKE_BASEDIR", "."),
                        help="Quake directory with id1/ (for maps)")
        sp.add_argument("--game", default=None, help="mod directory, e.g. lq1")
        sp.add_argument("--engine", default=None, help="path to quakespasm (for a local server)")
        sp.add_argument("--port", type=int, default=26000)
        sp.add_argument("--duration", type=float, default=None, help="quit after N seconds")
        sp.add_argument("--logdir", default=".")
        sp.add_argument("--record", default=None, metavar="FILE.jsonl",
                        help="save decisions + outcome as training data")
        sp.add_argument("--explore-rate", type=float, default=0.0,
                        help="share of random goal choices (for more varied training data)")

    c = sub.add_parser("campaign", help="play the story/single-player campaign")
    common(c)
    c.add_argument("--map", default="e1m1")
    c.add_argument("--difficulty", type=int, default=1, choices=[0, 1, 2, 3])
    c.add_argument("--server", default=None, help="use an existing server instead of starting one locally")

    b = sub.add_parser("dm-bots", help="deathmatch against other bots")
    common(b)
    b.add_argument("--map", default="dm4")
    b.add_argument("--bots", type=int, default=3)
    b.add_argument("--bot-skill", type=float, default=0.5)
    b.add_argument("--bot-llm", default="none", help="LLM for the enemy bots too (expensive)")
    b.add_argument("--fraglimit", type=int, default=20)
    b.add_argument("--timelimit", type=int, default=10)
    b.add_argument("--slots", type=int, default=2, help="free slots for spectators/humans")

    h = sub.add_parser("dm-players", help="deathmatch against human players")
    common(h)
    h.add_argument("--server", default=None, help="host:port of a server with humans")
    h.add_argument("--host", action="store_true", help="host a server yourself")
    h.add_argument("--map", default="dm4")
    h.add_argument("--fraglimit", type=int, default=20)
    h.add_argument("--timelimit", type=int, default=15)
    h.add_argument("--slots", type=int, default=8)

    args = p.parse_args(argv)
    args.basedir = os.path.abspath(args.basedir)
    server = None
    agents: list[Agent] = []

    if args.mode == "campaign":
        if args.server:
            host, port = _hp(args.server)
        else:
            server = start_server(args, deathmatch=False, maxclients=1)
            host, port = "127.0.0.1", args.port
        agents.append(llm_bot(args, host, port))

    elif args.mode == "dm-bots":
        server = start_server(args, deathmatch=True, maxclients=args.bots + 1 + args.slots)
        host, port = "127.0.0.1", args.port
        agents.append(llm_bot(args, host, port))
        for i in range(args.bots):
            backend = make_backend(args.bot_llm)
            agents.append(Agent(host, port, BOT_NAMES[i % len(BOT_NAMES)], basedirs(args),
                                Strategist(backend) if backend else None,
                                Style(aggression=0.4 + 0.15 * (i % 4), skill=args.bot_skill),
                                color=(i % 13, (i + 3) % 13), quiet=True,
                                bind_ip=f"127.0.0.{i + 2}",
                                record=(args.record.replace(".jsonl", f".bot{i}.jsonl") if args.record else None),
                                explore_rate=max(args.explore_rate, 0.2) if args.record else 0.0))
        print(f"Watch/play along: in Quake 'connect 127.0.0.1:{port}' (or your server IP)")

    elif args.mode == "dm-players":
        if args.server:
            host, port = _hp(args.server)
        elif args.host:
            server = start_server(args, deathmatch=True, maxclients=args.slots)
            host, port = "127.0.0.1", args.port
            print(f"Server is running. Other players connect with 'connect <your-IP>:{port}'")
        else:
            sys.exit("specify --server host:port or --host")
        agents.append(llm_bot(args, host, port))

    try:
        run_agents(agents, args.duration)
    finally:
        summary(agents)
        if server:
            server.send_signal(signal.SIGTERM)
            server.wait(5)


def _hp(s: str):
    host, _, port = s.partition(":")
    return host, int(port or 26000)


if __name__ == "__main__":
    main()
