"""One bot = one network client. Glues together connection, parser,
world model, navigation, reflex layer and (optionally) the LLM strategist."""
from __future__ import annotations

import json
import random
import time

from .bsp import load_map
from .nav import GridPlanner, NavGraph
from .net import NetConnection
from .protocol import CLC_STRINGCMD, Parser, build_move
from .reflex import Reflex, Style
from .state import GameState
from .strategist import Strategist
from .world import World

TICK = 1 / 20


class Agent:
    def __init__(self, host: str, port: int, name: str, basedirs: list[str],
                 strategist: Strategist | None = None, style: Style | None = None,
                 color=(4, 4), chat: bool = False, log=print, quiet: bool = False,
                 bind_ip: str = "0.0.0.0", difficulty: int = 1,
                 record: str | None = None, explore_rate: float = 0.0, horizon: float = 10.0):
        self.host, self.port = host, port
        self.bind_ip = bind_ip
        self.difficulty = difficulty
        # training-data recording: (situation, options, choice) + outcome after `horizon` s
        self.record_file = open(record, "a", encoding="utf-8") if record else None
        self.explore_rate = explore_rate
        self.horizon = horizon
        self._pending: list[dict] = []
        self._last_record = 0.0
        self._random_goal = None
        self.name = name
        self.basedirs = basedirs
        self.state = GameState()
        self.parser = Parser(self.state, name, color)
        self.strategist = strategist
        self.style = style or Style()
        self.chat = chat
        self.log = (lambda *a: None) if quiet else (lambda *a: log(f"[{name}]", *a))
        self.conn: NetConnection | None = None
        self.world: World | None = None
        self.reflex: Reflex | None = None
        self.running = True
        self.current_goal = None
        self._last_health = 100
        self._last_report = 0.0
        self.stats = {"frags": 0, "deaths": 0, "levels": 0}

    # ------------------------------------------------------------ map load
    # ------------------------------------------------------- data recording
    def _snapshot(self) -> dict:
        s = self.state
        frags = s.scores[s.my_slot].frags if 0 <= s.my_slot < len(s.scores) else 0
        return {"frags": frags, "deaths": self.stats["deaths"], "health": s.me.health, "armor": s.me.armor,
                "monsters": s.monsters_killed, "secrets": s.secrets_found, "levels": self.stats["levels"],
                "ammo": s.me.shells + s.me.nails + 2 * s.me.rockets + s.me.cells, "items": s.me.items}

    def _record(self, goals, goal):
        now = time.monotonic()
        changed = self.current_goal is None or (goal and goal.id != self.current_goal.id)
        if not goal or (not changed and now - self._last_record < 3.0):
            return
        self._last_record = now
        d = self.strategist.current() if self.strategist else {}
        self._pending.append({
            "t": now, "map": self.state.mapname, "mode": "story" if self.campaign else "deathmatch",
            "prompt": self.world.summary(self.campaign, goals),
            "options": [g.id for g in goals[:14]],
            "choice": goal.id, "aggression": round(self.style.aggression, 2),
            "source": "llm" if d.get("ziel") == goal.id else
                      ("explore" if self._random_goal and self._random_goal[0] == goal.id else "heuristic"),
            "before": self._snapshot()})

    def _flush_records(self):
        now = time.monotonic()
        while self._pending and now - self._pending[0]["t"] >= self.horizon:
            r = self._pending.pop(0)
            after = self._snapshot()
            b = r.pop("before")
            r.pop("t")
            r["outcome"] = {
                "frags": after["frags"] - b["frags"], "deaths": after["deaths"] - b["deaths"],
                "health": after["health"] - b["health"], "armor": after["armor"] - b["armor"],
                "monsters": after["monsters"] - b["monsters"], "secrets": after["secrets"] - b["secrets"],
                "level_done": after["levels"] > b["levels"], "ammo": after["ammo"] - b["ammo"],
                "new_items": bin(after["items"] & ~b["items"]).count("1")}
            r["reward"] = reward(r["outcome"], r["mode"])
            self.record_file.write(json.dumps(r, ensure_ascii=False) + "\n")
            self.record_file.flush()

    def _on_new_map(self):
        s = self.state
        s.new_map = False
        bsp = load_map(self.basedirs, s.mapname)
        if bsp is None:
            self.log(f"WARNUNG: maps/{s.mapname}.bsp nicht gefunden – spiele ohne Kartenwissen")
        t0 = time.monotonic()
        nav = NavGraph(bsp) if bsp else None
        self.world = World(s, bsp)
        planner = GridPlanner(bsp, deathmatch=not self.campaign, skill=self.difficulty) if bsp else None
        self.world.planner = planner
        if planner:
            spawn = next((e.get("origin") for e in bsp.entities
                          if e.get("classname") in ("info_player_start", "info_player_deathmatch")), None)
            if spawn:
                import threading
                from .bsp import vec
                o = vec(spawn)
                map_now = s.mapname

                def warm():
                    t0 = time.monotonic()
                    n = planner.warmup((o[0], o[1], o[2] + 24), stop=lambda: s.mapname != map_now)
                    self.log(f"Navigationsgitter fertig: {n} begehbare Zellen in {time.monotonic() - t0:.1f}s")
                threading.Thread(target=warm, daemon=True).start()
        self.reflex = Reflex(self.world, nav, self.style, planner)
        self._door_check = 0.0
        self.stats["levels"] += 1
        self.log(f"Map {s.mapname} geladen: {len(nav.nodes) if nav else 0} Wegpunkte "
                 f"in {time.monotonic() - t0:.1f}s, Modus {'Story' if self.campaign else 'Deathmatch'}")

    @property
    def campaign(self) -> bool:
        return self.state.gametype == 0

    # --------------------------------------------------------------- loop
    def run(self, duration: float | None = None):
        self.conn = NetConnection(self.host, self.port, bind_ip=self.bind_ip)
        self.conn.connect()
        self.log(f"verbunden mit {self.host}:{self.port}")
        start = last = time.monotonic()
        try:
            while self.running:
                now = time.monotonic()
                if duration and now - start > duration:
                    break
                for _, msg in self.conn.poll():
                    self.parser.parse(msg)
                for rep in self.parser.replies:
                    self.conn.send_reliable(rep)
                self.parser.replies.clear()
                if self.state.new_map:
                    self._on_new_map()
                if self.conn.silent_for > 20:
                    raise TimeoutError("Server antwortet nicht mehr")
                if self.state.signon == 4 and self.reflex:
                    self._tick(now - last)
                last = now
                time.sleep(max(0.0, TICK - (time.monotonic() - now)))
        except EOFError as e:
            self.log(str(e))
        finally:
            self.conn.close()

    def _tick(self, dt: float):
        s, w = self.state, self.world
        for _, kind, data in s.events:
            if kind == "frag":
                self.stats["frags"] += 1
            elif kind == "died":
                self.stats["deaths"] += 1
        urgent = any(k in ("died", "spawned", "serverinfo") for _, k, _ in s.events)
        s.events.clear()
        if s.me.health < 40 <= self._last_health:
            urgent = True
        self._last_health = s.me.health

        goals = w.goals(self.campaign)
        goal = goals[0] if goals else None
        if self.strategist:
            self.strategist.maybe_think(w.summary(self.campaign, goals), {g.id for g in goals}, urgent)
            d = self.strategist.current()
            if d.get("ziel"):
                goal = next((g for g in goals if g.id == d["ziel"]), goal)
            if "aggression" in d:
                try:
                    self.style.aggression = max(0.0, min(1.0, float(d["aggression"])))
                except (TypeError, ValueError):
                    pass
            if self.chat and self.strategist.chat_queue:
                text = self.strategist.chat_queue.pop(0).replace('"', "'")
                self.conn.send_reliable(bytes([CLC_STRINGCMD]) + f'say "{text}"'.encode("latin-1", "replace") + b"\0")
        if self.explore_rate and goals:
            # occasionally try a non-default option so the data shows what else works
            if self._random_goal is None or time.monotonic() - self._random_goal[1] > 5:
                pick = random.choice(goals[:6]) if random.random() < self.explore_rate else None
                self._random_goal = (pick.id if pick else None, time.monotonic())
            if self._random_goal[0]:
                goal = next((g for g in goals if g.id == self._random_goal[0]), goal)
        if self.record_file:
            self._record(goals, goal)
        if goal and (self.current_goal is None or goal.id != self.current_goal.id):
            self.log(f"Ziel: {goal.label} ({int(goal.distance)} E.)")
        self.current_goal = goal

        if self.reflex.planner and time.monotonic() - self._door_check > 0.5:
            self._door_check = time.monotonic()
            if self.reflex.planner.update_doors(s):
                self.reflex.replan = True
                self.log(f"Tür geöffnet – plane neu ({len(self.reflex.planner.open_doors)} offen)")
        cmd = self.reflex.tick(goal, dt, self.campaign)
        if self.record_file:
            self._flush_records()
        self.conn.send_unreliable(build_move(s, cmd.angles, cmd.forward, cmd.side, cmd.up,
                                             cmd.attack, cmd.jump, cmd.impulse))
        if time.monotonic() - self._last_report > 10:
            self._last_report = time.monotonic()
            me = s.me
            extra = (f"Monster {s.monsters_killed}/{s.monsters_total}" if self.campaign
                     else f"Frags {s.scores[s.my_slot].frags if 0 <= s.my_slot < len(s.scores) else '?'}")
            self.log(f"HP {me.health} Armor {me.armor} | {extra} | Tode {self.stats['deaths']} | "
                     f"Pos {tuple(int(x) for x in s.origin)} | Wegpunkte {len(self.reflex.nav.nodes) if self.reflex.nav else 0}")


def reward(o: dict, mode: str) -> float:
    """Single score for an outcome window; used to filter/weight training data."""
    r = 3.0 * o["frags"] - 4.0 * o["deaths"] + 0.02 * max(-100, o["health"]) + 0.01 * o["armor"]
    r += 0.5 * o["new_items"] + 0.005 * o["ammo"]
    if mode == "story":
        r += 1.5 * o["monsters"] + 2.0 * o["secrets"] + (20.0 if o["level_done"] else 0.0)
    return round(r, 3)
