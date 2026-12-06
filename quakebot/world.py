"""World model on top of the raw GameState: who is an enemy, which items are
up, what goals exist (items, exits, buttons, enemies). Produces the numbered
option list the LLM chooses from."""
from __future__ import annotations

import math
from dataclasses import dataclass

from .bsp import BSP, vec
from .knowledge import ITEMS, MONSTERS, classify, item_need
from .nav import dist
from .state import GameState, IT_KEY1, IT_KEY2

PLAYER_DEATH_FRAMES = range(41, 103)
ITEM_RESPAWN = 25.0


@dataclass
class Target:
    num: int
    kind: str            # player | monster
    name: str
    origin: tuple
    velocity: tuple
    distance: float
    visible: bool
    danger: float


@dataclass
class Goal:
    id: str
    kind: str            # item | exit | button | enemy | explore | door | secret
    label: str
    pos: tuple
    value: float
    distance: float


class World:
    def __init__(self, state: GameState, bsp: BSP | None):
        self.s = state
        self.bsp = bsp
        self.locked_doors: list = []   # (targetname, model, pos, message)
        self.taken: dict[int, float] = {}     # item entity -> time we saw it missing
        self.static_goals = self._static_goals() if bsp else []
        self.used_buttons: set[str] = set()
        self.unreachable: dict[str, float] = {}   # goal id -> time the planner gave up

    # ------------------------------------------------------------- statics
    def _static_goals(self):
        out = []
        for i, e in enumerate(self.bsp.entities):
            cn = e.get("classname", "")
            pos = None
            if "model" in e and e["model"].startswith("*"):
                pos = self.bsp.submodel_center(e["model"])
            elif "origin" in e:
                pos = vec(e["origin"])
            if not pos:
                continue
            if cn == "trigger_changelevel":
                out.append(("exit", f"Levelausgang → {e.get('map', '?')}", pos, f"x{i}"))
            elif cn == "func_button":
                tgt = e.get("target")
                what = f" (löst '{tgt}' aus)" if tgt else ""
                shoot = ", muss angeschossen werden" if float(e.get("health", "0") or 0) > 0 else ""
                out.append(("button", f"Schalter{what}{shoot}", pos, f"b{i}"))
            elif cn == "trigger_secret":
                out.append(("secret", "Geheimbereich", pos, f"s{i}"))
            elif cn == "func_door" and int(e.get("spawnflags", "0")) & (8 | 16):
                key = "Goldschlüssel" if int(e["spawnflags"]) & 8 else "Silberschlüssel"
                out.append(("door", f"Tür (braucht {key})", pos, f"d{i}"))
            elif cn in ("func_door", "func_door_secret") and e.get("targetname"):
                msg = f", Hinweis: \"{e['message']}\"" if e.get("message") else ""
                self.locked_doors.append((e["targetname"], e.get("model"), pos, msg))
        return out

    # ---------------------------------------------------------- perception
    @property
    def eye(self):
        o = self.s.origin
        return (o[0], o[1], o[2] + self.s.me.viewheight)

    def can_see(self, p, z: float = 8.0) -> bool:
        if not self.bsp:
            return True
        return self.bsp.line_of_sight(self.eye, (p[0], p[1], p[2] + z))

    def targets(self) -> list[Target]:
        s = self.s
        out = []
        me = s.viewentity
        for e in s.visible():
            if e.num == me:
                continue
            model = s.model_name(e)
            kind = classify(model)
            if kind == "player":
                if e.frame in PLAYER_DEATH_FRAMES:
                    continue
                if s.gametype == 0:
                    continue  # coop: other players are friends
                slot = e.num - 1
                name = s.scores[slot].name if 0 <= slot < len(s.scores) else f"Spieler {e.num}"
                danger = 1.0
            elif kind == "monster":
                # corpses don't animate: frame unchanged for 2s while in view
                if s.time - e.frame_changed_at > 2.0 and math.hypot(*e.velocity[:2]) < 1:
                    continue
                name, hp = MONSTERS[model]
                danger = min(3.0, 0.5 + hp / 200)
            else:
                continue
            d = dist(self.s.origin, e.origin)
            out.append(Target(e.num, kind, name, e.origin, e.velocity, d, self.can_see(e.origin), danger))
        out.sort(key=lambda t: (not t.visible, t.distance / t.danger))
        return out

    def items(self):
        """Yield (entity, name, kind, value, available)."""
        s = self.s
        for e in s.entities.values():
            model = s.models[e.baseline.modelindex] if e.baseline.modelindex < len(s.models) else ""
            if model not in ITEMS:
                continue
            name, kind, value = ITEMS[model]
            fresh = s.time - e.msgtime < 0.2
            if fresh and e.modelindex:
                self.taken.pop(e.num, None)
                avail = True
            elif fresh and not e.modelindex:
                self.taken.setdefault(e.num, s.time)
                avail = False
            elif e.num in self.taken:
                avail = s.time - self.taken[e.num] > ITEM_RESPAWN
            else:
                # out of view: if we are close and see the spot, it's gone
                d = dist(s.origin, e.baseline.origin)
                if d < 250 and self.can_see(e.baseline.origin, 16):
                    self.taken[e.num] = s.time
                    avail = False
                else:
                    avail = True
            yield e, name, kind, value, avail

    # --------------------------------------------------------------- goals
    def goals(self, campaign: bool) -> list[Goal]:
        s, me, pos = self.s, self.s.me, self.s.origin
        out: list[Goal] = []
        for e, name, kind, value, avail in self.items():
            if not avail:
                continue
            need = item_need(kind, name, me)
            if need <= 0:
                continue
            d = dist(pos, e.baseline.origin)
            out.append(Goal(f"i{e.num}", "item", name, e.baseline.origin, value * need, d))
        for t in self.targets()[:3]:
            out.append(Goal(f"e{t.num}", "enemy", f"{t.name} ({'sichtbar' if t.visible else 'hörbar/nah'})",
                            t.origin, 60 * t.danger, t.distance))
        if campaign:
            have_keys = me.items & (IT_KEY1 | IT_KEY2)
            for kind, label, p, gid in self.static_goals:
                if kind == "button" and gid in self.used_buttons:
                    continue
                if kind == "door" and not have_keys:
                    continue
                value = {"exit": 40, "button": 50, "secret": 20, "door": 80}[kind]
                out.append(Goal(gid, kind, label, p, value, dist(pos, p)))
        out.append(Goal("explore", "explore", "Unbekannte Bereiche erkunden", pos, 10, 0))
        for g in out:
            t = self.unreachable.get(g.id)
            if t is not None and s.time - t < 30:
                g.value *= 0.05
                g.label += " (Weg unbekannt)"

        out.sort(key=lambda g: -g.value / (1 + g.distance / 300))
        return out

    def door_open(self, model) -> bool:
        return bool(self.planner and model in self.planner.open_doors)

    planner = None   # set by the agent

    def summary(self, campaign: bool, goals: list[Goal]) -> str:
        s, me = self.s, self.s.me
        lines = [f"Map: {s.mapname} ({s.levelname}) – Modus: {'Story' if campaign else 'Deathmatch'}",
                 f"Gesundheit {me.health}, Rüstung {me.armor}, Munition: Shells {me.shells}, "
                 f"Nägel {me.nails}, Raketen {me.rockets}, Zellen {me.cells}"]
        if campaign:
            lines.append(f"Monster {s.monsters_killed}/{s.monsters_total}, Secrets {s.secrets_found}/{s.secrets_total}")
        else:
            board = sorted((sc for sc in s.scores if sc.name), key=lambda sc: -sc.frags)
            lines.append("Punktestand: " + ", ".join(f"{sc.name} {sc.frags}" for sc in board[:8]))
        if campaign and self.locked_doors:
            closed = [d for d in self.locked_doors if not self.door_open(d[1])]
            if closed:
                lines.append("Verschlossene Türen (öffnen sich nur über Schalter/Trigger mit gleichem Namen):")
                for name, _, p, msg in closed[:6]:
                    lines.append(f"  '{name}' bei {int(dist(s.origin, p))} Einheiten{msg}")
        if s.centerprint:
            lines.append(f"Letzte Bildschirmmeldung: {s.centerprint.strip()}")
        lines.append("Mögliche Ziele (id: Beschreibung, Entfernung):")
        for g in goals[:14]:
            lines.append(f"  {g.id}: {g.label}, {int(g.distance)} Einheiten")
        return "\n".join(lines)
