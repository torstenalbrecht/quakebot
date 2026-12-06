"""Navigation: a waypoint graph that is seeded from the map's entity lump and
grows as the bot walks around (like classic Quake bots), plus A* and local
obstacle avoidance."""
from __future__ import annotations

import heapq
import math
import random

from .bsp import BSP, vec

STEP = 18.0          # max stair height
NODE_SPACING = 96.0


def dist(a, b):
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def dist2d(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


class NavGraph:
    def __init__(self, bsp: BSP):
        self.bsp = bsp
        self.nodes: list[tuple] = []
        self.edges: dict[int, set[int]] = {}
        self.visited: set[int] = set()
        self.last_node: int | None = None
        self._seed()

    # ------------------------------------------------------------ building
    def add_node(self, p) -> int:
        self.nodes.append(tuple(p))
        idx = len(self.nodes) - 1
        self.edges[idx] = set()
        return idx

    def nearest(self, p, max_d: float = 1e9, need_los: bool = False) -> int | None:
        best, best_d = None, max_d
        for i, n in enumerate(self.nodes):
            d = dist(p, n)
            if d < best_d and (not need_los or self.bsp.trace_clear(_raise(p), _raise(n), 0, 16)):
                best, best_d = i, d
        return best

    def walkable(self, a, b, step: float = 16.0) -> bool:
        """Heuristic: player box fits at step height along the way, there is
        ground underneath and no lava/slime."""
        d = dist2d(a, b)
        if abs(b[2] - a[2]) > 64 and d < abs(b[2] - a[2]):
            return False
        n = max(1, int(d / step))
        for i in range(n + 1):
            t = i / n
            p = (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t + STEP)
            if self.bsp.solid(p, 1):
                return False
            if self.bsp.ground_below(p, 96) is None or self.bsp.hazard_at(p):
                return False
        return True

    def _seed(self):
        pts = []
        for e in self.bsp.entities:
            cn = e.get("classname", "")
            if cn.startswith(("item_", "weapon_", "info_player")) and "origin" in e:
                o = vec(e["origin"])
                if o:
                    # drop to the floor like droptofloor() does
                    g = self.bsp.ground_below((o[0], o[1], o[2] + 24), 256)
                    pts.append((o[0], o[1], o[2] + 24 - (g or 0)))
        for p in pts:
            if self.nearest(p, 48) is None:
                self.add_node(p)
        for i, a in enumerate(self.nodes):
            for j in range(i + 1, len(self.nodes)):
                b = self.nodes[j]
                if dist(a, b) < 700 and self.walkable(a, b):
                    self.edges[i].add(j)
                    self.edges[j].add(i)

    def observe(self, pos, onground: bool):
        """Called every tick with the bot's own position: learn the map."""
        if not onground:
            return
        near = self.nearest(pos, NODE_SPACING)
        if near is None:
            near = self.add_node(pos)
            for j, n in enumerate(self.nodes[:-1]):
                if dist(pos, n) < 300 and self.walkable(pos, n):
                    self.edges[near].add(j)
                    self.edges[j].add(near)
        if self.last_node is not None and near != self.last_node:
            # we actually walked/fell from last_node to here: edge is real
            if dist(self.nodes[self.last_node], self.nodes[near]) < 400:
                self.edges[self.last_node].add(near)
        self.visited.add(near)
        self.last_node = near

    # ------------------------------------------------------------- planning
    def path(self, start_pos, goal_pos) -> list[tuple] | None:
        s = self.nearest(start_pos, 400)
        g = self.nearest(goal_pos, 400)
        if s is None or g is None:
            return None
        if s == g:
            return [goal_pos]
        openq = [(0.0, s)]
        came = {s: None}
        cost = {s: 0.0}
        while openq:
            _, cur = heapq.heappop(openq)
            if cur == g:
                out = [goal_pos]
                while cur is not None:
                    out.append(self.nodes[cur])
                    cur = came[cur]
                return list(reversed(out))
            for nb in self.edges[cur]:
                c = cost[cur] + dist(self.nodes[cur], self.nodes[nb])
                if c < cost.get(nb, 1e18):
                    cost[nb] = c
                    came[nb] = cur
                    heapq.heappush(openq, (c + dist(self.nodes[nb], self.nodes[g]), nb))
        return None

    def avoid(self, pos, yaw_deg: float, probe: float = 64.0) -> float | None:
        """Find a walkable direction close to yaw. Returns new yaw or None."""
        for off in (0, 25, -25, 50, -50, 80, -80, 120, -120, 180):
            y = math.radians(yaw_deg + off)
            tgt = (pos[0] + math.cos(y) * probe, pos[1] + math.sin(y) * probe, pos[2])
            if self.walkable(pos, tgt):
                return yaw_deg + off
        return None

    def random_frontier(self, pos) -> tuple | None:
        """A known node far from where we have been — for exploration."""
        cands = [n for i, n in enumerate(self.nodes) if i not in self.visited]
        if not cands:
            return None
        cands.sort(key=lambda n: dist(pos, n))
        return random.choice(cands[:5])


def _raise(p, z: float = 22.0):
    return (p[0], p[1], p[2] + z)


# ---------------------------------------------------------------------------
# Grid A* directly on the BSP collision hull: finds routes through corridors
# and around obstacles that the sparse waypoint graph doesn't know yet.
# ---------------------------------------------------------------------------
CELL = 16.0
JUMP = 45.0
MAX_DROP = 220.0
DIRS = [(1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)]
PLAYER_MINS, PLAYER_MAXS = (-16, -16, -24), (16, 16, 32)

LIQUIDS = (-3, -4)          # water, slime (lava is never entered)
SWIM_DIRS = [(dx, dy, 0) for dx, dy in DIRS] + [(0, 0, 1), (0, 0, -1)]

# spawnflags that remove an entity: not in easy/normal/hard/deathmatch
INHIBIT = {0: 256, 1: 512, 2: 1024, 3: 1024}


class GridPlanner:
    def __init__(self, bsp: BSP, deathmatch: bool, skill: int = 1):
        self.bsp = bsp
        self.memo: dict = {}
        self.blockers = []
        flag = 2048 if deathmatch else INHIBIT.get(skill, 512)
        for e in bsp.entities:
            if e.get("classname") != "func_wall" or not e.get("model", "").startswith("*"):
                continue
            if int(e.get("spawnflags", "0")) & flag:
                continue  # removed in this mode
            self.blockers.append(self._box(e["model"]))
        # doors that do NOT open by walking into them: triggered (targetname),
        # secret doors, key doors. They block until we see them move.
        self.doors: dict[str, tuple] = {}
        for e in bsp.entities:
            cn = e.get("classname", "")
            if cn not in ("func_door", "func_door_secret") or not e.get("model", "").startswith("*"):
                continue
            sf = int(e.get("spawnflags", "0"))
            if sf & flag:
                continue
            if cn == "func_door_secret" or e.get("targetname") or sf & (8 | 16):
                self.doors[e["model"]] = self._box(e["model"])
        self.open_doors: set[str] = set()
        self.reachable: set = set()
        self.special: set = set()        # nodes path smoothing must keep
        self.lift_nodes: set = set()     # nodes where the bot has to stand and wait
        self.lifts: list[dict] = []
        self.teleports: list[tuple] = []
        self._load_movers(flag)

    def _load_movers(self, flag):
        ents = self.bsp.entities
        dests = {e["targetname"]: vec(e["origin"]) for e in ents
                 if e.get("classname") == "info_teleport_destination" and e.get("targetname") and "origin" in e}
        for e in ents:
            cn, model = e.get("classname", ""), e.get("model", "")
            if not model.startswith("*") or int(e.get("spawnflags", "0")) & flag:
                continue
            m = self.bsp.models[int(model[1:])]
            lo, hi = m["mins"], m["maxs"]
            if cn == "trigger_teleport":
                # with a targetname it only works after being fired -> unusable for planning
                d = dests.get(e.get("target", ""))
                if d and not e.get("targetname"):
                    box = (tuple(a - b for a, b in zip(lo, PLAYER_MAXS)), tuple(a - b for a, b in zip(hi, PLAYER_MINS)))
                    self.teleports.append((box, (d[0], d[1], d[2] + 27), e.get("target")))
            elif cn == "func_plat":
                height = float(e.get("height", 0) or 0) or (hi[2] - lo[2] - 8)
                speed = float(e.get("speed", 0) or 150)
                if e.get("targetname"):
                    # waits at the top until triggered: just a static floor for us
                    self.blockers.append(self._box(model))
                    continue
                # rests at the bottom; stepping on it raises it by `height`
                self.blockers.append(self._box(model, dz=-height))
                self._add_lift(lo, hi, hi[2] - height, hi[2], speed, "Lift")
            elif cn == "func_door" and e.get("angle") == "-1" and not e.get("targetname"):
                # door that moves up when touched = elevator in many id maps
                lip = float(e.get("lip", 8) or 8)
                travel = hi[2] - lo[2] - lip
                speed = float(e.get("speed", 0) or 100)
                self.blockers.append(self._box(model))
                self._add_lift(lo, hi, hi[2], hi[2] + travel, speed, "Aufzugstür")

    def _add_lift(self, lo, hi, z_bottom, z_top, speed, label):
        self.lifts.append({"xy": (lo[0] + 6, lo[1] + 6, hi[0] - 6, hi[1] - 6),
                           "bottom": z_bottom - PLAYER_MINS[2], "top": z_top - PLAYER_MINS[2],
                           "cost": (z_top - z_bottom) / speed * 320 + 120, "label": label})

    def mover_edges(self, x, y, z):
        """Extra graph edges: lifts (up and back down) and teleporters."""
        for lift in self.lifts:
            x0, y0, x1, y1 = lift["xy"]
            if not (x0 <= x <= x1 and y0 <= y <= y1):
                continue
            if abs(z - lift["bottom"]) < 6:
                top = (x, y, round(lift["top"]))
                self.special.add(top)
                self.lift_nodes.add(top)
                self.lift_nodes.add((x, y, round(z)))
                yield x, y, lift["top"], lift["cost"]
            elif abs(z - lift["top"]) < 6:
                bottom = (x, y, round(lift["bottom"]))
                self.special.add(bottom)
                yield x, y, lift["bottom"], lift["cost"] + 200   # wait for it to come back
        for (lo, hi), dest, _ in self.teleports:
            if lo[0] <= x <= hi[0] and lo[1] <= y <= hi[1] and lo[2] <= z <= hi[2]:
                fz = self.floor(dest[0], dest[1], dest[2], 256)
                if fz is not None:
                    self.special.add((x, y, round(z)))
                    self.special.add((dest[0], dest[1], round(fz)))
                    yield dest[0], dest[1], fz, 32.0

    def in_teleport(self, x, y, z) -> bool:
        return any(lo[0] <= x <= hi[0] and lo[1] <= y <= hi[1] and lo[2] <= z <= hi[2]
                   for (lo, hi), _, _ in self.teleports)

    def _box(self, model, dz: float = 0.0):
        m = self.bsp.models[int(model[1:])]
        shift = (0.0, 0.0, dz)
        return (tuple(a + d - b for a, d, b in zip(m["mins"], shift, PLAYER_MAXS)),
                tuple(a + d - b for a, d, b in zip(m["maxs"], shift, PLAYER_MINS)))

    def update_doors(self, state) -> bool:
        """Doors whose entity moved away from its baseline count as open."""
        opened = set()
        for e in state.entities.values():
            name = state.models[e.modelindex] if 0 < e.modelindex < len(state.models) else ""
            if name in self.doors:
                if any(abs(a - b) > 8 for a, b in zip(e.origin, e.baseline.origin)):
                    opened.add(name)
        # remember doors that opened even if they are out of view now
        new = (opened | self.open_doors) if state.gametype == 0 else opened
        if new != self.open_doors:
            self.open_doors = new
            self.memo.clear()
            return True
        return False

    def solid(self, p) -> bool:
        if self.bsp.solid(p, 1):
            return True
        for lo, hi in self.blockers:
            if lo[0] <= p[0] <= hi[0] and lo[1] <= p[1] <= hi[1] and lo[2] <= p[2] <= hi[2]:
                return True
        for model, (lo, hi) in self.doors.items():
            if model not in self.open_doors and lo[0] <= p[0] <= hi[0] and lo[1] <= p[1] <= hi[1] \
                    and lo[2] <= p[2] <= hi[2]:
                return True
        return False

    def floor(self, x, y, ztop, max_drop=MAX_DROP):
        """Origin z of a player standing below (x, y, ztop), or None."""
        if self.solid((x, y, ztop)):
            return None
        z = ztop
        while ztop - z <= max_drop:
            if self.bsp.contents((x, y, z - 8), 0) in LIQUIDS:
                return z - 8          # swimming node at the surface
            if self.solid((x, y, z - 8)):
                lo = z - 8
                while z - lo > 1:      # refine to 1 unit
                    mid = (z + lo) / 2
                    if self.solid((x, y, mid)):
                        lo = mid
                    else:
                        z = mid
                return z
            z -= 8
        return None

    def _step(self, x, y, z, nx, ny):
        key = (round(x), round(y), round(z), round(nx), round(ny))
        if key in self.memo:
            return self.memo[key]
        res = None
        for climb, extra in ((STEP, 0.0), (JUMP, 30.0)):
            top = z + climb
            mx, my = (x + nx) / 2, (y + ny) / 2
            if self.solid((x, y, top)) or self.solid((mx, my, top)):
                continue
            fz = self.floor(nx, ny, top)
            if fz is None:
                continue
            c = self.bsp.contents((nx, ny, fz - 20), 0)
            if c == -5:   # lava
                break
            drop = z - fz
            res = (fz, extra + (drop * 0.3 if drop > 40 else 0.0))
            break
        self.memo[key] = res
        return res

    def _gap_jumps(self, x, y, z, dx, dy):
        """Running jump across a pit: Quake covers ~200 units on flat ground."""
        key = ("j", round(x), round(y), round(z), dx, dy)
        if key in self.memo:
            return self.memo[key]
        out = []
        diag = 1.414 if dx and dy else 1.0
        k_min = max(2, int(48 / (CELL * diag)))
        k_max = int(200 / (CELL * diag))
        for k in range(k_min, k_max + 1):
            span = k * CELL * diag
            lx, ly = x + dx * k * CELL, y + dy * k * CELL
            # arc must be free
            blocked = False
            for t in (0.25, 0.5, 0.75):
                px, py = x + (lx - x) * t, y + (ly - y) * t
                if self.solid((px, py, z + 20 + 20 * (1 - abs(0.5 - t) * 2))):
                    blocked = True
                    break
            if blocked:
                break
            fz = self.floor(lx, ly, z + 16, 80)
            if fz is None or fz > z + 16 or fz < z - JUMP:
                continue   # no ledge here (pit bottom is just a drop)
            if self.bsp.contents((lx, ly, fz - 20), 0) in (-4, -5):
                continue
            out.append((lx, ly, fz, span + 40))
            break   # shortest landing is enough
        self.memo[key] = out
        return out

    def in_liquid(self, x, y, z) -> int:
        c = self.bsp.contents((x, y, z), 0)
        return c if c in LIQUIDS else 0

    def neighbours(self, x, y, z):
        if self.teleports and self.in_teleport(x, y, z):
            yield from self.mover_edges(x, y, z)
            return
        if self.lifts or self.teleports:
            yield from self.mover_edges(x, y, z)
        liquid = self.in_liquid(x, y, z)
        if liquid:
            yield from self._swim(x, y, z, liquid)
            return
        for dx, dy in DIRS:
            nx, ny = x + dx * CELL, y + dy * CELL
            st = self._step(x, y, z, nx, ny)
            if st is not None:
                yield nx, ny, st[0], CELL * (1.414 if dx and dy else 1.0) + st[1]
            if st is None or z - st[0] > JUMP:      # can't walk back up: try a jump
                yield from self._gap_jumps(x, y, z, dx, dy)

    def _swim(self, x, y, z, liquid):
        key = ("s", round(x), round(y), round(z))
        if key in self.memo:
            return self.memo[key]
        out = []
        mult = 1.3 if liquid == -3 else 4.0      # slime hurts
        for dx, dy, dz in SWIM_DIRS:
            nx, ny, nz = x + dx * CELL, y + dy * CELL, z + dz * CELL
            if self.solid((nx, ny, nz)):
                # climbing out onto a ledge right at the surface
                if dz == 0:
                    f = self.floor(nx, ny, z + 40, 30)
                    if f is not None and not self.in_liquid(nx, ny, f):
                        out.append((nx, ny, f, CELL * 2))
                continue
            if self.in_liquid(nx, ny, nz):
                out.append((nx, ny, nz, CELL * mult))
            elif dz >= 0:
                # surface / shore: stand on floor if there is one close below
                f = self.floor(nx, ny, nz, 40)
                if f is not None:
                    out.append((nx, ny, f, CELL * mult))
        self.memo[key] = out
        return out

    def warmup(self, start, limit: int = 60000, stop=lambda: False) -> int:
        """Flood-fill from the spawn so later A* runs are pure cache hits."""
        sz = self.floor(start[0], start[1], start[2] + 8, 64)
        s0 = (round(start[0] / CELL) * CELL, round(start[1] / CELL) * CELL, round(sz if sz is not None else start[2]))
        seen, todo = {s0}, [s0]
        while todo and len(seen) < limit and not stop():
            x, y, z = todo.pop()
            for nx, ny, fz, _ in self.neighbours(x, y, z):
                n = (nx, ny, round(fz))
                if n not in seen:
                    seen.add(n)
                    todo.append(n)
        self.reachable = seen
        return len(seen)

    def gap_ahead(self, pos, yaw_deg, look: float = 40.0) -> bool:
        """Is there a drop of more than 64 units right in front of us?"""
        r = math.radians(yaw_deg)
        px, py = pos[0] + math.cos(r) * look, pos[1] + math.sin(r) * look
        f = self.floor(px, py, pos[2] + STEP, 64)
        return f is None

    def plan(self, start, goal, budget: int = 40000, reach: float = 40.0):
        sx = round(start[0] / CELL) * CELL
        sy = round(start[1] / CELL) * CELL
        sz = self.floor(start[0], start[1], start[2] + 8, 64)
        if sz is None:
            sz = start[2]
        s0 = (sx, sy, round(sz))
        openq = [(0.0, 0.0, s0)]
        came = {s0: None}
        cost = {s0: 0.0}
        best, best_h = s0, dist(s0, goal)
        n = 0
        while openq and n < budget:
            _, g, cur = heapq.heappop(openq)
            if g > cost.get(cur, 1e18):
                continue
            n += 1
            h = dist(cur, goal)
            if h < best_h:
                best, best_h = cur, h
            if dist2d(cur, goal) < reach and abs(cur[2] - goal[2]) < 48:
                best = cur
                break
            x, y, z = cur
            for mx, my, fz, c in self.neighbours(x, y, z):
                    nxt = (mx, my, round(fz))
                    ng = g + c
                    if ng < cost.get(nxt, 1e18):
                        cost[nxt] = ng
                        came[nxt] = cur
                        heapq.heappush(openq, (ng + dist(nxt, goal) * 1.5, ng, nxt))
        reached = dist2d(best, goal) < reach and abs(best[2] - goal[2]) < 48
        path = []
        cur = best
        while cur is not None:
            path.append(cur)
            cur = came[cur]
        path.reverse()
        return self._smooth(path), reached

    def _smooth(self, path):
        """Drop intermediate cells while the straight line stays walkable."""
        if len(path) < 3:
            return path
        out = [path[0]]
        i = 0
        while i < len(path) - 1:
            j = min(len(path) - 1, i + 8)
            for k in range(i + 1, j):          # never skip lifts/teleporters
                if tuple(path[k]) in self.special:
                    j = k
                    break
            while j > i + 1 and not self._straight(path[i], path[j]):
                j -= 1
            out.append(path[j])
            i = j
        return out

    def _straight(self, a, b):
        """Walkable in a straight line: no wall, no pit, and no single rise
        higher than a stair step between consecutive samples."""
        if abs(a[2] - b[2]) > STEP:
            return False
        if self.in_liquid(*a) or self.in_liquid(*b):
            return False
        n = max(1, int(dist2d(a, b) / 8))
        prev = a[2]
        for k in range(1, n + 1):
            t = k / n
            x, y = a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t
            f = self.floor(x, y, prev + STEP, STEP + 24)
            if f is None or f - prev > STEP or prev - f > STEP:
                return False
            prev = f
        return abs(prev - b[2]) <= 4
