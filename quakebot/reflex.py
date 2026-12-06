"""The fast layer (20 Hz): aiming, shooting, dodging, walking to the current
goal. No LLM in here — this has to react within milliseconds."""
from __future__ import annotations

import math
import random
import threading
from dataclasses import dataclass

from .knowledge import best_weapon
from .nav import STEP, GridPlanner, NavGraph, dist, dist2d
from .world import Goal, Target, World


@dataclass
class Command:
    angles: tuple = (0.0, 0.0, 0.0)
    forward: float = 0.0
    side: float = 0.0
    up: float = 0.0
    attack: bool = False
    jump: bool = False
    impulse: int = 0


@dataclass
class Style:
    aggression: float = 0.6     # 0 = flee/avoid, 1 = always push
    skill: float = 0.7          # aim speed + accuracy, 0..1
    strafe: bool = True


def angle_diff(a, b):
    return (a - b + 180) % 360 - 180


class Reflex:
    def __init__(self, world: World, nav: NavGraph | None, style: Style,
                 planner: GridPlanner | None = None):
        self.w = world
        self.nav = nav
        self.planner = planner
        self.replan = False
        self._plan_thread: threading.Thread | None = None
        self._plan_result = None
        self.style = style
        self.yaw = 0.0
        self.pitch = 0.0
        self.strafe_dir = 1
        self.strafe_until = 0.0
        self.path: list[tuple] = []
        self.path_goal: tuple | None = None
        self.path_time = -10.0
        self.stuck_since = None
        self.last_pos = (0, 0, 0)
        self.respawn_press = 0.0
        self.explore_target = None
        self.wanted_weapon = 0

    # ------------------------------------------------------------- helpers
    def _look_at(self, p, dt: float, noise: float = 0.0):
        eye = self.w.eye
        dx, dy, dz = p[0] - eye[0], p[1] - eye[1], p[2] - eye[2]
        want_yaw = math.degrees(math.atan2(dy, dx))
        want_pitch = -math.degrees(math.atan2(dz, math.hypot(dx, dy)))
        rate = 180 + 900 * self.style.skill            # degrees per second
        dyaw = angle_diff(want_yaw, self.yaw)
        dpitch = want_pitch - self.pitch
        step = rate * dt
        self.yaw += max(-step, min(step, dyaw)) + random.gauss(0, noise)
        self.pitch += max(-step, min(step, dpitch)) + random.gauss(0, noise * 0.5)
        self.pitch = max(-70, min(80, self.pitch))
        self.yaw %= 360
        return abs(angle_diff(want_yaw, self.yaw)), abs(want_pitch - self.pitch)

    def _move_towards(self, p, cmd: Command, speed: float = 400):
        """Translate a world-space direction into forward/side for our yaw."""
        o = self.w.s.origin
        want = math.atan2(p[1] - o[1], p[0] - o[0])
        rel = want - math.radians(self.yaw)
        cmd.forward += math.cos(rel) * speed
        cmd.side += -math.sin(rel) * speed   # Quake: +side = right

    def _lead(self, t: Target, speed: float):
        if speed <= 0:
            return t.origin
        flight = t.distance / speed
        v = t.velocity
        aim = (t.origin[0] + v[0] * flight, t.origin[1] + v[1] * flight, t.origin[2])
        if speed < 1100 and abs(v[2]) < 50:
            aim = (aim[0], aim[1], aim[2] - 18)  # splash at the feet
        return aim

    # ------------------------------------------------------------ the tick
    def tick(self, goal: Goal | None, dt: float, campaign: bool) -> Command:
        s, me = self.w.s, self.w.s.me
        cmd = Command()
        now = s.time

        if s.intermission or me.health <= 0:
            # press fire to respawn / leave the intermission screen
            if now - self.respawn_press > 1.0:
                cmd.attack = True
                self.respawn_press = now
            cmd.angles = (self.pitch, self.yaw, 0)
            return cmd

        pos = s.origin
        if self.nav:
            self.nav.observe(pos, me.onground)

        targets = [t for t in self.w.targets() if t.visible]
        enemy = targets[0] if targets else None
        if goal and goal.kind == "enemy":
            chosen = [t for t in targets if f"e{t.num}" == goal.id]
            enemy = chosen[0] if chosen else enemy

        fighting = enemy is not None and (self.style.aggression > 0.2 or enemy.distance < 300)
        if fighting:
            w = best_weapon(me, enemy.distance, me.inwater)
            bit, impulse, _, speed, (lo, hi), _ = w
            if not me.active_weapon & bit and self.wanted_weapon != bit:
                cmd.impulse = impulse
                self.wanted_weapon = bit
            elif me.active_weapon & bit:
                self.wanted_weapon = 0
            aim = self._lead(enemy, speed)
            noise = (1 - self.style.skill) * 3.0
            eyaw, epitch = self._look_at(aim, dt, noise)
            tolerance = math.degrees(math.atan2(28, max(enemy.distance, 1))) + 2
            cmd.attack = eyaw < tolerance and epitch < tolerance * 1.5
            # movement: keep ideal range, circle strafe
            ideal = (lo + hi) / 2 * (1.3 - self.style.aggression * 0.6)
            if enemy.distance > ideal * 1.2:
                cmd.forward = 400
            elif enemy.distance < ideal * 0.6:
                cmd.forward = -400
            if self.style.strafe:
                if now > self.strafe_until:
                    self.strafe_dir = random.choice((-1, 1))
                    self.strafe_until = now + random.uniform(0.4, 1.2)
                cmd.side = 350 * self.strafe_dir
            if goal and goal.kind == "item" and self.style.aggression < 0.6:
                self._follow(goal.pos, cmd, now, look=False, goal_id=goal.id)
        else:
            # react to being hit from somewhere we can't see
            if s.damage_from and now - s.damage_time < 1.0:
                self._look_at(s.damage_from, dt)
                cmd.side = 400 * self.strafe_dir
            elif goal:
                self._follow(self._explore_pos(pos) if goal.kind == "explore" else goal.pos, cmd, now,
                             goal_id=None if goal.kind == "explore" else goal.id)
                if goal.kind == "button" and dist(pos, goal.pos) < 96:
                    self.w.used_buttons.add(goal.id)
                    cmd.attack = True   # shootable buttons
        self._unstick(pos, cmd, now)
        # normalise movement to max speed
        mag = math.hypot(cmd.forward, cmd.side)
        if mag > 400:
            cmd.forward, cmd.side = cmd.forward * 400 / mag, cmd.side * 400 / mag
        if me.inwater:
            wp = self.path[0] if self.path else None
            if wp is not None:
                cmd.up = max(-300.0, min(300.0, (wp[2] - pos[2]) * 6))
            else:
                cmd.up = 150   # stay near the surface
        cmd.angles = (self.pitch, self.yaw, 0)
        return cmd

    def _explore_pos(self, pos):
        if self.explore_target is None or dist2d(pos, self.explore_target) < 64:
            self.explore_target = self.nav.random_frontier(pos) if self.nav else None
            if self.explore_target is None:
                a = random.uniform(0, 2 * math.pi)
                self.explore_target = (pos[0] + math.cos(a) * 512, pos[1] + math.sin(a) * 512, pos[2])
        return self.explore_target

    def _follow(self, target, cmd: Command, now: float, look: bool = True, goal_id: str | None = None):
        pos = self.w.s.origin
        stale = (self.path_goal is None or dist(self.path_goal, target) > 64
                 or now - self.path_time > 4.0 or self.replan)
        if self._plan_result is not None:          # async plan finished
            cells, ok, tgt, gid = self._plan_result
            self._plan_result = None
            if tgt == self.path_goal:
                self.path = [tuple(c) for c in cells[1:]] + ([tuple(tgt)] if ok else [])
                if not ok and gid:
                    self.w.unreachable[gid] = now
                if not self.path:
                    self.path = [tuple(tgt)]
        if stale:
            self.replan = False
            self.path_goal, self.path_time = target, now
            if self.planner:
                if self._plan_thread is None or not self._plan_thread.is_alive():
                    if not self.path:
                        self.path = [tuple(target)]
                    self._plan_thread = threading.Thread(
                        target=self._plan_async, args=(pos, tuple(target), goal_id), daemon=True)
                    self._plan_thread.start()
            elif self.nav:
                self.path = self.nav.path(pos, target) or [target]
            else:
                self.path = [target]
        while len(self.path) > 1 and dist2d(pos, self.path[0]) < (32 if abs(self.path[0][2] - pos[2]) < 8 else 18):
            self.path.pop(0)
        wp = self.path[0] if self.path else target
        if self.planner and self._riding_lift(pos, wp):
            cmd.forward = cmd.side = 0.0     # stand still, the lift does the work
            return
        yaw = math.degrees(math.atan2(wp[1] - pos[1], wp[0] - pos[0]))
        if not self.planner and self.nav and dist2d(pos, wp) > 64:
            alt = self.nav.avoid(pos, yaw)
            if alt is not None:
                yaw = alt
        if look:
            dyaw = angle_diff(yaw, self.yaw)
            self.yaw = (self.yaw + max(-30, min(30, dyaw))) % 360
            self.pitch *= 0.8
            cmd.forward += 400 * max(0.0, math.cos(math.radians(dyaw)))
            cmd.side += -400 * math.sin(math.radians(dyaw)) * 0.5
        else:
            r = math.radians(yaw)
            self._move_towards((pos[0] + math.cos(r) * 100, pos[1] + math.sin(r) * 100, pos[2]), cmd)
        if wp[2] - pos[2] > STEP + 2 and dist2d(pos, wp) < 72:
            cmd.jump = True
        # running jump over a pit when the next waypoint is across it
        if (self.planner and self.w.s.me.onground and dist2d(pos, wp) > 56
                and wp[2] - pos[2] < 24 and self.planner.gap_ahead(pos, yaw)):
            cmd.jump = True

    def _riding_lift(self, pos, wp) -> bool:
        """Next waypoint is straight above/below us on a lift node."""
        if dist2d(pos, wp) > 40 or abs(wp[2] - pos[2]) < 40:
            return False
        key = (wp[0], wp[1], round(wp[2]))
        return key in self.planner.lift_nodes or key in self.planner.special

    def _plan_async(self, pos, target, goal_id):
        try:
            cells, ok = self.planner.plan(pos, target)
            self._plan_result = (cells, ok, target, goal_id)
        except Exception:
            self._plan_result = ([], False, target, goal_id)

    def _unstick(self, pos, cmd: Command, now: float):
        moving = abs(cmd.forward) + abs(cmd.side) > 100
        if moving and dist(pos, self.last_pos) < 2:
            if self.stuck_since is None:
                self.stuck_since = now
            elif now - self.stuck_since > 0.6:
                cmd.jump = True
                cmd.side = 400 * self.strafe_dir
                if now - self.stuck_since > 1.5:
                    self.strafe_dir *= -1
                    self.yaw = (self.yaw + random.uniform(90, 270)) % 360
                    self.path = []
                    self.replan = True
                    self.explore_target = None
                    self.stuck_since = now
        else:
            self.stuck_since = None
        self.last_pos = pos
