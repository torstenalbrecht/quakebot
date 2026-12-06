"""Game state as the bot sees it: built purely from server messages."""
from __future__ import annotations

from dataclasses import dataclass, field

# items bitfield (quakedef.h)
IT_SHOTGUN = 1
IT_SUPER_SHOTGUN = 2
IT_NAILGUN = 4
IT_SUPER_NAILGUN = 8
IT_GRENADE_LAUNCHER = 16
IT_ROCKET_LAUNCHER = 32
IT_LIGHTNING = 64
IT_AXE = 4096
IT_KEY1 = 131072
IT_KEY2 = 262144
IT_INVISIBILITY = 524288
IT_INVULNERABILITY = 1048576
IT_SUIT = 2097152
IT_QUAD = 4194304


@dataclass
class Baseline:
    modelindex: int = 0
    frame: int = 0
    colormap: int = 0
    skin: int = 0
    origin: tuple = (0.0, 0.0, 0.0)
    angles: tuple = (0.0, 0.0, 0.0)
    effects: int = 0


@dataclass
class Entity:
    num: int
    baseline: Baseline = field(default_factory=Baseline)
    modelindex: int = 0
    frame: int = 0
    colormap: int = 0
    skin: int = 0
    effects: int = 0
    origin: tuple = (0.0, 0.0, 0.0)
    angles: tuple = (0.0, 0.0, 0.0)
    prev_origin: tuple = (0.0, 0.0, 0.0)
    msgtime: float = -1.0
    prev_msgtime: float = -1.0
    frame_changed_at: float = 0.0   # for corpse detection
    velocity: tuple = (0.0, 0.0, 0.0)


@dataclass
class Score:
    name: str = ""
    frags: int = 0
    colors: int = 0


@dataclass
class Me:
    health: int = 100
    armor: int = 0
    items: int = 0
    weapon_model: int = 0
    active_weapon: int = 0
    current_ammo: int = 0
    shells: int = 0
    nails: int = 0
    rockets: int = 0
    cells: int = 0
    onground: bool = False
    inwater: bool = False
    velocity: tuple = (0.0, 0.0, 0.0)
    viewheight: int = 22


@dataclass
class GameState:
    protocol: int = 0
    protocolflags: int = 0
    maxclients: int = 1
    gametype: int = 0          # 0 = coop/single, 1 = deathmatch
    levelname: str = ""
    mapname: str = ""
    models: list = field(default_factory=lambda: [""])
    sounds: list = field(default_factory=lambda: [""])
    entities: dict = field(default_factory=dict)
    scores: list = field(default_factory=list)
    me: Me = field(default_factory=Me)
    viewentity: int = 0
    viewangles: list = field(default_factory=lambda: [0.0, 0.0, 0.0])
    time: float = 0.0
    signon: int = 0
    intermission: int = 0
    paused: bool = False
    monsters_total: int = 0
    monsters_killed: int = 0
    secrets_total: int = 0
    secrets_found: int = 0
    stats: dict = field(default_factory=dict)
    centerprint: str = ""
    console: list = field(default_factory=list)   # recent svc_print lines
    events: list = field(default_factory=list)     # (time, kind, data) for the agent
    damage_from: tuple | None = None               # origin of last damage
    damage_time: float = -10.0
    new_map: bool = False

    # ------------------------------------------------------------ helpers
    def model_name(self, ent: Entity) -> str:
        if 0 <= ent.modelindex < len(self.models):
            return self.models[ent.modelindex]
        return ""

    def visible(self, max_age: float = 0.15):
        """Entities updated in the latest server frame(s) (i.e. inside PVS)."""
        for e in self.entities.values():
            if e.modelindex and self.time - e.msgtime <= max_age:
                yield e

    @property
    def self_entity(self) -> Entity | None:
        return self.entities.get(self.viewentity)

    @property
    def origin(self) -> tuple:
        e = self.self_entity
        return e.origin if e else (0.0, 0.0, 0.0)

    @property
    def my_slot(self) -> int:
        return self.viewentity - 1

    def push_event(self, kind: str, data=None):
        self.events.append((self.time, kind, data))
        del self.events[:-200]
