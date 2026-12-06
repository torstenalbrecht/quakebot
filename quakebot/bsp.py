"""Minimal Quake BSP reader (BSP29 and BSP2) for the bot:
- point contents in hull 0 (points) and hull 1 (player-sized box)
- line-of-sight / walkability traces by sampling
- entity lump (items, exits, buttons, monsters, spawn points)
- PAK / PK3 / loose-file lookup like the engine does
"""
from __future__ import annotations

import math
import os
import re
import struct
import zipfile

CONTENTS_EMPTY = -1
CONTENTS_SOLID = -2
CONTENTS_WATER = -3
CONTENTS_SLIME = -4
CONTENTS_LAVA = -5
CONTENTS_SKY = -6

LUMP_ENTITIES, LUMP_PLANES, LUMP_NODES, LUMP_CLIPNODES, LUMP_LEAFS, LUMP_MODELS = 0, 1, 5, 9, 10, 14


# ---------------------------------------------------------------- file lookup
def find_game_file(basedirs: list[str], path: str) -> bytes | None:
    """Search loose files, then pak files (highest number first), then pk3."""
    for base in basedirs:
        loose = os.path.join(base, path)
        if os.path.isfile(loose):
            with open(loose, "rb") as f:
                return f.read()
        if not os.path.isdir(base):
            continue
        paks = sorted((p for p in os.listdir(base) if re.fullmatch(r"pak\d+\.pak", p, re.I)),
                      key=lambda p: -int(re.findall(r"\d+", p)[0]))
        for pak in paks:
            data = _read_from_pak(os.path.join(base, pak), path)
            if data is not None:
                return data
        for pk3 in sorted(p for p in os.listdir(base) if p.lower().endswith(".pk3")):
            try:
                with zipfile.ZipFile(os.path.join(base, pk3)) as z:
                    if path in z.namelist():
                        return z.read(path)
            except zipfile.BadZipFile:
                continue
    return None


def _read_from_pak(pakfile: str, path: str) -> bytes | None:
    with open(pakfile, "rb") as f:
        ident, dirofs, dirlen = struct.unpack("<4sii", f.read(12))
        if ident != b"PACK":
            return None
        f.seek(dirofs)
        directory = f.read(dirlen)
        for i in range(dirlen // 64):
            name, pos, length = struct.unpack_from("<56sii", directory, i * 64)
            if name.split(b"\0", 1)[0].decode("latin-1").lower() == path.lower():
                f.seek(pos)
                return f.read(length)
    return None


# ------------------------------------------------------------------- BSP
class BSP:
    def __init__(self, data: bytes):
        version = data[:4]
        if version == b"BSP2":
            self.bsp2 = True
        elif struct.unpack_from("<i", data)[0] == 29:
            self.bsp2 = False
        else:
            raise ValueError(f"BSP-Version {version!r} nicht unterstützt")
        lumps = [struct.unpack_from("<ii", data, 4 + 8 * i) for i in range(15)]

        def lump(i):
            ofs, ln = lumps[i]
            return data[ofs:ofs + ln]

        # planes: normal(3f) dist(f) type(i)
        pl = lump(LUMP_PLANES)
        self.planes = [struct.unpack_from("<4fi", pl, i) for i in range(0, len(pl), 20)]

        if self.bsp2:
            nd, nsz = lump(LUMP_NODES), 44
            self.nodes = [struct.unpack_from("<iii", nd, i) for i in range(0, len(nd), nsz)]
            cn = lump(LUMP_CLIPNODES)
            self.clipnodes = [struct.unpack_from("<iii", cn, i) for i in range(0, len(cn), 12)]
            lf, lsz = lump(LUMP_LEAFS), 44
        else:
            nd, nsz = lump(LUMP_NODES), 24
            # children are unsigned shorts in some ports; treat >0xfff0 as leaf
            self.nodes = []
            for i in range(0, len(nd), nsz):
                p, c0, c1 = struct.unpack_from("<ihh", nd, i)
                self.nodes.append((p, c0, c1))
            cn = lump(LUMP_CLIPNODES)
            self.clipnodes = [struct.unpack_from("<ihh", cn, i) for i in range(0, len(cn), 8)]
            lf, lsz = lump(LUMP_LEAFS), 28
        self.leaf_contents = [struct.unpack_from("<i", lf, i)[0] for i in range(0, len(lf), lsz)]

        md = lump(LUMP_MODELS)
        self.models = []
        for i in range(0, len(md), 64):
            v = struct.unpack_from("<9f4i", md, i)
            self.models.append({"mins": v[0:3], "maxs": v[3:6], "origin": v[6:9], "headnode": v[9:13]})

        self.entities = parse_entities(lump(LUMP_ENTITIES).split(b"\0", 1)[0].decode("latin-1"))

    # ----------------------------------------------------------- contents
    def contents(self, p, hull: int = 0) -> int:
        planes = self.planes
        if hull == 0:
            nodes = self.nodes
            n = self.models[0]["headnode"][0]
            while n >= 0:
                p_idx, c0, c1 = nodes[n]
                nx, ny, nz, dist, ptype = planes[p_idx]
                d = (p[ptype] - dist) if ptype < 3 else (nx * p[0] + ny * p[1] + nz * p[2] - dist)
                n = c0 if d >= 0 else c1
            return self.leaf_contents[-1 - n]
        clip = self.clipnodes
        n = self.models[0]["headnode"][hull]
        while n >= 0:
            p_idx, c0, c1 = clip[n]
            nx, ny, nz, dist, ptype = planes[p_idx]
            d = (p[ptype] - dist) if ptype < 3 else (nx * p[0] + ny * p[1] + nz * p[2] - dist)
            n = c0 if d >= 0 else c1
        return n

    def solid(self, p, hull: int = 1) -> bool:
        return self.contents(p, hull) == CONTENTS_SOLID

    def trace_clear(self, a, b, hull: int = 0, step: float = 8.0) -> bool:
        """True if nothing solid lies on the segment a->b (sampled)."""
        dx, dy, dz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
        dist = math.sqrt(dx * dx + dy * dy + dz * dz)
        n = max(1, int(dist / step))
        for i in range(1, n + 1):
            t = i / n
            c = self.contents((a[0] + dx * t, a[1] + dy * t, a[2] + dz * t), hull)
            if c == CONTENTS_SOLID or c == CONTENTS_SKY:
                return False
        return True

    def line_of_sight(self, eye, target) -> bool:
        return self.trace_clear(eye, target, hull=0, step=8.0)

    def ground_below(self, p, max_drop: float = 256.0) -> float | None:
        """Distance to the floor below p for a player-sized box (hull 1)."""
        z = 0.0
        while z <= max_drop:
            if self.solid((p[0], p[1], p[2] - z - 1), 1):
                return z
            z += 8.0
        return None

    def hazard_at(self, p) -> bool:
        c = self.contents((p[0], p[1], p[2] - 24), 0)
        return c in (CONTENTS_LAVA, CONTENTS_SLIME)

    def submodel_center(self, model: str):
        """'*3' -> centre of brush model 3 (doors, triggers, buttons)."""
        if not model.startswith("*"):
            return None
        m = self.models[int(model[1:])]
        return tuple((lo + hi) / 2 for lo, hi in zip(m["mins"], m["maxs"]))


def parse_entities(text: str) -> list[dict]:
    ents, cur = [], None
    for tok in re.finditer(r'"([^"]*)"|([{}])', text):
        q, brace = tok.groups()
        if brace == "{":
            cur, key = {}, None
        elif brace == "}":
            if cur is not None:
                ents.append(cur)
            cur = None
        elif cur is not None:
            if key is None:
                key = q
            else:
                cur[key] = q
                key = None
    return ents


def vec(s: str):
    try:
        return tuple(float(x) for x in s.split())
    except ValueError:
        return None


def load_map(basedirs: list[str], mapname: str) -> BSP | None:
    data = find_game_file(basedirs, f"maps/{mapname}.bsp")
    return BSP(data) if data else None
