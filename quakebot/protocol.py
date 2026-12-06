"""Parser for NetQuake server messages (protocol 15, FitzQuake 666, RMQ 999)
and builder for client messages. Mirrors cl_parse.c of Quakespasm."""
from __future__ import annotations

import struct

from .state import Baseline, Entity, GameState, Score

PROTOCOL_NETQUAKE = 15
PROTOCOL_FITZQUAKE = 666
PROTOCOL_RMQ = 999

PRFL_SHORTANGLE = 1 << 1
PRFL_FLOATANGLE = 1 << 2
PRFL_24BITCOORD = 1 << 3
PRFL_FLOATCOORD = 1 << 4
PRFL_EDICTSCALE = 1 << 5
PRFL_INT32COORD = 1 << 7

U_MOREBITS, U_ORIGIN1, U_ORIGIN2, U_ORIGIN3 = 1 << 0, 1 << 1, 1 << 2, 1 << 3
U_ANGLE2, U_STEP, U_FRAME, U_SIGNAL = 1 << 4, 1 << 5, 1 << 6, 1 << 7
U_ANGLE1, U_ANGLE3, U_MODEL, U_COLORMAP = 1 << 8, 1 << 9, 1 << 10, 1 << 11
U_SKIN, U_EFFECTS, U_LONGENTITY, U_EXTEND1 = 1 << 12, 1 << 13, 1 << 14, 1 << 15
U_TRANS = 1 << 15
U_ALPHA, U_FRAME2, U_MODEL2, U_LERPFINISH = 1 << 16, 1 << 17, 1 << 18, 1 << 19
U_SCALE, U_EXTEND2 = 1 << 20, 1 << 23

SU_VIEWHEIGHT, SU_IDEALPITCH = 1 << 0, 1 << 1
SU_PUNCH1, SU_VELOCITY1 = 1 << 2, 1 << 5
SU_ONGROUND, SU_INWATER, SU_WEAPONFRAME = 1 << 10, 1 << 11, 1 << 12
SU_ARMOR, SU_WEAPON, SU_EXTEND1 = 1 << 13, 1 << 14, 1 << 15
SU_WEAPON2, SU_ARMOR2, SU_AMMO2 = 1 << 16, 1 << 17, 1 << 18
SU_SHELLS2, SU_NAILS2, SU_ROCKETS2, SU_CELLS2 = 1 << 19, 1 << 20, 1 << 21, 1 << 22
SU_EXTEND2, SU_WEAPONFRAME2, SU_WEAPONALPHA = 1 << 23, 1 << 24, 1 << 25

SND_VOLUME, SND_ATTENUATION, SND_LOOPING = 1, 2, 4
SND_LARGEENTITY, SND_LARGESOUND = 8, 16
B_LARGEMODEL, B_LARGEFRAME, B_ALPHA, B_SCALE = 1, 2, 4, 8

STAT_TOTALSECRETS, STAT_TOTALMONSTERS, STAT_SECRETS, STAT_MONSTERS = 11, 12, 13, 14

CLC_NOP, CLC_DISCONNECT, CLC_MOVE, CLC_STRINGCMD = 1, 2, 3, 4

TE_COORDS_ONLY = {0, 1, 2, 3, 4, 7, 8, 10, 11}
TE_BEAMS = {5, 6, 9, 13}
TE_EXPLOSION2 = 12


class BadMessage(Exception):
    pass


class Reader:
    __slots__ = ("d", "p", "flags")

    def __init__(self, data: bytes, flags: int):
        self.d, self.p, self.flags = data, 0, flags

    def eof(self):
        return self.p >= len(self.d)

    def _take(self, fmt: str, n: int):
        if self.p + n > len(self.d):
            raise BadMessage("read past end")
        v = struct.unpack_from(fmt, self.d, self.p)[0]
        self.p += n
        return v

    def byte(self):
        return self._take("<B", 1)

    def char(self):
        return self._take("<b", 1)

    def short(self):
        return self._take("<h", 2)

    def ushort(self):
        return self._take("<H", 2)

    def long(self):
        return self._take("<i", 4)

    def float(self):
        return self._take("<f", 4)

    def string(self) -> str:
        end = self.d.find(b"\0", self.p)
        if end < 0:
            end = len(self.d)
        s = self.d[self.p:end].decode("latin-1")
        self.p = end + 1
        return s

    def coord(self):
        f = self.flags
        if f & PRFL_FLOATCOORD:
            return self.float()
        if f & PRFL_INT32COORD:
            return self.long() / 16.0
        if f & PRFL_24BITCOORD:
            return self.short() + self.byte() / 255.0
        return self.short() / 8.0

    def angle(self):
        f = self.flags
        if f & PRFL_FLOATANGLE:
            return self.float()
        if f & PRFL_SHORTANGLE:
            return self.short() * (360.0 / 65536)
        return self.char() * (360.0 / 256)

    def vec(self):
        return (self.coord(), self.coord(), self.coord())


class Parser:
    """Feeds server messages into a GameState and collects replies
    (string commands) that the client must send back reliably."""

    def __init__(self, state: GameState, name: str = "LLM-Bot", color: tuple = (4, 4)):
        self.s = state
        self.name = name
        self.color = color
        self.replies: list[bytes] = []

    # ---------------------------------------------------------- outgoing
    def stringcmd(self, text: str):
        self.replies.append(bytes([CLC_STRINGCMD]) + text.encode("latin-1") + b"\0")

    def _signon_reply(self):
        n = self.s.signon
        if n == 1:
            self.stringcmd("prespawn")
        elif n == 2:
            self.stringcmd(f'name "{self.name}"\n')
            self.stringcmd(f"color {self.color[0]} {self.color[1]}\n")
            self.stringcmd("spawn ")
        elif n == 3:
            self.stringcmd("begin")

    # ---------------------------------------------------------- incoming
    def parse(self, data: bytes):
        s = self.s
        r = Reader(data, s.protocolflags)
        while not r.eof():
            cmd = r.byte()
            if cmd & U_SIGNAL:
                self._update(r, cmd & 127)
                continue
            h = self.HANDLERS.get(cmd)
            if h is None:
                raise BadMessage(f"unbekannte Servernachricht {cmd}")
            h(self, r)
            r.flags = s.protocolflags  # serverinfo may change flags mid-message

    # individual messages ---------------------------------------------
    def _nop(self, r):
        pass

    def _time(self, r):
        self.s.time = r.float()

    def _version(self, r):
        self.s.protocol = r.long()

    def _disconnect(self, r):
        self.s.push_event("disconnect")
        raise EOFError("Server hat die Verbindung beendet")

    def _print(self, r):
        text = r.string()
        clean = "".join(chr(ord(c) & 127) for c in text).strip()
        if clean:
            self.s.console.append(clean)
            del self.s.console[:-50]
            self.s.push_event("print", clean)

    def _centerprint(self, r):
        text = r.string()
        self.s.centerprint = text
        self.s.push_event("centerprint", text)

    def _stufftext(self, r):
        text = r.string()
        for line in text.split("\n"):
            line = line.strip()
            if line == "reconnect":
                self.s.signon = 0
                self.s.push_event("reconnect")
            elif line.startswith("cmd "):
                self.stringcmd(line[4:])

    def _damage(self, r):
        armor, blood = r.byte(), r.byte()
        src = r.vec()
        self.s.damage_from = src
        self.s.damage_time = self.s.time
        self.s.push_event("damage", (armor, blood, src))

    def _serverinfo(self, r):
        s = self.s
        s.protocol = r.long()
        if s.protocol not in (PROTOCOL_NETQUAKE, PROTOCOL_FITZQUAKE, PROTOCOL_RMQ):
            raise BadMessage(f"Protokoll {s.protocol} nicht unterstützt")
        s.protocolflags = r.long() if s.protocol == PROTOCOL_RMQ else 0
        r.flags = s.protocolflags
        s.maxclients = r.byte()
        s.gametype = r.byte()
        s.levelname = r.string()
        s.models = [""]
        while (m := r.string()):
            s.models.append(m)
        s.sounds = [""]
        while (snd := r.string()):
            s.sounds.append(snd)
        s.mapname = s.models[1].rsplit("/", 1)[-1].rsplit(".", 1)[0] if len(s.models) > 1 else ""
        s.entities.clear()
        s.scores = [Score() for _ in range(s.maxclients)]
        s.intermission = 0
        s.monsters_killed = s.secrets_found = 0
        s.new_map = True
        s.push_event("serverinfo", s.mapname)

    def _setangle(self, r):
        self.s.viewangles = [r.angle(), r.angle(), r.angle()]

    def _setview(self, r):
        self.s.viewentity = r.short()

    def _lightstyle(self, r):
        r.byte()
        r.string()

    def _sound(self, r):
        mask = r.byte()
        if mask & SND_VOLUME:
            r.byte()
        if mask & SND_ATTENUATION:
            r.byte()
        if mask & SND_LARGEENTITY:
            ent = r.ushort()
            r.byte()
        else:
            ent = r.ushort() >> 3
        snd = r.ushort() if mask & SND_LARGESOUND else r.byte()
        pos = r.vec()
        name = self.s.sounds[snd] if snd < len(self.s.sounds) else ""
        self.s.push_event("sound", (ent, name, pos))

    def _stopsound(self, r):
        r.short()

    def _updatename(self, r):
        i = r.byte()
        name = r.string()
        if i < len(self.s.scores):
            self.s.scores[i].name = "".join(chr(ord(c) & 127) for c in name)

    def _updatefrags(self, r):
        i = r.byte()
        frags = r.short()
        if i < len(self.s.scores):
            old = self.s.scores[i].frags
            self.s.scores[i].frags = frags
            if i == self.s.my_slot and frags > old:
                self.s.push_event("frag", frags)

    def _updatecolors(self, r):
        i = r.byte()
        c = r.byte()
        if i < len(self.s.scores):
            self.s.scores[i].colors = c

    def _particle(self, r):
        r.vec()
        r.char(); r.char(); r.char()
        r.byte(); r.byte()

    def _entity(self, num) -> Entity:
        e = self.s.entities.get(num)
        if e is None:
            e = self.s.entities[num] = Entity(num)
        return e

    def _baseline_data(self, r, version) -> Baseline:
        bits = r.byte() if version == 2 else 0
        b = Baseline()
        b.modelindex = r.ushort() if bits & B_LARGEMODEL else r.byte()
        b.frame = r.ushort() if bits & B_LARGEFRAME else r.byte()
        b.colormap = r.byte()
        b.skin = r.byte()
        o, a = [], []
        for _ in range(3):
            o.append(r.coord())
            a.append(r.angle())
        b.origin, b.angles = tuple(o), tuple(a)
        if bits & B_ALPHA:
            r.byte()
        if bits & B_SCALE:
            r.byte()
        return b

    def _spawnbaseline(self, r, version=1):
        num = r.short()
        e = self._entity(num)
        e.baseline = self._baseline_data(r, version)
        e.origin = e.prev_origin = e.baseline.origin
        e.modelindex = e.baseline.modelindex
        e.frame = e.baseline.frame

    def _spawnbaseline2(self, r):
        self._spawnbaseline(r, 2)

    def _spawnstatic(self, r, version=1):
        self._baseline_data(r, version)

    def _spawnstatic2(self, r):
        self._spawnstatic(r, 2)

    def _temp_entity(self, r):
        t = r.byte()
        if t in TE_COORDS_ONLY:
            pos = r.vec()
            if t == 3:
                self.s.push_event("explosion", pos)
        elif t in TE_BEAMS:
            r.short()
            r.vec()
            r.vec()
        elif t == TE_EXPLOSION2:
            self.s.push_event("explosion", r.vec())
            r.byte(); r.byte()
        else:
            raise BadMessage(f"unbekanntes temp entity {t}")

    def _setpause(self, r):
        self.s.paused = bool(r.byte())

    def _signonnum(self, r):
        self.s.signon = r.byte()
        self._signon_reply()

    def _killedmonster(self, r):
        self.s.monsters_killed += 1
        self.s.push_event("killedmonster")

    def _foundsecret(self, r):
        self.s.secrets_found += 1
        self.s.push_event("foundsecret")

    def _updatestat(self, r):
        i = r.byte()
        v = r.long()
        self.s.stats[i] = v
        if i == STAT_TOTALMONSTERS:
            self.s.monsters_total = v
        elif i == STAT_TOTALSECRETS:
            self.s.secrets_total = v
        elif i == STAT_MONSTERS:
            self.s.monsters_killed = v
        elif i == STAT_SECRETS:
            self.s.secrets_found = v

    def _staticsound(self, r, version=1):
        r.vec()
        r.ushort() if version == 2 else r.byte()
        r.byte(); r.byte()

    def _staticsound2(self, r):
        self._staticsound(r, 2)

    def _cdtrack(self, r):
        r.byte(); r.byte()

    def _intermission(self, r):
        self.s.intermission = 1
        self.s.push_event("intermission")

    def _finale(self, r):
        self.s.intermission = 2
        self.s.push_event("finale", r.string())

    def _cutscene(self, r):
        self.s.intermission = 3
        r.string()

    def _sellscreen(self, r):
        pass

    def _skybox(self, r):
        r.string()

    def _fog(self, r):
        r.byte(); r.byte(); r.byte(); r.byte(); r.short()

    def _achievement(self, r):
        r.string()

    def _localsound(self, r):
        mask = r.byte()
        r.ushort() if mask & SND_LARGESOUND else r.byte()

    def _clientdata(self, r):
        me = self.s.me
        bits = r.ushort()
        if bits & SU_EXTEND1:
            bits |= r.byte() << 16
        if bits & SU_EXTEND2:
            bits |= r.byte() << 24
        me.viewheight = r.char() if bits & SU_VIEWHEIGHT else 22
        if bits & SU_IDEALPITCH:
            r.char()
        vel = [0.0, 0.0, 0.0]
        for i in range(3):
            if bits & (SU_PUNCH1 << i):
                r.char()
            if bits & (SU_VELOCITY1 << i):
                vel[i] = r.char() * 16.0
        me.velocity = tuple(vel)
        me.items = r.long() & 0xFFFFFFFF
        me.onground = bool(bits & SU_ONGROUND)
        me.inwater = bool(bits & SU_INWATER)
        if bits & SU_WEAPONFRAME:
            r.byte()
        armor = r.byte() if bits & SU_ARMOR else 0
        weapon = r.byte() if bits & SU_WEAPON else 0
        old_health = me.health
        me.health = r.short()
        ammo = r.byte()
        shells, nails, rockets, cells = r.byte(), r.byte(), r.byte(), r.byte()
        me.active_weapon = r.byte()
        if bits & SU_WEAPON2:
            weapon |= r.byte() << 8
        if bits & SU_ARMOR2:
            armor |= r.byte() << 8
        if bits & SU_AMMO2:
            ammo |= r.byte() << 8
        if bits & SU_SHELLS2:
            shells |= r.byte() << 8
        if bits & SU_NAILS2:
            nails |= r.byte() << 8
        if bits & SU_ROCKETS2:
            rockets |= r.byte() << 8
        if bits & SU_CELLS2:
            cells |= r.byte() << 8
        if bits & SU_WEAPONFRAME2:
            r.byte()
        if bits & SU_WEAPONALPHA:
            r.byte()
        me.armor, me.weapon_model, me.current_ammo = armor, weapon, ammo
        me.shells, me.nails, me.rockets, me.cells = shells, nails, rockets, cells
        if old_health > 0 >= me.health:
            self.s.push_event("died")

    def _update(self, r, bits):
        s = self.s
        if s.signon == 3:
            s.signon = 4
            s.push_event("spawned")
        if bits & U_MOREBITS:
            bits |= r.byte() << 8
        fitz = s.protocol in (PROTOCOL_FITZQUAKE, PROTOCOL_RMQ)
        if fitz:
            if bits & U_EXTEND1:
                bits |= r.byte() << 16
            if bits & U_EXTEND2:
                bits |= r.byte() << 24
        num = r.ushort() if bits & U_LONGENTITY else r.byte()
        e = self._entity(num)
        b = e.baseline
        modnum = r.byte() if bits & U_MODEL else b.modelindex
        frame = r.byte() if bits & U_FRAME else b.frame
        e.colormap = r.byte() if bits & U_COLORMAP else b.colormap
        e.skin = r.byte() if bits & U_SKIN else b.skin
        e.effects = r.byte() if bits & U_EFFECTS else b.effects
        o = list(b.origin)
        a = list(b.angles)
        if bits & U_ORIGIN1:
            o[0] = r.coord()
        if bits & U_ANGLE1:
            a[0] = r.angle()
        if bits & U_ORIGIN2:
            o[1] = r.coord()
        if bits & U_ANGLE2:
            a[1] = r.angle()
        if bits & U_ORIGIN3:
            o[2] = r.coord()
        if bits & U_ANGLE3:
            a[2] = r.angle()
        if fitz:
            if bits & U_ALPHA:
                r.byte()
            if bits & U_SCALE:
                r.byte()
            if bits & U_FRAME2:
                frame = (frame & 0xFF) | (r.byte() << 8)
            if bits & U_MODEL2:
                modnum = (modnum & 0xFF) | (r.byte() << 8)
            if bits & U_LERPFINISH:
                r.byte()
        elif bits & U_TRANS:  # Nehahra
            a_ = r.float()
            r.float()
            if a_ == 2:
                r.float()
        new_origin = tuple(o)
        if frame != e.frame or modnum != e.modelindex:
            e.frame_changed_at = s.time
        # velocity estimate from consecutive updates
        if e.msgtime > 0 and s.time > e.msgtime and s.time - e.msgtime < 0.3:
            dt = s.time - e.msgtime
            e.velocity = tuple((n - p) / dt for n, p in zip(new_origin, e.origin))
        elif e.msgtime < 0 or s.time - e.msgtime >= 0.3:
            e.velocity = (0.0, 0.0, 0.0)
        e.prev_origin = e.origin
        e.prev_msgtime = e.msgtime
        e.origin = new_origin
        e.angles = tuple(a)
        e.modelindex = modnum
        e.frame = frame
        e.msgtime = s.time

    HANDLERS = {
        1: _nop, 2: _disconnect, 3: _updatestat, 4: _version, 5: _setview,
        6: _sound, 7: _time, 8: _print, 9: _stufftext, 10: _setangle,
        11: _serverinfo, 12: _lightstyle, 13: _updatename, 14: _updatefrags,
        15: _clientdata, 16: _stopsound, 17: _updatecolors, 18: _particle,
        19: _damage, 20: _spawnstatic, 22: _spawnbaseline, 23: _temp_entity,
        24: _setpause, 25: _signonnum, 26: _centerprint, 27: _killedmonster,
        28: _foundsecret, 29: _staticsound, 30: _intermission, 31: _finale,
        32: _cdtrack, 33: _sellscreen, 34: _cutscene, 37: _skybox, 41: _fog,
        42: _spawnbaseline2, 43: _spawnstatic2, 44: _staticsound2,
        52: _achievement, 56: _localsound,
    }


def build_move(state: GameState, angles, forward: float, side: float, up: float,
               attack: bool, jump: bool, impulse: int = 0) -> bytes:
    """clc_move, see CL_SendMove."""
    out = bytearray([CLC_MOVE])
    out += struct.pack("<f", state.time)
    for a in angles:
        if state.protocol == PROTOCOL_NETQUAKE:
            out += struct.pack("<B", int(round(a * 256.0 / 360.0)) & 255)
        elif state.protocolflags & PRFL_FLOATANGLE:
            out += struct.pack("<f", a)
        else:
            out += struct.pack("<H", int(round(a * 65536.0 / 360.0)) & 65535)
    clamp = lambda v: max(-32768, min(32767, int(v)))
    out += struct.pack("<hhh", clamp(forward), clamp(side), clamp(up))
    out += bytes([(1 if attack else 0) | (2 if jump else 0), impulse & 255])
    return bytes(out)
