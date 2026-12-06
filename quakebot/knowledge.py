"""What things in Quake are: model names -> categories, item values,
weapon properties. Shared by the reflex layer and the LLM prompt."""
from __future__ import annotations

from .state import (IT_GRENADE_LAUNCHER, IT_LIGHTNING, IT_NAILGUN, IT_ROCKET_LAUNCHER,
                    IT_SHOTGUN, IT_SUPER_NAILGUN, IT_SUPER_SHOTGUN, IT_AXE)

MONSTERS = {
    "progs/soldier.mdl": ("Grunt", 30), "progs/dog.mdl": ("Rottweiler", 25),
    "progs/ogre.mdl": ("Ogre", 200), "progs/knight.mdl": ("Knight", 75),
    "progs/hknight.mdl": ("Death Knight", 250), "progs/demon.mdl": ("Fiend", 300),
    "progs/shambler.mdl": ("Shambler", 600), "progs/wizard.mdl": ("Scrag", 80),
    "progs/zombie.mdl": ("Zombie", 60), "progs/fish.mdl": ("Rotfish", 25),
    "progs/enforcer.mdl": ("Enforcer", 80), "progs/shalrath.mdl": ("Vore", 400),
    "progs/tarbaby.mdl": ("Spawn", 80), "progs/boss.mdl": ("Chthon", 3000),
    "progs/oldone.mdl": ("Shub-Niggurath", 40000),
}

# name, kind, base value for the goal scorer
ITEMS = {
    "progs/g_shot.mdl": ("Super-Shotgun", "weapon", 40),
    "progs/g_nail.mdl": ("Nailgun", "weapon", 40),
    "progs/g_nail2.mdl": ("Super-Nailgun", "weapon", 60),
    "progs/g_rock.mdl": ("Granatwerfer", "weapon", 60),
    "progs/g_rock2.mdl": ("Raketenwerfer", "weapon", 90),
    "progs/g_light.mdl": ("Thunderbolt", "weapon", 80),
    "progs/armor.mdl": ("Rüstung", "armor", 50),
    "maps/b_bh10.bsp": ("Health 15", "health", 15),
    "maps/b_bh25.bsp": ("Health 25", "health", 25),
    "maps/b_bh100.bsp": ("Megahealth", "health", 70),
    "maps/b_shell0.bsp": ("Shells", "ammo", 10), "maps/b_shell1.bsp": ("Shells", "ammo", 15),
    "maps/b_nail0.bsp": ("Nägel", "ammo", 10), "maps/b_nail1.bsp": ("Nägel", "ammo", 15),
    "maps/b_rock0.bsp": ("Raketen", "ammo", 15), "maps/b_rock1.bsp": ("Raketen", "ammo", 20),
    "maps/b_batt0.bsp": ("Zellen", "ammo", 10), "maps/b_batt1.bsp": ("Zellen", "ammo", 15),
    "progs/quaddama.mdl": ("Quad Damage", "powerup", 120),
    "progs/invulner.mdl": ("Pentagram", "powerup", 120),
    "progs/invisibl.mdl": ("Ring of Shadows", "powerup", 60),
    "progs/suit.mdl": ("Biosuit", "powerup", 20),
    "progs/backpack.mdl": ("Rucksack", "ammo", 30),
    "progs/w_s_key.mdl": ("Silberschlüssel", "key", 100), "progs/m_s_key.mdl": ("Silberschlüssel", "key", 100),
    "progs/b_s_key.mdl": ("Silberschlüssel", "key", 100), "progs/w_g_key.mdl": ("Goldschlüssel", "key", 100),
    "progs/m_g_key.mdl": ("Goldschlüssel", "key", 100), "progs/b_g_key.mdl": ("Goldschlüssel", "key", 100),
}

PROJECTILES = {"progs/missile.mdl", "progs/grenade.mdl", "progs/lavaball.mdl", "progs/k_spike.mdl",
               "progs/w_spike.mdl", "progs/v_spike.mdl", "progs/laser.mdl"}

# weapon bit, impulse, ammo attr, projectile speed (0 = hitscan), ideal range, name
WEAPONS = [
    (IT_LIGHTNING, 8, "cells", 0, (0, 600), "Thunderbolt"),
    (IT_ROCKET_LAUNCHER, 7, "rockets", 1000, (128, 1200), "Raketenwerfer"),
    (IT_SUPER_NAILGUN, 5, "nails", 1000, (0, 800), "Super-Nailgun"),
    (IT_GRENADE_LAUNCHER, 6, "rockets", 600, (128, 500), "Granatwerfer"),
    (IT_SUPER_SHOTGUN, 3, "shells", 0, (0, 400), "Super-Shotgun"),
    (IT_NAILGUN, 4, "nails", 1000, (0, 700), "Nailgun"),
    (IT_SHOTGUN, 2, "shells", 0, (0, 1000), "Shotgun"),
    (IT_AXE, 1, None, 0, (0, 64), "Axt"),
]
WEAPON_BY_BIT = {w[0]: w for w in WEAPONS}


def classify(model: str) -> str:
    if model in MONSTERS:
        return "monster"
    if model == "progs/player.mdl":
        return "player"
    if model in ITEMS:
        return "item"
    if model in PROJECTILES:
        return "projectile"
    return "other"


def best_weapon(me, distance: float, underwater: bool = False):
    """Pick the best weapon we own and have ammo for at this distance."""
    for bit, impulse, ammo_attr, speed, (lo, hi), name in WEAPONS:
        if not me.items & bit:
            continue
        if ammo_attr and getattr(me, ammo_attr) <= 0:
            continue
        if bit == IT_LIGHTNING and underwater:
            continue  # discharge would kill us
        if bit in (IT_ROCKET_LAUNCHER, IT_GRENADE_LAUNCHER) and distance < lo:
            continue  # splash damage on ourselves
        if distance > hi * 1.5 and bit != IT_AXE:
            continue
        return WEAPON_BY_BIT[bit]
    return WEAPON_BY_BIT[IT_SHOTGUN] if me.items & IT_SHOTGUN and me.shells else WEAPON_BY_BIT[IT_AXE]


def item_need(kind: str, name: str, me) -> float:
    """How much the bot currently wants an item (0..2 multiplier)."""
    if kind == "health":
        if me.health >= 100 and name != "Megahealth":
            return 0.0
        return 2.0 if me.health < 50 else 1.0
    if kind == "armor":
        return 1.5 if me.armor < 50 else (0.5 if me.armor < 150 else 0.1)
    if kind == "ammo":
        return 1.0 if (me.shells + me.nails + me.rockets + me.cells) < 80 else 0.4
    if kind == "weapon":
        return 1.0
    return 1.0
