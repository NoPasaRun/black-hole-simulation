import sys
from typing import Set

import numpy as np
import pygame as pg
from core.event import EventHandler, UserEvent
from core.imath import angles_to_vector
from settings import base

handler = EventHandler()


@handler.set(pg.QUIT)
def exit_handler(*_):
    base.RUN = False
    sys.exit(0)


@handler.set(pg.MOUSEMOTION)
def cursor_handler(event):
    pos, next_pos = event.pos, None

    if pos[0] <= 0:
        next_pos = (base.SCREEN[0] - 2, pos[1])
    elif pos[0] >= base.SCREEN[0] - 1:
        next_pos = (1, pos[1])

    if next_pos is not None:
        pg.mouse.set_pos(next_pos)


@handler.set(pg.MOUSEMOTION)
def motion_handler(event):
    dx, dy = event.rel

    base.CAMERA.rotation[0] += dx * base.CAMERA.sens
    base.CAMERA.rotation[1] -= dy * base.CAMERA.sens

    base.CAMERA.rotation[1] = np.clip(
        base.CAMERA.rotation[1],
        -np.pi / 2 + 0.1,
        np.pi / 2 - 0.1
    )


def forward(n: bool = False):
    return int(-1 if n else 1) * angles_to_vector(*base.CAMERA.rotation)


def right(n: bool = False):
    return int(-1 if n else 1) * np.cross(
        np.array([0, 1, 0]),
        angles_to_vector(*base.CAMERA.rotation)
    )


def up(n: bool = False):
    return np.array([0, -1 if n else 1, 0])


DIRECTIONS = {
    pg.K_w: forward,
    pg.K_s: lambda: forward(True),
    pg.K_d: right,
    pg.K_a: lambda: right(True),
    pg.K_SPACE: up,
    pg.K_LSHIFT: lambda: up(True),
}


ACTIVE_KEYS: Set[int] = set()


@handler.set(pg.KEYDOWN)
def move_handler(event):
    if event.key in DIRECTIONS:
        ACTIVE_KEYS.add(event.key)


@handler.set(pg.KEYUP)
def release_handler(event):
    if event.key in ACTIVE_KEYS:
        ACTIVE_KEYS.remove(event.key)


@handler.set(UserEvent.type)
def update_handler(*_):
    for key in ACTIVE_KEYS:
        direction = DIRECTIONS[key]
        base.CAMERA.position += direction() * base.CAMERA.speed
