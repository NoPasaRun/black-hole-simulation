from typing import Tuple, List, Any

import numpy as np
import pygame as pg
from pydantic_settings import BaseSettings
from pydantic import BaseModel


class CameraModel(BaseModel):
    rotation: List[float] = [0, 0]
    position: Any = np.array([0, 0, 0], dtype=np.float64)
    speed: float = 0.5
    sens: float = 0.005
    fov: float = 60

    @property
    def vector(self):
        yaw, pitch = self.rotation

        f_x = np.cos(pitch) * np.sin(yaw)
        f_y = np.sin(pitch)
        f_z = np.cos(pitch) * np.cos(yaw)

        forward = np.array([f_x, f_y, f_z])
        right = np.array([np.cos(yaw), 0, -np.sin(yaw)])
        up = np.cross(right, forward)

        return forward, right, up


class Settings(BaseSettings):
    FPS: int = 140
    SCREEN: Tuple[int, int] = (1920, 1080)
    GPU: bool = True
    RUN: bool = True
    CAMERA: CameraModel = CameraModel()
    # pg.FULLSCREEN | pg.WINDOWMINIMIZED
    MODE: int = pg.FULLSCREEN


base = Settings()
