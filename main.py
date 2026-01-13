import numpy as np
import pygame as pg

from core.event import UserEvent
from core.gpu import TaichiEngine
from core.logic import (
    generate_frame_rays,
    render_black_hole as cpu_render
)
from settings import base
from core.handlers import handler


def main():

    pg.init()
    pg.font.init()
    pg.mouse.set_visible(False)
    pg.event.set_grab(True)

    clock = pg.time.Clock()
    window = pg.display.set_mode(base.SCREEN, base.MODE)
    gpu_engine = TaichiEngine(960, 540)
    font = pg.font.SysFont("Arial", 30)
    user_event = UserEvent()

    while base.RUN:
        for event in [*pg.event.get(), user_event]:
            handler.call(event)

        clock.tick(base.FPS)
        fps = str(int(clock.get_fps()))

        if base.GPU:
            rgb_array = gpu_engine.render(
                base.CAMERA.position,
                *base.CAMERA.vector,
                rs=2.0, dt=0.3, max_steps=256
            )
        else:
            rays = generate_frame_rays(
                *base.SCREEN,
                base.CAMERA.fov,
                base.CAMERA.rotation
            )
            pixels = cpu_render(base.CAMERA.position, rays, 2.0, 0.2, 500)
            rgb_data = np.clip(pixels * 255, 0, 255).astype(np.uint8)
            rgb_array = rgb_data.reshape((*base.SCREEN[::-1], 3)).transpose(1, 0, 2)

        surface = pg.surfarray.make_surface(rgb_array)
        window.blit(pg.transform.scale(surface, base.SCREEN), (0, 0))

        fps_text = font.render(f"FPS: {fps}", True, (0, 255, 0))
        window.blit(fps_text, (10, 10))

        pg.display.flip()


if __name__ == '__main__':
    main()
