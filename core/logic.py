from numba import njit, prange

import numpy as np
from core.imath import angles_to_vector


@njit(parallel=True, fastmath=True)
def render_black_hole(cam_pos, rays_v, rs, dt, max_steps):
    num_rays = len(rays_v)
    # Теперь массив (N, 3) для хранения RGB цветов
    pixels = np.zeros((num_rays, 3), dtype=np.float32)

    for i in prange(num_rays):
        p = cam_pos.copy()
        v = rays_v[i].copy()

        for step in range(max_steps):
            r2 = p[0] ** 2 + p[1] ** 2 + p[2] ** 2
            r = np.sqrt(r2)

            if r < rs * 1.005:
                break  # Черный цвет (0,0,0) уже в массиве

            if r > 100.0:
                # Фон: небольшое свечение "далеких звезд"
                pixels[i] = np.array([0.05, 0.05, 0.1], dtype=np.float32)
                break

            # Физика движения
            v2 = v[0] ** 2 + v[1] ** 2 + v[2] ** 2
            dot_xv = p[0] * v[0] + p[1] * v[1] + p[2] * v[2]
            newton = -rs / (2.0 * r ** 3)
            einstein_coeff = 1.5 * rs / r2

            for d in range(3):
                acc = newton * p[d] - einstein_coeff * (p[d] * (v2 / r2) - 2.0 * v[d] * (dot_xv / r2))
                v[d] += acc * dt
                p[d] += v[d] * dt

            # ПРОВЕРКА ДИСКА С ЭФФЕКТОМ ДОПЛЕРА
            if (p[1] * (p[1] - v[1] * dt)) < 0:
                dist = np.sqrt(p[0] ** 2 + p[2] ** 2)
                if 3.0 * rs < dist < 10.0 * rs:
                    # 1. Скорость газа (кеплеровская)
                    v_orbital = np.sqrt(rs / (2.0 * dist))

                    # 2. Направление вращения (вектор тангенциальной скорости)
                    # Газ летит "нас" слева и "от нас" справа
                    v_gas = np.array([-p[2] / dist, 0.0, p[0] / dist], dtype=np.float32) * v_orbital

                    # 3. Доплер-фактор
                    # cos_theta = скалярное произведение луча и газа
                    # Так как c=1, beta = v_orbital
                    cos_theta = -(v[0] * v_gas[0] + v[2] * v_gas[2])
                    doppler = 1.0 / (np.sqrt(1.0 - v_orbital ** 2) * (1.0 - v_orbital * cos_theta))

                    # 4. Температурное смещение (упрощенный закон Вина/Планка)
                    # Базовый цвет диска - оранжевый (1.0, 0.5, 0.2)
                    base_color = np.array([1.0, 0.5, 0.2], dtype=np.float32)

                    # Интенсивность (закон 4-й степени доплера)
                    intensity = (1.5 / (dist / rs) ** 2) * (doppler ** 4)

                    # Сдвигаем цвет: doppler > 1 (синим), doppler < 1 (красным)
                    pixels[i, 0] = intensity * base_color[0] * (1.0 / doppler)  # Red
                    pixels[i, 1] = intensity * base_color[1]  # Green
                    pixels[i, 2] = intensity * base_color[2] * doppler  # Blue
                    break

    return pixels


def generate_frame_rays(width, height, fov_deg, rotation_phi_theta):
    # 1. Получаем базис камеры
    phi, theta = rotation_phi_theta
    forward = angles_to_vector(phi, theta)

    # Вектор "вправо" (горизонт)
    world_up = np.array([0, 1, 0])
    right = np.cross(world_up, forward)
    right /= np.linalg.norm(right)

    # Вектор "вверх" (вертикаль экрана)
    up = np.cross(forward, right)

    # 2. Рассчитываем масштаб экрана исходя из FOV
    aspect_ratio = width / height
    half_tan = np.tan(np.radians(fov_deg) / 2)

    # 3. Создаем сетку координат пикселей от -1 до 1
    x = np.linspace(-half_tan * aspect_ratio, half_tan * aspect_ratio, width)
    y = np.linspace(half_tan, -half_tan, height)  # Инвертируем Y для экрана

    # 4. Векторизованная магия NumPy
    # Создаем сетку смещений для всех пикселей сразу
    xx, yy = np.meshgrid(x, y)

    # Итоговый вектор для каждого пикселя: forward + x*right + y*up
    # На выходе получаем массив (height, width, 3)
    rays_v = (forward[None, None, :] +
              xx[:, :, None] * right[None, None, :] +
              yy[:, :, None] * up[None, None, :])

    # Нормализуем векторы (скорость света c=1)
    norms = np.linalg.norm(rays_v, axis=2, keepdims=True)
    rays_v /= norms

    return rays_v.reshape(-1, 3)  # Превращаем в плоский список для Numba
