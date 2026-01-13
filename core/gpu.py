import taichi as ti


ti.init(arch=ti.vulkan)


@ti.data_oriented
class TaichiEngine:
    def __init__(self, width, height):
        self.width = width
        self.height = height
        self.pixels_field = ti.field(
            dtype=ti.u8, shape=(width, height, 3)
        )

    @ti.kernel
    def _render_kernel(self,
                       cam_x: ti.f32, cam_y: ti.f32, cam_z: ti.f32,
                       f_x: ti.f32, f_y: ti.f32, f_z: ti.f32,
                       r_x: ti.f32, r_y: ti.f32, r_z: ti.f32,
                       u_x: ti.f32, u_y: ti.f32, u_z: ti.f32,
                       rs: ti.f32, dt: ti.f32, max_steps: ti.i32):

        aspect_ratio = self.width / self.height

        for i, j in ti.ndrange(self.width, self.height):
            p = ti.Vector([cam_x, cam_y, cam_z])

            uv_x = ((i / self.width) - 0.5) * aspect_ratio
            uv_y = (j / self.height) - 0.5

            forward = ti.Vector([f_x, f_y, f_z])
            right = ti.Vector([r_x, r_y, r_z])
            up = ti.Vector([u_x, u_y, u_z])

            v = (forward + uv_x * right + uv_y * up).normalized()
            color = ti.Vector([0.0, 0.0, 0.0])

            d_inner2 = (rs * 2.5) ** 2
            d_outer2 = (rs * 5.5) ** 2

            # Используем локальный шаг, который будем менять
            curr_p = p
            curr_v = v

            for step in range(max_steps):
                r2 = curr_p.dot(curr_p)
                r = ti.sqrt(r2)

                # --- АДАПТИВНЫЙ ШАГ ---
                # Если мы далеко, увеличиваем шаг, чтобы долететь до цели.
                # Если близко к rs, уменьшаем шаг для точности.
                h = dt * ti.max(0.2, ti.min(r * 0.5, 5.0))

                if r < rs * 1.001:  # Событие горизонта
                    break

                if r2 > 1000000.0:  # Звезды
                    star_noise = ti.sin(curr_v.x * 120.0) * ti.sin(curr_v.y * 120.0) * ti.sin(curr_v.z * 120.0)
                    if star_noise > 0.998:
                        color += ti.Vector([1.0, 1.0, 1.0])
                    else:
                        color += ti.Vector([0.0, 0.0, 0.01])
                    break

                # --- ФИЗИКА (ИНТЕГРАТОР) ---
                # Гравитационное ускорение
                accel = -1.5 * rs * curr_p * (1.0 / (r2 * r2))

                # Обновляем позицию и скорость
                next_v = curr_v + accel * h
                next_p = curr_p + next_v * h

                # --- ПРОВЕРКА ДИСКА ---
                # Проверяем пересечение плоскости Y=0
                if (curr_p.y > 0 >= next_p.y) or (curr_p.y < 0 <= next_p.y):
                    # Точка пересечения через интерполяцию
                    t = curr_p.y / (curr_p.y - next_p.y)
                    ip = curr_p + t * (next_v * h)
                    dist2 = ip.dot(ip)

                    if d_inner2 < dist2 < d_outer2:
                        r_dist = ti.sqrt(dist2)
                        base_bright = ti.exp(-(r_dist - rs * 3.5) ** 2 / (rs * 1.5))

                        # Эффект Доплера
                        v_gas = ti.Vector([-ip.z, 0.0, ip.x]).normalized()
                        doppler = next_v.dot(v_gas)

                        # Добавляем свечение диска
                        color += ti.Vector([
                            base_bright * (1.0 - doppler * 0.7),
                            base_bright * 0.5,
                            base_bright * (0.3 + doppler * 0.9)
                        ])

                curr_p = next_p
                curr_v = next_v

            # Итоговая покраска
            final_rgb = ti.math.clamp(color, 0.0, 1.0) * 255.0
            self.pixels_field[i, j, 0] = ti.cast(final_rgb.x, ti.u8)
            self.pixels_field[i, j, 1] = ti.cast(final_rgb.y, ti.u8)
            self.pixels_field[i, j, 2] = ti.cast(final_rgb.z, ti.u8)

    def render(self, cam_pos, fwd, rgt, up, rs, dt, max_steps):
        self._render_kernel(
            float(cam_pos[0]), float(cam_pos[1]), float(cam_pos[2]),
            float(fwd[0]), float(fwd[1]), float(fwd[2]),
            float(rgt[0]), float(rgt[1]), float(rgt[2]),
            float(up[0]), float(up[1]), float(up[2]),
            float(rs), float(dt), int(max_steps)
        )
        return self.pixels_field.to_numpy()
