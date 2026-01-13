import numpy as np


def vector_to_angles(v: np.array):
    x, y, z = v
    d_xz = np.sqrt(x ** 2 + z ** 2)
    return np.arctan2(x, z), np.arctan2(y, d_xz)


def angles_to_vector(phi: float, theta: float):
    x = np.cos(theta) * np.sin(phi)
    y = np.sin(theta)
    z = np.cos(theta) * np.cos(phi)
    return np.array([x, y, z])
