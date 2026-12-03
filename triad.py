import numpy as np 
from quaternion import dcm_to_q


def triad_frame(v1, v2):
    t1 = v1 / np.linalg.norm(v1)
    c = np.cross(v1, v2)
    t2 = c / np.linalg.norm(c)
    t3 = np.cross(t1, t2)
    return np.column_stack((t1, t2, t3))


def triad(b1, b2, r1, r2):
    M_body = triad_frame(b1, b2)
    M_world = triad_frame(r1, r2)
    R = M_world @ M_body.T
    return dcm_to_q(R)
