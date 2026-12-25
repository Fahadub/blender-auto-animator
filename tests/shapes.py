"""Simple bodies made of tubes and balls, as triangles: something to fit a skeleton to
without needing a model file. Blender axes: Z up, the body looks along +X."""
import numpy as np


def tube(a, b, r0, r1=None, sides=14, rings=6):
    """a closed tube from a to b -> (vertices, triangles)"""
    a, b = np.asarray(a, float), np.asarray(b, float); r1 = r0 if r1 is None else r1
    ax = (b - a) / np.linalg.norm(b - a); ref = np.array([0, 0, 1.0]) if abs(ax[2]) < 0.9 else np.array([1.0, 0, 0])
    e1 = np.cross(ax, ref); e1 /= np.linalg.norm(e1); e2 = np.cross(ax, e1)
    t = np.linspace(0, 2 * np.pi, sides, endpoint=False); V = []
    for k in range(rings + 1):
        u = k / rings; V.append(a + (b - a) * u + (r0 + (r1 - r0) * u) * (np.cos(t)[:, None] * e1 + np.sin(t)[:, None] * e2))
    V = np.concatenate(V + [a[None], b[None]]); F = []
    for k in range(rings):
        for i in range(sides):
            p, q = k * sides + i, k * sides + (i + 1) % sides
            F += [[p, q, p + sides], [q, q + sides, p + sides]]
    end = rings * sides; c0, c1 = len(V) - 2, len(V) - 1
    for i in range(sides):
        j = (i + 1) % sides; F += [[j, i, c0], [end + i, end + j, c1]]
    return V, np.array(F)


def ball(c, r, n=14):
    """an ellipsoid; r: one radius or three"""
    r = np.broadcast_to(np.asarray(r, float), 3); th = np.linspace(0, np.pi, n); ph = np.linspace(0, 2 * np.pi, 2 * n, endpoint=False)
    V = np.array([[np.sin(a) * np.cos(b), np.sin(a) * np.sin(b), np.cos(a)] for a in th for b in ph]) * r + np.asarray(c, float); m = len(ph); F = []
    for i in range(n - 1):
        for j in range(m):
            p, q = i * m + j, i * m + (j + 1) % m; F += [[p, p + m, q], [q, p + m, q + m]]
    return V, np.array(F)


def join(*parts):
    V, F, o = [], [], 0
    for v, f in parts: V.append(v); F.append(f + o); o += len(v)
    return np.concatenate(V).astype(np.float32), np.concatenate(F)


def person(arms=90.0, head=0.11):
    """arms: degrees from hanging (90: T-pose)"""
    a = np.radians(arms); parts = [tube([0, 0, 0.88], [0, 0, 1.45], 0.13, 0.16), tube([0, 0, 1.45], [0, 0, 1.56], 0.05), ball([0, 0, 1.56 + head], head)]
    for s in (1, -1):
        sh = np.array([0, s * 0.17, 1.40]); d = np.array([0, s * np.sin(a), -np.cos(a)])
        parts += [tube(sh, sh + d * 0.62, 0.05, 0.035), tube([0, s * 0.10, 0.92], [0, s * 0.12, 0.05], 0.075, 0.05), ball([0.05, s * 0.12, 0.04], [0.13, 0.05, 0.04])]
    return join(*parts)


def beast(length=1.0, leg=0.5):
    """four legs, a long body, a neck with a head in front (+X)"""
    parts = [tube([-length / 2, 0, leg + 0.15], [length / 2, 0, leg + 0.15], 0.17, 0.18), tube([length / 2, 0, leg + 0.2], [length / 2 + 0.2, 0, leg + 0.5], 0.09),
             ball([length / 2 + 0.3, 0, leg + 0.55], [0.17, 0.09, 0.09]), tube([-length / 2, 0, leg + 0.2], [-length / 2 - 0.3, 0, leg + 0.05], 0.035)]
    for x in (-1, 1):
        for y in (-1, 1): parts.append(tube([x * (length / 2 - 0.08), y * 0.11, leg + 0.1], [x * (length / 2 - 0.08), y * 0.11, 0.0], 0.05, 0.045))
    return join(*parts)


def toy():
    """a cartoon animal on two short legs, its head bigger than the rest"""
    parts = [ball([0, 0, 0.27], [0.16, 0.18, 0.20]), ball([0.02, 0, 0.72], [0.30, 0.33, 0.29])]
    for s in (1, -1): parts += [tube([0, s * 0.09, 0.15], [0.01, s * 0.09, 0.0], 0.065, 0.07), tube([0, s * 0.17, 0.38], [0.02, s * 0.28, 0.20], 0.05, 0.045)]
    return join(*parts)


def snake(length=2.0):
    return join(tube([-length / 2, 0, 0.06], [length / 2, 0, 0.06], 0.02, 0.06, rings=30), ball([length / 2, 0, 0.07], [0.10, 0.075, 0.06]))


def runner():
    """a person caught in the middle of a stride: one knee forward, the other foot high behind, bent elbows"""
    parts = [tube([0, 0, 0.90], [0.12, 0, 1.45], 0.13, 0.15), tube([0.12, 0, 1.45], [0.15, 0, 1.55], 0.05), ball([0.18, 0, 1.66], 0.11)]
    for hip, knee, ankle, toe in (([0, 0.10, 0.92], [0.34, 0.11, 0.62], [0.26, 0.11, 0.22], [0.46, 0.11, 0.20]), ([0, -0.10, 0.92], [-0.12, -0.11, 0.50], [-0.52, -0.11, 0.62], [-0.60, -0.11, 0.46])):
        parts += [tube(hip, knee, 0.08, 0.06), tube(knee, ankle, 0.06, 0.045), tube(ankle, toe, 0.045, 0.035)]
    for shoulder, elbow, hand in (([0.11, 0.18, 1.40], [-0.12, 0.26, 1.18], [0.10, 0.26, 1.02]), ([0.11, -0.18, 1.40], [0.26, -0.26, 1.16], [0.50, -0.20, 1.28])): parts += [tube(shoulder, elbow, 0.05, 0.045), tube(elbow, hand, 0.045, 0.04)]
    return join(*parts)


def fish(length=1.0):
    """higher than wide, a tall thin tail fin behind, the head in front"""
    V, F = ball([0, 0, 0.3], [length / 2, 0.07, 0.17]); V[:, 2] = 0.3 + (V[:, 2] - 0.3) * np.clip(0.55 + 0.9 * (V[:, 0] / length + 0.5), 0.2, 1.0)
    return join((V, F), tube([-length / 2 + 0.05, 0, 0.3], [-length / 2 - 0.10, 0, 0.3], 0.03, 0.02), ball([-length / 2 - 0.14, 0, 0.3], [0.07, 0.012, 0.17]))


def box(lo, hi):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float); V = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)]) * (hi - lo) + lo
    return V, np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])


def table():
    return join(box([-0.7, -0.4, 0.70], [0.7, 0.4, 0.76]), *(box([x - 0.03, y - 0.03, 0], [x + 0.03, y + 0.03, 0.72]) for x in (-0.64, 0.64) for y in (-0.34, 0.34)))


def chair():
    return join(box([-0.25, -0.25, 0.44], [0.25, 0.25, 0.50]), box([-0.25, -0.25, 0.48], [-0.19, 0.25, 1.0]), *(box([x - 0.03, y - 0.03, 0], [x + 0.03, y + 0.03, 0.46]) for x in (-0.22, 0.22) for y in (-0.22, 0.22)))


def turned(shape, degrees):
    """the same shape, turned about the vertical"""
    V, F = shape; a = np.radians(degrees); return (V @ np.array([[np.cos(a), np.sin(a), 0], [-np.sin(a), np.cos(a), 0], [0, 0, 1]])).astype(np.float32), F
