"""Auto Animator - repairs asked for by the owner of a model (pure numpy, no bpy).

Normally the add-on never removes anything from a model. The one repair here is done
only on request: a window whose glass came out of the generator as a few white shards
hanging in the frame. The shards are taken out and one clean pane is fitted to the frame.
"""
import numpy as np


def _plane(P, rounds=3, keep=0.02):
    """plane through points, ignoring the few that lie far from it -> (centre, normal, inliers)"""
    ok = np.ones(len(P), bool)
    for _ in range(rounds):
        c = P[ok].mean(0)
        n = np.linalg.svd(P[ok] - c, full_matrices=False)[2][2]
        ok = np.abs((P - c) @ n) < keep
    return c, n, ok


def find_broken_glass(V, F, C, cell=None):
    """V (n,3) vertices, F (m,3) faces, C (n,3) vertex colours 0..1.
    -> None, or dict(shard_faces (m,) bool, verts (k,3), faces (j,3), normal (3,), info)"""
    V = np.asarray(V, np.float32)
    size = float(np.linalg.norm(V.max(0) - V.min(0)))
    mx = C.max(1); mn = C.min(1)
    cand = (mx > 0.6) & ((mx - mn) < 0.25 * np.maximum(mx, 1e-6))        # light and nearly grey: glass shards
    if cand.sum() < 500: return None
    c, n, ok = _plane(V[cand].astype(np.float64), keep=0.012 * size)
    shard = np.zeros(len(V), bool); shard[np.nonzero(cand)[0][ok]] = True
    if shard.sum() < 500: return None
    if n[2] < 0: n = -n
    e1 = np.cross(n, [0, 0, 1.0]); e1 /= max(np.linalg.norm(e1), 1e-9)
    e2 = np.cross(n, e1)
    d = (V.astype(np.float64) - c) @ n
    slab = np.abs(d) < 0.014 * size
    uv = np.stack([(V[slab] - c) @ e1, (V[slab] - c) @ e2], 1)
    sh = shard[slab]
    su = uv[sh]
    # the frame must be near the shards: look only a little beyond them
    pad = 0.6 * max(np.ptp(su[:, 0]), np.ptp(su[:, 1]))
    lo = su.min(0) - pad; hi = su.max(0) + pad
    cell = cell or 0.004 * size
    inb = ((uv >= lo) & (uv < hi)).all(1)
    ij = np.floor((uv[inb] - lo) / cell).astype(int)
    shape = tuple(np.ceil((hi - lo) / cell).astype(int) + 1)
    frame = np.zeros(shape, bool)
    fr = ~sh[inb]
    frame[ij[fr, 0], ij[fr, 1]] = True
    # the opening: everything that can be reached from the shards without crossing the frame
    seed = np.zeros(shape, bool)
    sij = ij[sh[inb]]
    seed[sij[:, 0], sij[:, 1]] = True
    seed &= ~frame
    hole = seed.copy()
    for _ in range(shape[0] + shape[1]):
        grow = hole.copy()
        grow[1:] |= hole[:-1]; grow[:-1] |= hole[1:]; grow[:, 1:] |= hole[:, :-1]; grow[:, :-1] |= hole[:, 1:]
        grow &= ~frame
        if (grow == hole).all(): break
        hole = grow
    if hole[0].any() or hole[-1].any() or hole[:, 0].any() or hole[:, -1].any():
        return dict(error="the frame around the glass is not closed", hole=hole, frame=frame)
    ii, jj = np.nonzero(hole)
    ctr = np.array([ii.mean(), jj.mean()])
    # outline of the opening as seen from its middle, pushed a little under the frame
    k = 120
    ang = np.linspace(0, 2 * np.pi, k, endpoint=False)
    rmax = int(np.hypot(*shape))
    rad = np.zeros(k)
    steps = np.arange(0, rmax, 0.5)
    for a in range(k):
        x = np.clip((ctr[0] + steps * np.cos(ang[a])).astype(int), 0, shape[0] - 1)
        y = np.clip((ctr[1] + steps * np.sin(ang[a])).astype(int), 0, shape[1] - 1)
        out = ~hole[x, y]
        rad[a] = steps[int(out.argmax())] if out.any() else steps[-1]
    med = np.array([np.median(rad[np.arange(a - 2, a + 3) % k]) for a in range(k)])
    rad = (np.minimum(rad, med * 1.08) + 1.5) * cell
    cu = lo + (ctr + 0.5) * cell
    ring = np.stack([cu[0] + rad * np.cos(ang), cu[1] + rad * np.sin(ang)], 1)
    # the pane sits in the middle of the shards' thickness
    mid = float(np.median(d[shard]))
    P3 = (c + mid * n)[None] + ring[:, :1] * e1[None] + ring[:, 1:] * e2[None]
    centre = c + mid * n + cu[0] * e1 + cu[1] * e2
    verts = np.concatenate([centre[None], P3]).astype(np.float32)
    faces = np.array([[0, 1 + a, 1 + (a + 1) % k] for a in range(k)], np.int32)
    shard_faces = shard[F].all(1)
    return dict(shard_faces=shard_faces, shard=shard, verts=verts, faces=faces, normal=n.astype(np.float32),
                info=dict(shard_verts=int(shard.sum()), shard_faces=int(shard_faces.sum()),
                          opening=[float(np.ptp(ring[:, 0])), float(np.ptp(ring[:, 1]))]),
                hole=hole, frame=frame)


def drop_faces(g, gone):
    """model dict from aa_glb.read_glb without the faces marked in `gone` (and without the
    vertices only they used)"""
    F = g["F"][~gone]
    used = np.zeros(len(g["V"]), bool); used[F.reshape(-1)] = True
    remap = np.cumsum(used) - 1
    out = dict(g)
    for k in ("V", "N", "UV", "C", "M", "tint"):
        if k in g and g[k] is not None: out[k] = g[k][used]
    out["F"] = remap[F]
    return out
