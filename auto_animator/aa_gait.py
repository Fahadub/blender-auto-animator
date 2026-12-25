"""Auto Animator - how feet travel when a body walks, runs, trots or gallops (pure Python, no bpy).

A clip plays on the spot, so the floor runs backwards under the body. A foot that carries
weight moves back with the floor, always at the same speed: it neither slides nor skates.
Then it is lifted, swings forward and comes down with the speed of the floor again. All
lengths here are shares of the stride: the way the body makes in one whole cycle.
"""
import math


def curve(keys):
    """A smooth line through (phase 0..1, value) that closes to a loop and never overshoots its keys"""
    x = [k[0] for k in keys]; y = [k[1] for k in keys]; n = len(x)
    h = [(x[(i + 1) % n] - x[i]) % 1.0 or 1.0 for i in range(n)]; d = [(y[(i + 1) % n] - y[i]) / h[i] for i in range(n)]; m = []
    for i in range(n):
        a, b, ha, hb = d[i - 1], d[i], h[i - 1], h[i]
        m.append(0.0 if a * b <= 0 else 3 * (ha + hb) / ((2 * hb + ha) / a + (hb + 2 * ha) / b))
    def at(p):
        p %= 1.0
        for i in range(n):
            u = (p - x[i]) % 1.0
            if u <= h[i] + 1e-12:
                t = u / h[i]; j = (i + 1) % n
                return (2 * t ** 3 - 3 * t ** 2 + 1) * y[i] + (t ** 3 - 2 * t ** 2 + t) * h[i] * m[i] + (3 * t ** 2 - 2 * t ** 3) * y[j] + (t ** 3 - t ** 2) * h[i] * m[j]
        return y[0]
    return at


class Gait:
    """duty: share of the cycle a foot is on the floor; lift: how high it swings (share of the leg);
    pitch: turn of the foot over the cycle (degrees, > 0: toes up); reach: stride / length of the leg;
    ahead: how far in front of the hip the foot comes down, as a share of its way on the floor"""

    def __init__(self, duty, reach, lift, pitch, ahead=0.42, peak=0.42):
        self.duty, self.reach, self.ahead = duty, reach, ahead; sw = 1.0 - duty
        self.lift = curve([(0.0, 0.0), (0.5 * duty, 0.0), (duty, 0.0), (duty + peak * sw, lift)]); self.pitch = curve([(p if p <= 1 else p - 1, v) for p, v in pitch(duty)])

    def foot(self, p):
        """-> (way forward as a share of the stride, height as a share of the leg, pitch, on the floor?); p = 0: it comes down"""
        p %= 1.0; D = self.duty; front = D * self.ahead; back = front - D
        if p <= D: return front - p, 0.0, self.pitch(p), True
        u = (p - D) / (1 - D); v = -(1 - D)                    # leaves and meets the floor with the floor's own speed
        x = (2 * u ** 3 - 3 * u ** 2 + 1) * back + (u ** 3 - 2 * u ** 2 + u) * v + (3 * u ** 2 - 2 * u ** 3) * front + (u ** 3 - u ** 2) * v
        return x, self.lift(p), self.pitch(p), False


def _walk(D): return [(0.0, 17.0), (0.08, 0.0), (0.32, 0.0), (D - 0.12, -11.0), (D, -36.0), (D + 0.07, -42.0), (D + 0.20, -16.0), (0.93, 14.0)]
def _run(D): return [(0.0, 5.0), (0.06, 0.0), (0.16, 0.0), (D, -40.0), (D + 0.16, -72.0), (D + 0.34, -42.0), (0.90, 4.0)]
def _paw(D): return [(0.0, 6.0), (0.08, 0.0), (D - 0.18, 0.0), (D, -26.0), (D + 0.14, -44.0), (0.90, 2.0)]
def _flat(D): return [(0.0, 0.0), (0.5 * D, 0.0), (D, -8.0), (D + 0.4 * (1 - D), -12.0)]


PERSON = {"Walk": Gait(0.62, 1.36, 0.075, _walk, ahead=0.41, peak=0.30), "Run": Gait(0.36, 2.35, 0.27, _run, ahead=0.38, peak=0.36)}
BEAST = {"Walk": Gait(0.64, 1.10, 0.13, _paw, ahead=0.50), "Trot": Gait(0.46, 1.65, 0.19, _paw, ahead=0.48), "Run": Gait(0.30, 2.40, 0.24, _paw, ahead=0.50)}
BIRD = {"Walk": Gait(0.60, 1.25, 0.22, _paw, ahead=0.48), "Run": Gait(0.40, 1.90, 0.30, _paw, ahead=0.46)}
BUG = {"Walk": Gait(0.58, 0.62, 0.13, _flat, ahead=0.50), "Run": Gait(0.52, 0.80, 0.15, _flat, ahead=0.50)}


def frames(base, leg, height):
    """short legs step faster: length of one cycle in frames, for legs of this length on a body of this height"""
    return max(10, 2 * round(0.5 * base * min(max(math.sqrt(leg / max(0.5 * height, 1e-9)), 0.60), 1.0)))
