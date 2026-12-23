"""車輪を測る。絵の中のタイヤを見つけ、そのタイヤ自身に合う楕円と比べて、つぶれ・ゆがみを見分ける。

タイヤは、斜めから見れば楕円に見える。真円からの外れで測ると、斜めに見た正しいタイヤを「丸くない」として描き直し続け、
浅くつぶれたタイヤは通した。ここでは縁の点に楕円を当て、縁が楕円に乗っている割合で見る。
上の側は車体（フェンダー）に隠れて切れるのが普通なので、つぶれは下半分の縁だけで判定する。
"""
from __future__ import annotations

import math

import numpy as np

DARK = 50              # タイヤの黒とみる明るさの上限
LEAST = 50             # タイヤとみる塊の最小の広さ（画素）
MOST_SHARE = 0.15      # 絵に対する広さの上限。これより大きい黒い塊は車体か影
ASPECT_LEAST = 0.2     # 楕円の短い径 ÷ 長い径の下限。これより細いとタイヤの向きが読めない
HUB_LEAST = 0.06       # タイヤの内側の明るい所（ホイール）の割合の下限。穴の無い黒い塊（窓、影）をタイヤと数えない
WHEEL_FIT = 0.7        # ホイールの見えない塊をタイヤとみる、楕円に乗る縁の割合の下限
TIRE_FIT = 0.4         # ホイールの見える塊で、同じ割合の下限。L の字の影などをタイヤと数えない
ROUND_LEAST = 0.85     # 下半分の縁が楕円に乗る割合がこれ未満なら、つぶれている
NEAR = 0.03            # 縁が楕円に乗っているとみる、中心からの長さの差（割合）
TRIES = 160            # 楕円を選ぶ試しの回数
PAIR_RATIO_MOST = 1.3  # 正面から見た左右のタイヤの広さの比の上限


def _ellipse(x, y):
    """5 点以上を通る楕円 (中心 x, y, 行列)。(p-c)ᵀQ(p-c)=1。楕円にならなければ None"""
    design = np.column_stack([x * x, x * y, y * y, x, y])
    coef, *_ = np.linalg.lstsq(design, np.ones(len(x)), rcond=None)
    a, b, c, d, e = coef
    quad = np.array([[a, b / 2], [b / 2, c]])
    if not np.isfinite(coef).all() or np.linalg.det(quad) <= 1e-9:
        return None
    centre = np.linalg.solve(-2 * quad, np.array([d, e]))
    size = 1 + centre @ quad @ centre
    if size <= 0:
        return None
    quad = quad / size
    return (centre, quad) if (np.linalg.eigvalsh(quad) > 0).all() else None


def _on(fit, x, y):
    centre, quad = fit
    p = np.column_stack([x - centre[0], y - centre[1]])
    return np.abs(np.sqrt(np.einsum("ij,jk,ik->i", p, quad, p)) - 1) < NEAR


def _best(x, y):
    """一番多くの縁の点が乗る楕円と、乗った点。隠れた所やつぶれた所に引っ張られない"""
    rng = np.random.default_rng(0)
    middle, spread = np.array([x.mean(), y.mean()]), max(float(np.hypot(x.std(), y.std())), 1.0)
    u, v = (x - middle[0]) / spread, (y - middle[1]) / spread
    best, hits = None, np.zeros(len(x), bool)
    for _ in range(TRIES):
        pick = rng.choice(len(u), 6, replace=False)
        fit = _ellipse(u[pick], v[pick])
        if fit is None or (np.linalg.eigvalsh(fit[1]) < 0.02).any():   # 縁の広がりの 7 倍を超える楕円は、直線に当たった物
            continue
        on = _on(fit, u, v)
        if on.sum() > hits.sum():
            best, hits = fit, on
    if best is None:
        return None, hits
    again = _ellipse(u[hits], v[hits]) if hits.sum() >= 6 else None
    if again is not None and _on(again, u, v).sum() >= hits.sum():
        best, hits = again, _on(again, u, v)
    centre, quad = best
    return (middle + centre * spread, quad / spread ** 2), hits


def _closed(ring):
    """塊を外から輪ゴムで囲んだ形。車体に上を隠されて C の字に開いたタイヤも、ホイールの所まで 1 つの形にする"""
    from scipy.spatial import ConvexHull, QhullError
    ys, xs = np.nonzero(ring)
    try:
        hull = ConvexHull(np.column_stack([xs, ys]))
    except QhullError:   # 一直線に並んだ画素
        return ring
    gy, gx = np.mgrid[:ring.shape[0], :ring.shape[1]]
    inside = np.ones(ring.shape, bool)
    for a, b, c in hull.equations:
        inside &= a * gx + b * gy + c <= 1e-6
    return inside


def tires(light) -> list[dict]:
    """絵の明るさ（0〜255 の 2 次元）から、タイヤを大きい順に返す。
    [{"box", "area", "centre", "axes": (長い径, 短い径の半分), "angle": 長い径の向きの度, "round": 下半分の縁が楕円に乗る割合}]"""
    from scipy import ndimage
    h, w = light.shape
    dark = light < DARK
    dark[:h // 3] = False   # 上の 3 分の 1 の黒は、屋根や空の物
    labels, _ = ndimage.label(dark)
    out = []
    for k, where in enumerate(ndimage.find_objects(labels), start=1):
        tall, wide = (s.stop - s.start for s in where)
        if tall * wide < LEAST or tall * wide * 0.5 > h * w * MOST_SHARE:
            continue
        ring = np.pad(labels[where] == k, 1)
        full = _closed(ring)
        area = int(full.sum())
        if area < LEAST or area > h * w * MOST_SHARE:
            continue
        ys, xs = np.nonzero(full & ~ndimage.binary_erosion(full))
        if len(xs) < 12:
            continue
        xs, ys = xs + where[1].start - 1.0, ys + where[0].start - 1.0
        fit, on = _best(xs, ys)
        if fit is None:
            continue
        values, vectors = np.linalg.eigh(fit[1])
        long, short = 1 / math.sqrt(values[0]), 1 / math.sqrt(values[1])
        hub = 1 - ring.sum() / area
        if short / long < ASPECT_LEAST or on.mean() < (WHEEL_FIT if hub < HUB_LEAST else TIRE_FIT):
            continue
        low = ys >= (ys.min() + ys.max()) / 2
        out.append({"area": area, "box": (where[1].start, where[0].start, where[1].stop, where[0].stop),
                    "centre": (float(fit[0][0]), float(fit[0][1])), "axes": (long, short),
                    "angle": math.degrees(math.atan2(vectors[1, 0], vectors[0, 0])), "round": round(float(on[low].mean()), 3)})
    return sorted(out, key=lambda t: -t["area"])


def check(light, front: bool = False) -> dict:
    """タイヤの検品。{"readable", "tires", "worst", "flaws": [(知らせ, 直す枠)]}。タイヤが見つからなければ読めない。
    front は正面からの絵か。左右のタイヤの大きさがそろうのは正面だけで、斜めの絵では遠い方が小さく見える"""
    found = tires(light)
    if not found:
        return {"readable": False, "tires": [], "worst": None, "flaws": []}
    flaws = [(f"タイヤがつぶれている（縁の乗り {t['round']}）", t["box"]) for t in found if t["round"] < ROUND_LEAST]
    if front and len(found) >= 2:
        ratio = found[0]["area"] / found[1]["area"]
        if ratio > PAIR_RATIO_MOST:
            flaws.append((f"左右のタイヤの大きさが違う（比 {ratio:.2f}）", found[1]["box"]))
    return {"readable": True, "tires": found, "worst": min(t["round"] for t in found), "flaws": flaws}


def outline(tire: dict, points: int = 48) -> list[tuple[float, float]]:
    """アタリで引くタイヤの楕円"""
    turn = math.radians(tire["angle"])
    (cx, cy), (long, short) = tire["centre"], tire["axes"]
    out = []
    for i in range(points + 1):
        t = 2 * math.pi * i / points
        x, y = long * math.cos(t), short * math.sin(t)
        out.append((cx + x * math.cos(turn) - y * math.sin(turn), cy + x * math.sin(turn) + y * math.cos(turn)))
    return out
