"""車輪を測る。絵の中の車輪を見つけて数え、下がつぶれた車輪を見分ける。

車輪は、斜めから見れば楕円に見える。横幅の違う楕円を順に当て、縁の向きがその楕円にそろう所を探す（楕円のハフ変換）。
楕円に見える物は車輪のほかにもある（ライト、窓、鏡）。車輪は外側の帯がゴムで、下半分ではすぐ外の地面や紙より暗いので、
それを満たす物だけを車輪とする。暗い塊の形で探すと、店の日よけの影や車の窓をつぶれたタイヤと読み、正しい絵を直していた。
決め手が足りない車輪は「読めない」とし、崩れとは言わない。
"""
from __future__ import annotations

import math

import numpy as np

SIDE = 384             # 測るときの長い辺（画素）
RATIOS = (1.0, .87, .75, .64, .54, .45, .37, .3)   # 楕円の横幅 ÷ 高さ。これより細い車輪は向きが読めない
SMALLEST = 0.045       # 車輪の高さの半分の、短い辺に対する割合の下限と上限
LARGEST = 0.33
VOTES = 0.2            # 中心の候補に残す、楕円の周りの長さに対する投票の割合
ROUND_LEAST = 0.6      # 楕円の全周のうち、縁がそろう割合の下限。上は車体に隠れるので低い
LOW_LEAST = 0.76       # 下半分だけの同じ割合の下限。フレームや足で切れる分だけ低い
DARK_LEAST = 0.86      # 下半分のうち、外側の帯がすぐ外より暗い割合の下限
GAP_LEAST = 35         # その明るさの差の下限（0〜255）。後ろの反射板は 26 だった
FLAT_LEAST = 5         # つぶれとみる、続けて途切れた角度の数（TURNS のうち）
FLAT_MOST = 16         # これより長く途切れた物は、車輪かどうかが決められない
TURNS = 48
PAIR_RATIO_MOST = 1.3  # 正面から見た左右の車輪の高さの比の上限

_T = np.arange(TURNS) * 2 * math.pi / TURNS
_COS, _SIN = np.cos(_T), np.sin(_T)
_LOW = _SIN > .15


class _Edges:
    """縁の画素と、その向き。暗い絵の薄い縁も拾えるよう、まわりの濃淡で割って比べる"""

    def __init__(self, light):
        from scipy import ndimage
        h, w = light.shape
        self.scale = min(1.0, SIDE / max(h, w))
        small = light.astype(float)
        if self.scale < 1:
            small = ndimage.zoom(ndimage.gaussian_filter(small, .5 / self.scale), self.scale, order=1)
        self.light = small = ndimage.gaussian_filter(small, 1.0)
        self.gx, self.gy = ndimage.sobel(small, 1) / 8, ndimage.sobel(small, 0) / 8
        self.size = size = np.hypot(self.gx, self.gy)
        around = np.sqrt(np.maximum(ndimage.uniform_filter(size * size, 41), 0)) + 1.0

        def beside(dy, dx):
            return np.roll(size, (dy, dx), (0, 1))
        ridge = np.where(np.abs(self.gx) >= np.abs(self.gy), (size >= beside(0, 1)) & (size >= beside(0, -1)),
                         (size >= beside(1, 0)) & (size >= beside(-1, 0)))
        self.on = ridge & (size / around > .9) & (size > .8)
        self.on[:2] = self.on[-2:] = False
        self.on[:, :2] = self.on[:, -2:] = False
        self.near = ndimage.maximum_filter(self.on, 3)

    def fits(self, cx, cy, a, b, reach=.045):
        """TURNS の角度ごとに、楕円の線の上（内外 reach まで）に、楕円と向きのそろう縁があるか。(どこかにある, 線の真上にある)"""
        h, w = self.size.shape
        r = 1 + reach * np.array([-1, -.5, 0, .5, 1])
        x, y = np.rint(cx + a * np.outer(r, _COS)).astype(int), np.rint(cy + b * np.outer(r, _SIN)).astype(int)
        inside = (x >= 1) & (x < w - 1) & (y >= 1) & (y < h - 1)
        x, y = x.clip(1, w - 2), y.clip(1, h - 2)
        nx, ny = _COS / a, _SIN / b
        length = np.hypot(nx, ny)
        along = np.abs(self.gx[y, x] * nx + self.gy[y, x] * ny) / length / (self.size[y, x] + 1e-9)
        hit = inside & self.near[y, x] & (along > .9)
        return hit.any(0), hit[2]

    def score(self, *ellipse):
        anywhere, exact = self.fits(*ellipse)
        return float(anywhere.mean() + .15 * exact.mean())

    def around(self, cx, cy, a, b, radii):
        """楕円に沿った明るさ。角度ごとの平均。絵の外は nan"""
        h, w = self.light.shape
        x, y = np.rint(cx + a * np.outer(radii, _COS)).astype(int), np.rint(cy + b * np.outer(radii, _SIN)).astype(int)
        inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
        value = np.where(inside, self.light[y.clip(0, h - 1), x.clip(0, w - 1)], 0.0)
        count = inside.sum(0)
        return np.where(count > 0, value.sum(0) / np.maximum(count, 1), np.nan)


def _candidates(e: _Edges):
    """(投票の割合, 中心 x, y, 横幅の半分, 高さの半分) を強い順に"""
    from scipy import ndimage
    h, w = e.size.shape
    ys, xs = np.nonzero(e.on)
    gx, gy = e.gx[ys, xs], e.gy[ys, xs]
    short, out = min(h, w), []
    steps = int(math.log(LARGEST / SMALLEST) / math.log(1.08)) + 1
    heights = [b for b in (short * SMALLEST * 1.08 ** i for i in range(steps + 1)) if b >= 9]
    for ratio in RATIOS:
        # 横を 1/ratio に伸ばすと、楕円は円になる。縁の向きも一緒に変わる
        length = np.hypot(gx * ratio, gy) + 1e-9
        ux, uy, wide = gx * ratio / length, gy / length, int(w / ratio) + 1
        for b in heights:
            a = b * ratio
            if a < 6:
                continue
            votes = np.zeros(h * wide)
            for side in (1, -1):
                cx, cy = (xs / ratio + side * b * ux).astype(int), (ys + side * b * uy).astype(int)
                ok = (cx >= 0) & (cx < wide) & (cy >= 0) & (cy < h)
                votes += np.bincount(cy[ok] * wide + cx[ok], minlength=h * wide)
            blur = max(3, int(b * .09) | 1)
            rim = math.pi * (3 * (a + b) - math.sqrt((3 * a + b) * (a + 3 * b)))
            share = ndimage.uniform_filter(votes.reshape(h, wide), blur) * blur * blur / rim
            top = (share == ndimage.maximum_filter(share, int(b * .5) | 1)) & (share > VOTES)
            out += [(share[y, x], x * ratio, float(y), a, b) for y, x in zip(*np.nonzero(top))]
    return sorted(out, reverse=True)[:900]


def _gap(e: _Edges, ellipse):
    """角度ごとの、すぐ外の明るさ − 外側の帯の明るさ"""
    return e.around(*ellipse, (1.06, 1.1, 1.14)) - e.around(*ellipse, (.86, .9, .94))


def _settle(e: _Edges, ellipse, dark=.4):
    """中心と大きさを少しずつ動かし、縁が一番そろい、外側の帯が暗い楕円に合わせる。(縁のそろい, 楕円)。
    縁だけで合わせると、スポークやフレームの縁に引かれてタイヤの外の縁から外れた。
    下がつぶれた車輪は逆に、暗さに引かれて残りの縁から外れるので、dark=0 で縁だけに合わせる"""
    def goodness(*at):
        return e.score(*at) + (dark * float((_gap(e, at)[_LOW] > 3).mean()) if dark else 0)
    best, now = goodness(*ellipse), list(ellipse)
    for step in (.08, .04, .02):
        for _ in range(3):
            moved = False
            for i in range(4):
                for side in (1, -1):
                    trial = list(now)
                    trial[i] += side * step * now[3 if i in (1, 3) else 2]
                    got = goodness(*trial)
                    if got > best + 1e-6:
                        best, now, moved = got, trial, True
            if not moved:
                break
    return e.score(*now), tuple(now)


def _longest(gone):
    """輪につながった角度の並びで、続けて True の一番長い所の (長さ, 真ん中の番号)"""
    best = (0, 0.0)
    for start in range(len(gone)):
        if gone[start] and not gone[start - 1]:
            n = 1
            while n < len(gone) and gone[(start + n) % len(gone)]:
                n += 1
            best = max(best, (n, (start + (n - 1) / 2) % len(gone)))
    return best


def _whole(e: _Edges, score, ellipse):
    """丸い車輪か。下半分の縁がそろう割合。車輪と決められなければ None"""
    gap = _gap(e, ellipse)
    known = _LOW & np.isfinite(gap)
    low = float(e.fits(*ellipse)[0][_LOW].mean())
    if score < ROUND_LEAST or low < LOW_LEAST or known.sum() < _LOW.sum() * .8:
        return None
    return low if (gap[known] > 3).mean() >= DARK_LEAST and np.median(gap[known]) >= GAP_LEAST else None


def _flat(e: _Edges, score, ellipse):
    """下がつぶれた車輪か。下の 1 か所だけ縁が途切れ、残りは強くそろう。返す値は _whole と同じ。
    途切れた所には地面が見えるので、帯より明るい。暗いままの物は、縦に長い出入り口などの続き"""
    if score < ROUND_LEAST:
        return None
    gap, hit = _gap(e, ellipse), e.fits(*ellipse)[0]
    n, middle = _longest(~(np.nan_to_num(gap) > 3) & ~hit)
    if not FLAT_LEAST <= n <= FLAT_MOST or math.sin(2 * math.pi * middle / TURNS) < .5:
        return None
    rest = np.ones(TURNS, bool)
    rest[[int(middle + k - n / 2 - 1) % TURNS for k in range(n + 3)]] = False
    good = rest & np.isfinite(gap)
    if not good.any() or hit[rest].mean() < .93 or (gap[good] > 3).mean() < .93 or np.median(gap[good]) < GAP_LEAST:
        return None
    band = e.around(*ellipse, (.9, .94, .98))
    if np.nanmedian(band[~rest]) < np.nanmedian(band[good]) + GAP_LEAST:
        return None
    return float(hit[_LOW].mean())


def _maybe(e: _Edges, score, ellipse):
    """車輪かもしれない楕円か。決め手は足りないが、無いとも言えない"""
    gap = np.nan_to_num(_gap(e, ellipse))[_LOW]
    return score >= .5 and e.fits(*ellipse)[0][_LOW].mean() >= .5 and (gap > 1).mean() >= .6


def _apart(one, other):
    return abs(one[0] - other[0]) >= .75 * max(one[2], other[2]) or abs(one[1] - other[1]) >= .75 * max(one[3], other[3])


def _look(light):
    """(車輪, 車輪かもしれない楕円)。車輪は [(楕円, {"flat", "round"})]。楕円は (中心 x, y, 横幅の半分, 高さの半分) で、元の絵の画素"""
    e = _Edges(light)
    tried, found, doubts = [], [], []
    for _votes, *start in _candidates(e):
        x, y, a, b = start
        if any(abs(x - tx) < .12 * ta and abs(y - ty) < .12 * tb and abs(a / ta - 1) < .12 and abs(b / tb - 1) < .12
               for tx, ty, ta, tb in tried):
            continue
        tried.append(start)
        if e.score(*start) < .4:
            continue
        for dark, judge in ((.4, _whole), (0, _flat)):
            score, ellipse = _settle(e, start, dark)
            low = judge(e, score, ellipse)
            if low is not None:
                found.append((score, ellipse, {"flat": judge is _flat, "round": low}))
                break
        else:
            if _maybe(e, score, ellipse):
                doubts.append(ellipse)
    kept = []
    for _score, ellipse, wheel in sorted(found, key=lambda f: f[0], reverse=True):
        # 同じ車輪に当たった別の楕円（タイヤの内側の縁など）は、一番そろう 1 つだけを残す
        if all(_apart(ellipse, other) for other, _ in kept):
            kept.append((ellipse, wheel))
    # 見つけた車輪と重なる楕円は、同じ車輪に外れて当たった物。車輪どうしは重ならない
    doubts = [d for d in doubts if all(math.hypot((d[0] - k[0]) / (d[2] + k[2]), (d[1] - k[1]) / (d[3] + k[3])) >= .8 for k, _ in kept)]
    back = 1 / e.scale
    return [(tuple(v * back for v in q), wheel) for q, wheel in kept], [tuple(v * back for v in q) for q in doubts]


def tires(light) -> list[dict]:
    """絵の明るさ（0〜255 の 2 次元）から、車輪を大きい順に返す。
    [{"box", "centre", "axes": (高さの半分, 横幅の半分), "angle": 長い径の向きの度, "round": 下半分の縁がそろう割合, "flat"}]"""
    return _told(_look(light)[0], light.shape)


def _told(wheels, shape):
    h, w = shape
    out = [{"box": (max(0, int(x - a)), max(0, int(y - b)), min(w, int(x + a) + 1), min(h, int(y + b) + 1)),
            "centre": (x, y), "axes": (b, a), "angle": 90.0, "round": round(wheel["round"], 3), "flat": wheel["flat"]}
           for (x, y, a, b), wheel in wheels]
    return sorted(out, key=lambda t: -t["axes"][0])


def count(light, want: int) -> dict:
    """車輪の数。{"readable", "count", "boxes"}。頼んだ数 want より少ないと言うのは、ほかに車輪らしい所が 1 つも無いときだけ。
    薄い車輪や体に隠れた車輪を見落としたまま「足りない」と言うと、正しい絵を描き直す"""
    wheels, doubts = _look(light)
    found = _told(wheels, light.shape)
    boxes = [list(t["box"]) for t in found]
    if len(found) < want:
        tall = found[0]["axes"][0] if found else 0
        if not found or any(.5 * tall <= d[3] <= 2 * tall for d in doubts):
            return {"readable": False, "applicable": False, "count": len(found), "boxes": boxes, "reason": "車輪の数が決められません"}
    return {"readable": True, "count": len(found), "boxes": boxes}


def check(light, front: bool = False) -> dict:
    """車輪の検品。{"readable", "tires", "worst", "flaws": [(知らせ, 直す枠)]}。車輪が見つからなければ読めない。
    front は正面からの絵か。左右の車輪の大きさがそろうのは正面だけで、斜めの絵では遠い方が小さく見える"""
    found = tires(light)
    if not found:
        return {"readable": False, "tires": [], "worst": None, "flaws": []}
    flaws = [(f"タイヤがつぶれている（縁の乗り {t['round']}）", t["box"]) for t in found if t["flat"]]
    if front and len(found) >= 2:
        ratio = found[0]["axes"][0] / found[1]["axes"][0]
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
