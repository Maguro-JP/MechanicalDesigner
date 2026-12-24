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
VOTES = 0.15           # 中心の候補に残す、楕円の周りの長さに対する投票の割合
VOTES_SURE = 0.2       # これより投票の少ない候補は、薄い車輪（FAINT_*）としてだけ見る
ROUND_LEAST = 0.7      # 楕円の全周のうち、縁がそろう割合の下限
HIDDEN_ROUND_LEAST = 0.6   # 上が車体に大きく隠れた車輪の、同じ割合の下限。その分、下半分の縁のそろいと帯のむらの無さを求める
HIDDEN_LOW_LEAST = 0.95
HIDDEN_EVEN_MOST = 20
LOW_LEAST = 0.76       # 下半分だけの同じ割合の下限。フレームや足で切れる分だけ低い
DARK_LEAST = 0.83      # 下半分のうち、外側の帯がすぐ外より暗い割合の下限。黒い車体とつながる側は、明るさの差が無い
GAP_LEAST = 35         # その明るさの差の下限（0〜255）。後ろの反射板は 26 だった
FAINT_GAP_LEAST = 18   # 暗い絵の薄い車輪の、同じ差の下限。差が小さい分、帯のむらの無さと、差の途切れの無さを求める
FAINT_EVEN_MOST = 6    # 薄い車輪の、下半分の帯の明るさのばらつきの上限。暗い絵のゴムは 1.6、ほかの物は 10 以上が普通
FAINT_ROUND_LEAST = 0.75
RUBBER_MOST = 125      # 帯の明るさの上限。ゴムは黒か濃い灰色。肌や紙の影の丸みを車輪と読まない
RUBBER_SHARE_MOST = 0.9   # 帯の明るさ ÷ 絵の真ん中の明るさの上限
OUTSIDE_LEAST = 0.24   # （すぐ外 − 帯）÷ すぐ外の下限
SMALL = 0.08           # 高さの半分が短い辺のこの割合より小さい物は、瞳や服の影の丸みと紛れるので、
SMALL_PIXELS = 16      # 同じく、測るときの画素の下限。細長い絵では、短い辺に対する割合が大きくても粗くて形が読めない
SMALL_ROUND_LEAST = 1.0   # 縁がほぼ全周でそろうときだけ車輪とする
SMALL_LOW_LEAST = 0.9
FLAT_ROUND_LEAST = 0.6 # つぶれた車輪の、縁がそろう割合の下限。つぶれた所の縁は無いので、丸い車輪より低い
FLAT_LEAST = 5         # つぶれとみる、続けて途切れた角度の数（TURNS のうち）
FLAT_MOST = 16         # これより長く途切れた物は、車輪かどうかが決められない
FLAT_OFF_MOST = 1.5    # 途切れの真ん中が、真下からずれてよい角度の数。地面でつぶれた車輪は真下が途切れる
FLAT_SIDE = 6          # 途切れの両わきで、縁と暗さがそろうかを見る角度の数と、そのうち外れてよい数
FLAT_SIDE_MISS = 1
FLAT_RUBBER_NEAR = 25  # つぶれた所の内側のゴムと、残りのゴムの明るさの差の上限
FLAT_BEND_MOST = 0.04  # つぶれた所の下の縁の、高さのばらつきの上限（車輪の高さの半分に対する割合）。つぶした車輪は 0.015 以下、顔は 0.18
FLAT_SEEN_LEAST = 0.55 # 縁と暗さがそろう角度の、全周に対する割合の下限（車体に隠れた上の分だけ低い）
WIDE_MOST = 1.2        # 丸い車輪の、横幅 ÷ 高さの上限。これより平たい楕円は、下のつぶれた車輪に合ってしまった物
BOTTOM_LEAST = 0.7     # 丸い車輪の真下で、帯がすぐ外より暗い割合の下限
TURNS = 48
PAIR_RATIO_MOST = 1.3  # 正面から見た左右の車輪の高さの比の上限

_T = np.arange(TURNS) * 2 * math.pi / TURNS
_COS, _SIN = np.cos(_T), np.sin(_T)
_LOW = _SIN > .15
_BOTTOM = _SIN > .9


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
        self.middle = float(np.median(small))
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
            y, x = np.nonzero(share > VOTES)
            if not len(y):
                continue
            # まわりで一番強い点だけを残す。絵全体に最大値のフィルターを掛けると、探す時間の半分がそこで消えた
            strong, reach = share[y, x], (int(b * .5) | 1) // 2
            top = [i for i in range(len(y)) if strong[i] >= strong[(np.abs(y - y[i]) <= reach) & (np.abs(x - x[i]) <= reach)].max()]
            out += [(strong[i], x[i] * ratio, float(y[i]), a, b) for i in top]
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


def _rubber(e: _Edges, ellipse, where=_LOW):
    """外側の帯がゴムの黒さか。まわりより暗いだけの物（肌の影、服のしわ、灰色の丸い印）を除く。where はすぐ外と比べる角度"""
    band = np.nanmedian(e.around(*ellipse, (.86, .9, .94)))
    out = np.nanmedian(e.around(*ellipse, (1.06, 1.1, 1.14))[where])
    gap = np.nanmedian(_gap(e, ellipse)[where])
    return band <= min(RUBBER_MOST, RUBBER_SHARE_MOST * e.middle) and gap >= OUTSIDE_LEAST * out


def _unevenness(e: _Edges, ellipse):
    """下半分の外側の帯の、明るさのばらつき。帯が絵の外にあれば inf"""
    band = e.around(*ellipse, (.86, .9, .94))[_LOW]
    return float(np.nanstd(band)) if np.isfinite(band).any() else math.inf


def _whole(e: _Edges, score, ellipse, votes=1.0):
    """丸い車輪か。下半分の縁がそろう割合。車輪と決められなければ None"""
    if ellipse[2] > WIDE_MOST * ellipse[3]:
        return None
    gap = _gap(e, ellipse)
    known = _LOW & np.isfinite(gap)
    low = float(e.fits(*ellipse)[0][_LOW].mean())
    even = _unevenness(e, ellipse)
    hidden = score >= HIDDEN_ROUND_LEAST and low >= HIDDEN_LOW_LEAST and even <= HIDDEN_EVEN_MOST
    if score < ROUND_LEAST and not hidden or low < LOW_LEAST or known.sum() < _LOW.sum() * .8:
        return None
    if ellipse[3] < max(SMALL * min(e.light.shape), SMALL_PIXELS) and (score < SMALL_ROUND_LEAST or low < SMALL_LOW_LEAST):
        return None
    if (gap[_BOTTOM & known] > 3).mean() < BOTTOM_LEAST:   # 真下だけが途切れた車輪を、丸いと言わない
        return None
    darker, middle = (gap[known] > 3).mean(), np.median(gap[known])
    if darker < DARK_LEAST or middle < FAINT_GAP_LEAST or not _rubber(e, ellipse):
        return None
    if middle < GAP_LEAST or votes < VOTES_SURE:
        if score < FAINT_ROUND_LEAST or darker < .95 or even > FAINT_EVEN_MOST:
            return None
    return low


def _flat(e: _Edges, score, ellipse, votes=1.0):
    """下がつぶれた車輪か。下の 1 か所だけ縁が途切れ、残りは強くそろう。返す値は _whole と同じ。
    途切れた所には地面が見えるので、帯より明るい。暗いままの物は、縦に長い出入り口などの続き"""
    if ellipse[3] < max(SMALL * min(e.light.shape), SMALL_PIXELS):   # 小さな丸の途切れは、つぶれか、ほかの物の形かが決められない
        return None
    gap, hit = _gap(e, ellipse), e.fits(*ellipse)[0]
    dark = np.nan_to_num(gap) > 3
    n, middle = _longest(~dark & ~hit)
    if votes < VOTES_SURE or score < FLAT_ROUND_LEAST or not _is_low_gap(n, middle) or not _rest_is_sure(hit, dark, n, middle):
        n, middle = _longest(~dark)
        if not _flat_under_a_body(e, ellipse, dark & hit, n, middle):
            return None
    rest = _beside(n, middle)
    good = rest & np.isfinite(gap)
    if not good.any() or np.median(gap[good]) < GAP_LEAST:
        return None
    band = e.around(*ellipse, (.9, .94, .98))
    if np.nanmedian(band[~rest]) < np.nanmedian(band[good]) + GAP_LEAST:
        return None
    return float(hit[_LOW].mean())


def _is_low_gap(n, middle):
    return FLAT_LEAST <= n <= FLAT_MOST and math.sin(2 * math.pi * middle / TURNS) >= .5


def _beside(n, middle):
    """途切れとその両隣を除いた角度"""
    rest = np.ones(TURNS, bool)
    rest[[int(middle + k - n / 2 - 1) % TURNS for k in range(n + 3)]] = False
    return rest


def _rest_is_sure(hit, dark, n, middle):
    rest = _beside(n, middle)
    return hit[rest].mean() >= .93 and dark[rest].mean() >= .93


def _flat_under_a_body(e: _Edges, ellipse, seen, n, middle):
    """上が車体やフレームに隠れた車輪の、下のつぶれか。途切れが真下にあり、その両わきの縁が続けてそろう物だけ"""
    if not _is_low_gap(n, middle) or abs(middle - TURNS / 4) > FLAT_OFF_MOST or seen.mean() < FLAT_SEEN_LEAST:
        return False
    if not _rubber(e, ellipse, seen):
        return False
    first, last = int(middle - (n - 1) / 2), int(middle + (n - 1) / 2)   # 途切れの角と、その隣の 1 つは縁が混ざるので見ない
    sides = [first - 2 - k for k in range(FLAT_SIDE)], [last + 2 + k for k in range(FLAT_SIDE)]
    if not all(seen[[i % TURNS for i in side]].sum() >= FLAT_SIDE - FLAT_SIDE_MISS for side in sides):
        return False
    # つぶれた所の内側には、つぶれたゴムがあり、その下の縁は地面に沿ってまっすぐになる。
    # 黒い髪に囲まれた顔は、あごの下が途切れるが、その内側の黒い所の縁はまっすぐでない
    gone = np.arange(first + 1, last) % TURNS
    radii = np.arange(.4, 1.0, .02)
    rubber = np.nanmedian(e.around(*ellipse, (.9, .94))[seen])
    black = np.array([e.around(*ellipse, (r,))[gone] for r in radii]) <= rubber + FLAT_RUBBER_NEAR
    has = black.any(0)
    if has.mean() < .8:
        return False
    edge = np.where(black, radii[:, None], 0).max(0)[has] * _SIN[gone][has]
    return bool(edge.std() <= FLAT_BEND_MOST)


def _may_be_faint(e: _Edges, ellipse):
    """投票の少ない候補のうち、合わせ直す値打ちのある物か。帯がむら無く暗い物だけにする（全部を合わせ直すと、前の 1.4 倍の時間が掛かった）"""
    gap = np.nan_to_num(_gap(e, ellipse))[_LOW]
    return (gap > 3).mean() >= .6 and _unevenness(e, ellipse) <= FAINT_EVEN_MOST + 2


def _may_be_flat(e: _Edges, ellipse):
    """合わせ直す前の楕円で見て、真下だけが途切れているか"""
    dark = np.nan_to_num(_gap(e, ellipse)) > 3
    n, middle = _longest(~dark)
    return _is_low_gap(n, middle) and abs(middle - TURNS / 4) <= 2.5 and dark.mean() >= .6 and (dark & e.fits(*ellipse)[0]).mean() >= .4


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
    for votes, *start in _candidates(e):
        x, y, a, b = start
        again = any(abs(x - tx) < .12 * ta and abs(y - ty) < .12 * tb and abs(a / ta - 1) < .12 and abs(b / tb - 1) < .12
                    for tx, ty, ta, tb in tried)
        judges, sure = [], votes
        if not again:
            tried.append(start)
            if e.score(*start) >= .4:
                if votes >= VOTES_SURE:
                    judges = [(.4, _whole), (0, _flat)]
                elif _may_be_faint(e, start):
                    judges = [(.4, _whole)]
        if len(judges) < 2 and _may_be_flat(e, start):   # つぶれた車輪は投票が少なく、少しずれた所から合わせると外れる
            judges.append((0, _flat))
            sure = 0 if again else votes
        for dark, judge in judges:
            score, ellipse = _settle(e, start, dark)
            low = judge(e, score, ellipse, sure)
            if low is not None:
                found.append((score, ellipse, {"flat": judge is _flat, "round": low}))
                break
        else:
            if judges and not again and _maybe(e, score, ellipse):
                doubts.append(ellipse)
    kept = []
    for _score, ellipse, wheel in sorted(found, key=lambda f: f[0], reverse=True):
        # 同じ車輪に当たった別の楕円（タイヤの内側の縁など）は、一番そろう 1 つだけを残す
        if all(_apart(ellipse, other) for other, _ in kept):
            kept.append((ellipse, wheel))
    # 同じ所が、つぶれにも丸にも読めるときは、丸いと言わずに「読めない」とする
    unsure = [q for q, wheel in kept if not wheel["flat"] and any(w["flat"] and not _apart(q, other) for _, other, w in found)]
    kept = [k for k in kept if k[0] not in unsure]
    # 見つけた車輪と重なる楕円は、同じ車輪に外れて当たった物。車輪どうしは重ならない
    doubts = [d for d in doubts if all(math.hypot((d[0] - k[0]) / (d[2] + k[2]), (d[1] - k[1]) / (d[3] + k[3])) >= .8 for k, _ in kept)]
    doubts += unsure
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
