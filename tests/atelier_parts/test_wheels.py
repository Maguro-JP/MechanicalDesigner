"""車輪の部品。斜めに見えるタイヤを崩れにせず、つぶれたタイヤを見逃さない"""
import unittest

import numpy as np
from PIL import Image, ImageDraw

from atelier.machine import wheels

S = 4   # 縁をなめらかにするため、大きく描いて縮める


def tire(narrow=1.0, tilt=0, flat=0.0, dent=False, hidden=False):
    """白い紙の上のタイヤ 1 つ。narrow は斜めに見た細さ、flat は下のつぶれ、hidden は車体に隠れた上"""
    paper = Image.new("RGB", (600 * S, 500 * S), "white")
    layer = Image.new("RGBA", paper.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    cx, cy, a, b = 300 * S, 300 * S, 90 * narrow * S, 90 * S
    d.ellipse((cx - a, cy - b, cx + a, cy + b), fill=(20, 20, 22, 255))
    d.ellipse((cx - a * .6, cy - b * .6, cx + a * .6, cy + b * .6), fill=(180, 180, 190, 255))
    if flat:
        d.rectangle((cx - a - 9, cy + b * (1 - flat), cx + a + 9, cy + b + 9), fill="white")
    if dent:
        d.polygon([(cx + a * .1, cy + b * 1.1), (cx + a * 1.1, cy + b * 1.1), (cx + a * 1.1, cy - b * .1)], fill="white")
    layer = layer.rotate(tilt, center=(cx, cy))
    paper.paste(layer, (0, 0), layer)
    paper = paper.resize((600, 500), Image.LANCZOS)
    if hidden:
        ImageDraw.Draw(paper).rectangle((150, 150, 450, 270), fill=(200, 30, 30))
    return paper


def light(im):
    return np.asarray(im.convert("L"), dtype=float)


class WheelsTest(unittest.TestCase):
    def test_tires_seen_at_an_angle_are_round(self):
        for hidden in (False, True):
            for narrow in (1.0, .8, .6, .4):
                got = wheels.check(light(tire(narrow, hidden=hidden)))
                self.assertTrue(got["readable"], (narrow, hidden))
                self.assertEqual(got["flaws"], [], (narrow, hidden))
                long, short = got["tires"][0]["axes"]
                if not hidden:   # 上が隠れた車輪の本当の高さは、見えている所だけでは決まらない
                    self.assertAlmostEqual(short / long, narrow, delta=.05)

    def test_a_leaning_tire_is_not_called_flat(self):
        self.assertEqual(wheels.check(light(tire(.6, 20)))["flaws"], [])   # 傾いた車輪は読めないことがある。崩れとは言わない

    def test_a_dark_doorway_is_not_a_flat_tire(self):
        im = Image.new("RGB", (600, 500), (150, 120, 100))
        d = ImageDraw.Draw(im)
        d.ellipse((200, 100, 320, 240), fill=(25, 22, 30))
        d.rectangle((200, 170, 320, 420), fill=(25, 22, 30))
        self.assertEqual(wheels.check(light(im))["flaws"], [])

    def test_flat_or_dented_tires_are_flaws(self):
        for case in (dict(flat=.35), dict(flat=.35, narrow=.6), dict(flat=.6), dict(dent=True)):
            got = wheels.check(light(tire(**case)))
            self.assertEqual(len(got["flaws"]), 1, case)
            box = got["flaws"][0][1]
            self.assertTrue(box[0] < 300 < box[2] and box[1] < 300 < box[3], box)

    def test_dark_things_without_a_wheel_are_not_tires(self):
        im = Image.new("RGB", (600, 500), "white")
        d = ImageDraw.Draw(im)
        d.rectangle((60, 250, 220, 330), fill=(15, 15, 15))             # 窓
        d.polygon([(300, 460), (560, 460), (540, 440), (320, 440)], fill=(15, 15, 15))   # 車の下の影
        self.assertFalse(wheels.check(light(im))["readable"])
        self.assertFalse(wheels.check(np.full((500, 600), 255.0))["readable"])

    def test_sizes_are_compared_only_from_the_front(self):
        im = Image.new("RGB", (900, 500), "white")
        im.paste(tire().crop((200, 200, 400, 400)), (50, 200))
        im.paste(tire().crop((200, 200, 400, 400)).resize((130, 130), Image.LANCZOS), (700, 270))
        self.assertEqual(wheels.check(light(im))["flaws"], [])
        self.assertIn("左右のタイヤ", wheels.check(light(im), front=True)["flaws"][0][0])

    def test_count_says_too_few_only_when_sure(self):
        self.assertEqual(wheels.count(light(tire()), 1)["count"], 1)
        self.assertEqual(wheels.count(light(tire()), 2)["count"], 1)       # もう 1 つは、らしい所も無い
        self.assertTrue(wheels.count(light(tire()), 2)["readable"])
        self.assertFalse(wheels.count(np.full((500, 600), 255.0), 2)["readable"])
        faint = Image.new("RGB", (900, 500), "white")                      # 薄くて決め手の足りない車輪がとなりにある
        faint.paste(tire().crop((200, 200, 400, 400)), (50, 200))
        ImageDraw.Draw(faint).ellipse((600, 210, 780, 390), fill=(235, 235, 235), outline=(225, 225, 225))
        self.assertFalse(wheels.count(light(faint), 2)["readable"])

    def test_a_faint_wheel_in_a_dark_picture_is_read(self):
        """暗い絵の車輪。ゴムとまわりの差は 25 ほどしか無いが、帯にむらが無い"""
        dark = 67 + (light(tire()) - 20) * 27 / 235
        got = wheels.check(dark)
        self.assertTrue(got["readable"])
        self.assertEqual(got["flaws"], [])

    def test_round_things_that_are_not_rubber_are_not_wheels(self):
        for paper, disc, size in (("white", (185, 185, 185), 90), ((240, 215, 200), (165, 130, 120), 90), ("white", (60, 40, 40), 19)):
            im = Image.new("RGB", (600, 500), paper)
            d = ImageDraw.Draw(im)
            d.ellipse((300 - size, 250 - size, 300 + size, 250 + size), fill=disc)
            if size < 30:   # 瞳。上はまぶたに隠れる
                d.rectangle((250, 200, 350, 240), fill=paper)
            self.assertFalse(wheels.check(light(im))["readable"], (disc, size))

    def test_a_flat_tire_under_a_frame_is_a_flaw(self):
        """上の片側がフレームで切れた車輪でも、下のつぶれを見つける"""
        im = tire(flat=.3)
        ImageDraw.Draw(im).polygon([(300, 300), (420, 150), (470, 190), (330, 320)], fill=(200, 200, 205))
        self.assertEqual(len(wheels.check(light(im))["flaws"]), 1)

    def test_outline_goes_round_the_tire(self):
        t = wheels.tires(light(tire(.6)))[0]
        points = wheels.outline(t)
        self.assertAlmostEqual(points[0][0], points[-1][0], places=6)   # 閉じている
        xs, ys = zip(*points)
        self.assertAlmostEqual(max(xs) - min(xs), 108, delta=4)
        self.assertAlmostEqual(max(ys) - min(ys), 180, delta=4)


if __name__ == "__main__":
    unittest.main()
