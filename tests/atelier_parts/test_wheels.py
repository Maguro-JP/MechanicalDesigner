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
            for narrow, tilt in ((1.0, 0), (.8, 0), (.6, 0), (.4, 0), (.6, 20)):
                got = wheels.check(light(tire(narrow, tilt, hidden=hidden)))
                self.assertTrue(got["readable"], (narrow, tilt, hidden))
                self.assertEqual(got["flaws"], [], (narrow, tilt, hidden))
                long, short = got["tires"][0]["axes"]
                self.assertAlmostEqual(short / long, narrow, delta=.05)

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

    def test_outline_goes_round_the_tire(self):
        t = wheels.tires(light(tire(.6)))[0]
        points = wheels.outline(t)
        self.assertAlmostEqual(points[0][0], points[-1][0], places=6)   # 閉じている
        xs, ys = zip(*points)
        self.assertAlmostEqual(max(xs) - min(xs), 108, delta=4)
        self.assertAlmostEqual(max(ys) - min(ys), 180, delta=4)


if __name__ == "__main__":
    unittest.main()
