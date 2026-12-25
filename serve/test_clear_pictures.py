"""A drawing on a clear (transparent) ground stays readable whatever its colour, for every picture reader; a picture that has none is not touched."""
import io
import random
import unittest

from serve.ds_pictures import DsPictures
from serve.server import Vision

try:
    from PIL import Image, ImageDraw
except ImportError:
    Image = None


def drawing(colour, size=(240, 120), mode="RGBA", seed=0, hidden=(0, 0, 0)):
    """Text and lines of one colour; `hidden`: the colour that the clear pixels carry, which nobody sees."""
    im, r = Image.new("RGBA", size, (*hidden, 0)), random.Random(seed)
    d = ImageDraw.Draw(im)
    d.text((12, 10), f"E = mc^2 + {r.randrange(1000)}", fill=(*colour, 255))
    for _ in range(4):
        d.line([(r.randrange(size[0]), r.randrange(size[1])) for _ in range(2)], fill=(*colour, 255), width=r.choice((1, 2, 4)))
    return im if mode == "RGBA" else im.convert(mode)


def data(im, fmt="PNG", **kw):
    f = io.BytesIO()
    im.save(f, fmt, **kw)
    return f.getvalue()


def readers():
    yield "own", lambda b: DsPictures.decode(b)
    yield "speedy-vision", lambda b: Image.open(io.BytesIO(Vision.normalize(b))).convert("RGB")      # (what is left of the alpha channel is dropped there)


@unittest.skipIf(Image is None, "Pillow is not installed")
class ClearGround(unittest.TestCase):
    def contrast(self, seen, im):
        """The least difference in brightness between the drawing and the ground."""
        grey, alpha = seen.convert("L"), im.convert("RGBA").getchannel("A")
        ink = [g for g, a in zip(grey.getdata(), alpha.getdata()) if a == 255]
        ground = [g for g, a in zip(grey.getdata(), alpha.getdata()) if a == 0]
        self.assertEqual(len(set(ground)), 1)
        return min(abs(g - ground[0]) for g in ink)

    def test_black_and_white(self):
        for name, read in readers():
            for colour in ((0, 0, 0), (255, 255, 255), (250, 250, 160), (20, 20, 60)):
                for seed in range(20):
                    for hidden in ((0, 0, 0), (255, 255, 255)):
                        im = drawing(colour, seed=seed, hidden=hidden)
                        self.assertGreater(self.contrast(read(data(im)), im), 150, (name, colour, seed))

    def test_other_kinds(self):
        for name, read in readers():
            for colour in ((0, 0, 0), (255, 255, 255)):
                im = drawing(colour)
                pictures = {"LA": data(im.convert("LA")), "WEBP": data(im, "WEBP", lossless=True)}
                flat = Image.new("P", im.size, 0)
                flat.putpalette([9, 9, 9, *colour])
                flat.paste(1, mask=im.getchannel("A"))
                pictures |= {"P": data(flat, transparency=0), "GIF": data(flat, "GIF", transparency=0)}
                grey = Image.new("L", im.size, 7)
                grey.paste(colour[0], mask=im.getchannel("A"))
                pictures["L"] = data(grey, transparency=7)
                for kind, b in pictures.items():
                    self.assertGreater(self.contrast(read(b), im), 150, (name, colour, kind))

    def test_mixed(self):
        for name, read in readers():
            im = drawing((0, 0, 0), (300, 200))                         # black words beside a white panel that holds more pixels
            ImageDraw.Draw(im).rectangle((60, 60, 280, 190), fill=(255, 255, 255, 255))
            seen, ink = read(data(im)), im.getpixel((13, 15))
            words = im.crop((0, 0, 300, 55))
            self.assertGreater(self.contrast(seen.crop((0, 0, 300, 55)), words), 100, (name, ink))
            half = Image.new("RGBA", (240, 240))                        # as much black as white: both can be read
            half.paste(drawing((0, 0, 0)), (0, 0))
            half.paste(drawing((255, 255, 255)), (0, 120))
            self.assertGreater(self.contrast(read(data(half)), half), 100, name)

    def test_a_plot_with_light_lines_stays_on_white(self):
        im = drawing((0, 0, 0))
        d = ImageDraw.Draw(im)
        for y in range(0, 120, 10):
            d.line([(0, y), (240, y)], fill=(176, 176, 176, 255))
        for name, read in readers():
            self.assertEqual(read(data(im)).getpixel((239, 5)), (255, 255, 255), name)

    def test_nothing_to_see(self):
        for name, read in readers():
            self.assertEqual(read(data(Image.new("RGBA", (30, 30), (0, 0, 0, 0)))).getpixel((3, 3)), (255, 255, 255), name)
            read(data(Image.new("RGBA", (30, 30), (9, 9, 9, 100))))
            read(data(Image.new("RGBA", (1, 1), (9, 9, 9, 1))))

    def test_without_transparency_the_bytes_stay(self):
        im = drawing((0, 0, 0), hidden=(255, 255, 255))
        solid = im.convert("RGB")
        full = solid.convert("RGBA")                                    # an alpha channel that hides nothing
        for b in (data(solid), data(full), data(solid.convert("L")), data(solid.convert("P")), data(solid, "GIF"), data(solid, "BMP"), data(solid, "JPEG")):
            self.assertIs(Vision.normalize(b), b)
        self.assertEqual(DsPictures.decode(data(full)).tobytes(), solid.tobytes())
        for b in (b"\x89PNG\r\n\x1a\n" + b"broken", data(im)[:-30]):     # the reader says what is wrong with it, as before
            self.assertIs(Vision.normalize(b), b)


if __name__ == "__main__":
    unittest.main()
