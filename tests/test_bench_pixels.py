import struct
import sys
import tempfile
import unittest
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/bench"))
import pixels


def chunk(kind, data):
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))


def png(raw):
    header = struct.pack(">IIBBBBB", 2, 2, 8, 2, 0, 0, 0)
    z = zlib.compress(raw)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", z[:3]) +
            chunk(b"IDAT", z[3:]) + chunk(b"IEND", b""))


class PixelTest(unittest.TestCase):
    def test_filters_and_lengths(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "image-0.png"
            raw = bytes([1, 1, 2, 3, 4, 5, 6, 2, 7, 8, 9, 10, 11, 12])
            path.write_bytes(png(raw))
            self.assertEqual(pixels.pixels(path, 2), bytes([1, 2, 3, 5, 7, 9, 8, 10, 12, 15, 18, 21]))
            for bad in (raw + bytes(1), raw[:-1], bytes([5]) + raw[1:]):
                path.write_bytes(png(bad))
                self.assertRaises(ValueError, pixels.pixels, path, 2)

    def test_predicted_bytes(self):
        self.assertEqual(pixels.predict(4, 1, 7, 8), 1)
        self.assertEqual(pixels.predict(4, 7, 2, 6), 2)
        self.assertEqual(pixels.predict(4, 2, 10, 6), 6)
        self.assertEqual(pixels.predict(3, 1, 8, 77), 4)


if __name__ == "__main__":
    unittest.main()
