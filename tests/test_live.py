"""Live tests: a real Camoucat browser against Perchance's servers.

Skipped unless PERCHANCE_E2E=1. Needs ``python -m camoucat fetch`` and network access.
PERCHANCE_HEADLESS=false|virtual runs headed or under Xvfb (default: headless).

    PERCHANCE_E2E=1 python -m pytest tests/test_live.py -v
"""

from __future__ import annotations

import os
import struct

import pytest

from perchance import ImageGenerator, TextGenerator

pytestmark = pytest.mark.skipif(os.environ.get("PERCHANCE_E2E") != "1", reason="set PERCHANCE_E2E=1")

_headless_env = os.environ.get("PERCHANCE_HEADLESS", "true")
HEADLESS = {"false": False, "virtual": "virtual"}.get(_headless_env, True)


def image_size(data: bytes) -> tuple[int, int]:
    """Width and height from a JPEG's SOF header, PNG's IHDR or WebP's VP8 header."""
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return struct.unpack(">II", data[16:24])
    if data[:4] == b"RIFF" and data[12:16] == b"VP8 ":
        w, h = struct.unpack("<HH", data[26:30])
        return w & 0x3FFF, h & 0x3FFF
    if data[:2] == b"\xff\xd8":
        i = 2
        while i + 9 < len(data):
            if data[i] != 0xFF:
                i += 1
                continue
            marker = data[i + 1]
            if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
                h, w = struct.unpack(">HH", data[i + 5 : i + 9])
                return w, h
            i += 2 + struct.unpack(">H", data[i + 2 : i + 4])[0]
    raise ValueError(f"unknown image format ({data[:4].hex()})")


async def test_images_shapes_seed_and_negative_prompt():
    async with ImageGenerator(headless=HEADLESS) as gen:
        for shape, size in (("portrait", (512, 768)), ("square", (768, 768)), ("landscape", (768, 512))):
            result = await gen.image("a red fox in a snowy forest, watercolor", shape=shape)
            data = (await result.download()).getvalue()
            assert image_size(data) == size
            assert result.size == size

        options = dict(shape="square", negative_prompt="people, text, watermark", seed=123456, guidance_scale=9)
        a = await gen.image("a lighthouse on a cliff at dusk", **options)
        b = await gen.image("a lighthouse on a cliff at dusk", **options)
        assert a.seed == 123456
        assert a.negative_prompt == "people, text, watermark"
        da, db = (await a.download()).getvalue(), (await b.download()).getvalue()
        # The same prompt, seed and settings give the same picture (allowing for re-encoding).
        assert abs(len(da) - len(db)) / len(da) < 0.02, (len(da), len(db))


async def test_text_streams_and_honours_stop_sequences():
    async with TextGenerator(headless=HEADLESS) as gen:
        pieces = [p async for p in gen.stream("Write two short sentences about the sea.")]
        assert len("".join(pieces).strip()) > 20
        word = await gen.text("Reply with only the word: banana", stop_sequences=["\n"])
        assert word.strip().lower().rstrip(".") == "banana"
