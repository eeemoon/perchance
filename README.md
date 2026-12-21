# perchance
[![pypi](https://img.shields.io/pypi/v/perchance)](https://pypi.org/project/perchance)
[![python](https://img.shields.io/badge/python-3.11-blue)](https://www.python.org/downloads)
[![BuyMeACoffee](https://img.shields.io/badge/support-yellow)](https://www.buymeacoffee.com/eeemoon)

Unofficial Python API for [Perchance](https://perchance.org).

## Installation
To install this module, run the following commands:
```
pip install perchance
python -m camoucat fetch
```
The second command downloads the [Camoucat](https://github.com/daijro/camoucat) browser
(an anti-detect Firefox build, formerly Camoufox) that Perchance's verification needs.

## Examples
### Text generation
```python
import asyncio
from perchance import TextGenerator

async def main():
    async with TextGenerator() as gen:
        prompt = "How far is the Moon?"

        async for chunk in gen.stream(prompt):
            print(chunk, end='')

asyncio.run(main())
```

### Image generation
```python
import asyncio
from PIL import Image
from perchance import ImageGenerator

async def main():
    async with ImageGenerator() as gen:
        prompt = "Fantasy landscape"

        result = await gen.image(prompt, shape='landscape')
        binary = await result.download()
        image = Image.open(binary)
        image.show()

asyncio.run(main())
```

`image()` also takes `negative_prompt`, `seed` (`-1` for random; `result.seed` is the one
used), `guidance_scale` and `timeout`. `result.save(filename)` writes the image to disk.

### Browser options
Both generators accept `headless` (`True` by default, `False` for a window, `"virtual"`
for Xvfb) and any [Camoucat launch option](https://github.com/daijro/camoucat), e.g.
`proxy`. `geoip` is on by default so the browser's timezone and locale match its IP.
To reuse your own Playwright browser context, pass `context=...`.

Set `PERCHANCE_DEBUG=1` to print the image embed's progress every 10 seconds.

## How it works
Perchance only generates through its official embeds
(`image-generation.perchance.org/embed`, `text-generation.perchance.org/embed`). An embed
verifies the browser itself (Cloudflare, Turnstile, a key bound to its own browser id),
calls `/api/generate`, and talks to its parent page over `postMessage`. Since late 2026
the image server also requires every prompt to be encoded in the browser by that parent
page (`text_encoding_required` otherwise), so calling the API directly no longer works.

This library opens a small parent page that speaks the same protocol as Perchance's own
`text-to-image-plugin` and `ai-text-plugin`: it runs Perchance's prompt encoder for image
embeds, and starts and keeps alive text streams. Everything the server checks stays the
embed's job, so Perchance's own client code absorbs most protocol changes. The first
image after the browser starts takes about 25-40 seconds (the prompt encoder downloads
once); later ones about 10 seconds.

## Tests
```
pip install pytest pytest-asyncio
python -m pytest tests/                                  # unit tests, no browser
PERCHANCE_E2E=1 python -m pytest tests/test_live.py -v   # live: shapes, seed, text
```
