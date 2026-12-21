from __future__ import annotations

import asyncio
import base64
import io
import os
import re
import sys
import time
import uuid
from typing import Literal

from . import errors
from ._embed import (
    IMAGE_ORIGIN,
    embed_failure,
    is_cloudflare_challenge,
    open_embed_host,
    read_embed_text,
    read_image,
    read_state,
    summarize,
)
from .generator import Generator

_RESOLUTIONS = {
    "portrait": "512x768",
    "square": "768x768",
    "landscape": "768x512",
}
_DEFAULT_GUIDANCE_SCALE = 7.0
"""text-to-image-plugin's default."""
_MAX_PROMPT_LENGTH = 4000
"""The server uses the first 4000 characters of a prompt (text-to-image-plugin)."""
_DEBUG = os.environ.get("PERCHANCE_DEBUG", "").lower() in ("1", "true")
"""PERCHANCE_DEBUG=1: print the embed's status every 10 s to stderr."""


def _data_url_type(data_url: str) -> tuple[str, str]:
    """(mime type, file extension) of an image data URL."""
    match = re.match(r"data:([^;,]+)", data_url)
    mime = match.group(1).lower() if match else "image/jpeg"
    sub = mime.split("/")[-1]
    ext = "jpg" if sub == "jpeg" else re.sub(r"[^a-z0-9]", "", sub) or "jpg"
    return mime, ext


class ImageResult:
    """Image generation result."""

    def __init__(
        self,
        *,
        image_id: str,
        file_extension: str,
        seed: int,
        prompt: str,
        width: int,
        height: int,
        guidance_scale: float,
        negative_prompt: str | None,
        maybe_nsfw: bool,
        data_url: str,
    ) -> None:
        self.image_id: str = image_id
        """Image ID."""
        self.file_extension: str = file_extension
        """File extension."""
        self.seed: int = seed
        """Generation seed (the one the server used)."""
        self.prompt: str = prompt
        """Image prompt."""
        self.width: int = width
        """Image width."""
        self.height: int = height
        """Image height."""
        self.guidance_scale: float = guidance_scale
        """Guidance scale."""
        self.negative_prompt: str | None = negative_prompt
        """Negative prompt."""
        self.maybe_nsfw: bool = maybe_nsfw
        """Whether the image may be NSFW (the embed doesn't report it: always False)."""
        self.data_url: str = data_url
        """The image as a data URL, as the embed delivers it."""

    def __str__(self) -> str:
        return f"{self.image_id}.{self.file_extension}"

    @property
    def size(self) -> tuple[int, int]:
        """Image size as (width, height)."""
        return self.width, self.height

    async def download(self) -> io.BytesIO:
        """The image bytes. The embed delivers them inline, so this needs no network."""
        _, sep, data = self.data_url.partition(",")
        if not sep:
            raise errors.ConnectionError("Malformed image data URL")
        return io.BytesIO(base64.b64decode(data))

    async def save(self, filename: str | None = None) -> str:
        """Save the image and return the file name.

        Parameters
        ----------
        filename: str | None
            Name of the output file. Default: ``<image_id>.<file_extension>``.
        """
        file = filename or str(self)
        data = (await self.download()).getvalue()
        await asyncio.to_thread(_write_file, file, data)
        return file


def _write_file(file: str, data: bytes) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(file)), exist_ok=True)
    with open(file, "wb") as f:
        f.write(data)


class ImageGenerator(Generator):
    """AI image generator.

    Runs through Perchance's official image embed, hosted by a stand-in for
    text-to-image-plugin. Since late 2026 the server requires every prompt to be
    encoded in the browser by the embed's parent page (``text_encoding_required``
    otherwise); the host page runs Perchance's own encoder for that.
    """

    BASE_URL = "https://image-generation.perchance.org/api"

    async def image(
        self,
        prompt: str,
        *,
        negative_prompt: str | None = None,
        seed: int = -1,
        shape: Literal["portrait", "square", "landscape"] = "square",
        guidance_scale: float = _DEFAULT_GUIDANCE_SCALE,
        timeout: float = 240.0,
    ) -> ImageResult:
        """
        Generate image.

        Parameters
        ----------
        prompt: str
            Image description.
        negative_prompt: str | None
            Things you do NOT want to see in the image.
        seed: int
            Generation seed; ``-1`` for random (the result's ``seed`` is the one used).
        shape: str
            Image shape. Can be either `portrait`, `square` or `landscape`.
        guidance_scale: float
            Accuracy of the prompt in range `1-30`.
        timeout: float
            Overall deadline in seconds.
        """
        resolution = _RESOLUTIONS.get(shape)
        if resolution is None:
            raise ValueError(f"Invalid shape: {shape}")
        clean_prompt = prompt.strip(" ,")[:_MAX_PROMPT_LENGTH]
        if not clean_prompt:
            raise ValueError("Prompt is empty")
        width, height = (int(n) for n in resolution.split("x"))
        request_id = str(uuid.uuid4())

        context = await self._start()
        async with await context.new_page() as page:
            # The fields text-to-image-plugin puts in the embed's URL hash.
            await open_embed_host(
                page,
                "image",
                hash={
                    "saveChannel": "ai-text-to-image-generator",
                    "prompt": clean_prompt,
                    "seed": seed,
                    "resolution": resolution,
                    "guidanceScale": guidance_scale,
                    "defaultGuidanceScale": _DEFAULT_GUIDANCE_SCALE,
                    "negativePrompt": negative_prompt or "",
                    "requestId": request_id,
                    "iframeId": "pc-embed",
                    "hideGalleryButtons": True,
                },
            )

            started = time.monotonic()
            last_debug = 0.0
            challenge_seen = False
            types: list[str] = []
            while time.monotonic() - started < timeout:
                state = await read_state(page)
                if state:
                    types = state["types"]
                if state and state["done"]:
                    if state["error"]:
                        raise errors.AuthenticationError(f"Perchance image embed: {state['error']}")
                    data_url = await read_image(page)
                    if not data_url:
                        raise errors.ConnectionError("Perchance image embed finished without image data")
                    return ImageResult(
                        image_id=request_id,
                        file_extension=_data_url_type(data_url)[1],
                        seed=state["seed"] if state["seed"] is not None else seed,
                        prompt=clean_prompt,
                        width=width,
                        height=height,
                        guidance_scale=guidance_scale,
                        negative_prompt=negative_prompt,
                        maybe_nsfw=False,
                        data_url=data_url,
                    )

                text = await read_embed_text(page, IMAGE_ORIGIN)
                challenge_seen = challenge_seen or is_cloudflare_challenge(text)
                if _DEBUG and time.monotonic() - last_debug >= 10:
                    last_debug = time.monotonic()
                    status = " ".join(text.split())[:160] or "(no text)"
                    print(
                        f"[perchance] {time.monotonic() - started:.0f}s image embed: {status} "
                        f"| messages: {summarize(types)}",
                        file=sys.stderr,
                    )
                # The embed reports its terminal errors in its page text ("Failed: text
                # encoding refused.", ...): fail now with its own words, not at the deadline.
                failed = embed_failure(text)
                if failed:
                    raise errors.AuthenticationError(
                        f"Perchance image embed: {failed} (messages: {summarize(types)})"
                    )
                await asyncio.sleep(1)

        if challenge_seen:
            raise errors.AuthenticationError(
                f"Cloudflare's challenge on the image embed did not clear within {timeout:.0f}s "
                "(IP or browser fingerprint flagged)"
            )
        raise errors.ConnectionError(
            f"Perchance image embed did not finish within {timeout:.0f}s (messages: {summarize(types)})"
        )
