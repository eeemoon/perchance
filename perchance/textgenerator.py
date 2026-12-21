from __future__ import annotations

import asyncio
import random
import time
from typing import AsyncGenerator

from . import errors
from ._embed import TEXT_ORIGIN, embed_failure, open_embed_host, read_embed_text, read_state, stop_stream, summarize
from .generator import Generator

_NBSP = "\u00a0"


def mark_instruction(instruction: str) -> str:
    """ai-text-plugin marks every instruction: its first space becomes a no-break space
    (one is appended when there is no space). Sent the same way here."""
    marked = instruction.replace(" ", _NBSP, 1)
    return marked if _NBSP in marked else marked + _NBSP


class TextGenerator(Generator):
    """AI text generator.

    Runs through Perchance's official text embed, hosted by a stand-in for
    ai-text-plugin: the embed verifies the browser and streams ``/api/generate`` back
    to its parent page as streamData / streamEnd / streamError messages.
    """

    BASE_URL = "https://text-generation.perchance.org/api"

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self._lock: asyncio.Lock = asyncio.Lock()

    def is_running(self) -> bool:
        return self._lock.locked()

    async def stream(
        self,
        prompt: str,
        *,
        start_with: str | None = None,
        stop_sequences: list[str] | None = None,
        timeout: float | None = 120.0,
    ) -> AsyncGenerator[str, None]:
        """Stream generated text.

        Parameters
        ----------
        prompt: str
            The prompt to generate text from.
        start_with: str | None
            Text to start the generation with.
        stop_sequences: list[str] | None
            List of sequences to stop the generation at.
        timeout: float | None
            Longest wait for the next piece of text, in seconds (the first one also
            waits for verification and the queue). ``None`` waits indefinitely.
        """
        async with self._lock:
            context = await self._start()
            async with await context.new_page() as page:
                finished = False
                try:
                    # The request ai-text-plugin's streamTextFromIframe sends.
                    await open_embed_host(
                        page,
                        "text",
                        requestId=f"aiTextCompletion{random.randint(0, 2**30)}",
                        postData={
                            "instruction": mark_instruction(prompt),
                            "startWith": start_with or "",
                            "stopSequences": stop_sequences or [],
                            "generatorName": "ai-text-generator",
                        },
                    )
                    sent = 0
                    last_news = time.monotonic()
                    types: list[str] = []
                    while True:
                        state = await read_state(page)
                        if state:
                            types = state["types"]
                            if len(state["text"]) > sent:
                                piece = state["text"][sent:]
                                sent = len(state["text"])
                                last_news = time.monotonic()
                                yield piece
                            if state["done"]:
                                finished = True
                                if state["error"]:
                                    raise errors.PerchanceError(
                                        f"Perchance text embed: {state['error']} (messages: {summarize(types)})"
                                    )
                                return
                        failed = embed_failure(await read_embed_text(page, TEXT_ORIGIN))
                        if failed:
                            raise errors.PerchanceError(
                                f"Perchance text embed: {failed} (messages: {summarize(types)})"
                            )
                        if timeout is not None and time.monotonic() - last_news > timeout:
                            raise errors.ConnectionError(
                                f"Perchance text stream sent nothing for {timeout:.0f}s "
                                f"(messages: {summarize(types)})"
                            )
                        await asyncio.sleep(0.2)
                finally:
                    # A consumer that stops early (break, error, timeout) also stops the
                    # server's job.
                    if not finished:
                        await stop_stream(page)

    async def text(
        self,
        prompt: str,
        *,
        start_with: str | None = None,
        stop_sequences: list[str] | None = None,
        timeout: float | None = 120.0,
    ) -> str:
        """Generate text.

        Parameters
        ----------
        prompt: str
            The prompt to generate text from.
        start_with: str | None
            Text to start the generation with.
        stop_sequences: list[str] | None
            List of sequences to stop the generation at.
        timeout: float | None
            Longest wait for the next piece of text, in seconds.
        """
        result = []
        async for chunk in self.stream(
            prompt,
            start_with=start_with,
            stop_sequences=stop_sequences,
            timeout=timeout,
        ):
            result.append(chunk)
        return "".join(result)
