from __future__ import annotations

import asyncio
from typing import Any, Literal, Self

from camoucat.async_api import AsyncCamoucat
from playwright.async_api import Browser, BrowserContext


class Generator:
    """Base class: owns a Camoucat browser (the anti-detect Firefox build formerly
    called Camoufox), launched on first use.

    Perchance only generates through its official embeds, which verify the browser
    themselves and need a parent page that speaks their protocol (see ``_embed``).

    Parameters
    ----------
    headless: bool | "virtual"
        ``True`` (default) runs headless, ``False`` headed, ``"virtual"`` under Xvfb.
    context: BrowserContext | None
        Use an existing Playwright context (e.g. your own Camoucat browser) instead of
        launching one. It is not closed by :meth:`close`.
    **launch_options
        Passed to ``AsyncCamoucat`` (``proxy``, ``os``, ``geoip``, ...).
    """

    def __init__(
        self,
        *,
        headless: bool | Literal["virtual"] = True,
        context: BrowserContext | None = None,
        **launch_options: Any,
    ) -> None:
        super().__init__()
        self._launch_options: dict[str, Any] = {
            "headless": headless,
            # Match timezone/locale/geolocation to the egress IP; a fingerprint that
            # claims another country than the IP is an easy Cloudflare flag.
            "geoip": True,
            "humanize": True,
            # Keep the HTTP cache: Perchance's prompt encoder (ONNX model + runtime,
            # several MB) is fetched for every image otherwise.
            "enable_cache": True,
            # Let the host page and the embed/Turnstile iframes talk across origins.
            "disable_coop": True,
            "i_know_what_im_doing": True,
            **launch_options,
        }
        self._camoucat: AsyncCamoucat | None = None
        self._browser: Browser | None = None
        self._context: BrowserContext | None = context
        self._owns_context = context is None
        self._start_lock = asyncio.Lock()

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, exc_type, exc_value, traceback) -> None:
        await self.close()

    async def _start(self) -> BrowserContext:
        """Launch Camoucat if it isn't running, and return the browser context."""
        async with self._start_lock:
            if self._context is not None:
                return self._context
            camoucat = AsyncCamoucat(**self._launch_options)
            browser = await camoucat.__aenter__()
            try:
                self._context = await browser.new_context()
            except BaseException:
                await camoucat.__aexit__(None, None, None)
                raise
            self._camoucat, self._browser = camoucat, browser
            return self._context

    async def close(self) -> None:
        """Close the browser (if this generator launched it) and release resources."""
        context, camoucat = self._context, self._camoucat
        self._camoucat = self._browser = None
        if not self._owns_context:
            return
        self._context = None
        if context is not None:
            try:
                await context.close()
            except Exception:
                pass
        if camoucat is not None:
            try:
                await camoucat.__aexit__(None, None, None)
            except Exception:
                pass
