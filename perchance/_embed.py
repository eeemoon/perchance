"""Host page for Perchance's official generation embeds.

Perchance generates only through its embeds (``image-generation.perchance.org/embed``,
``text-generation.perchance.org/embed``): each one verifies the browser (Cloudflare,
Turnstile, a userKey bound to its own browser id), calls ``/api/generate`` itself, and
talks to its *parent* page over ``postMessage``. On perchance.org that parent is a
generator using ``text-to-image-plugin`` or ``ai-text-plugin``. This module builds a
stand-in parent that speaks the same protocol as those plugins, so everything the
server checks (ad codes, version tokens, prompt encoding, tickets, browser ids) stays
the embed's job.

Why the host script is part of the page's HTML and not ``page.evaluate``:
Camoucat runs ``evaluate`` in an isolated world (a separate JS realm, so pages can't
see the automation). Data the embed posts then belongs to the page's realm, and the
official encoder host checks ``x instanceof ArrayBuffer``, which is false across
realms: every prompt encoding failed with "files: bad answer" and the server answered
``text_encoding_required``. A ``<script>`` in the page runs in the page's own world,
like the real plugins; Python reads the host's state from the DOM, which both worlds
share.
"""

from __future__ import annotations

import json
import re
from typing import Any, Literal, TypedDict
from urllib.parse import quote

from playwright.async_api import Page

IMAGE_ORIGIN = "https://image-generation.perchance.org"
TEXT_ORIGIN = "https://text-generation.perchance.org"


class HostState(TypedDict):
    """State the host script publishes in ``#pc-state``."""

    types: list[str]
    """Message types received from the embed, in order (capped), for error reports."""
    done: bool
    error: str | None
    """Terminal error: an embed stream error status, or the encoder host failing to load."""
    seed: int | None
    """image: the seed the server used."""
    text: str
    """text: the text streamed so far."""
    stopReason: str | None
    """text: why the stream stopped, when the server says."""


# Plain browser JS, the same script as the TypeScript version of this library. Kept in
# step with perchance.org/text-to-image-plugin (installTextEncoder, generateImage) and
# perchance.org/ai-text-plugin (getAiTextPluginEmbed, streamTextFromIframe).
HOST_SCRIPT = r"""
const cfg = JSON.parse(document.getElementById("pc-cfg").textContent);
const out = document.getElementById("pc-state");
const data = document.getElementById("pc-data");
const st = { types: [], done: false, error: null, seed: null, text: "", stopReason: null };
const sync = () => { out.textContent = JSON.stringify(st); };
const frame = document.createElement("iframe");
frame.id = "pc-embed";
frame.style.cssText = "position:fixed;inset:0;width:100%;height:100%;border:0";
const toEmbed = (message) => { try { frame.contentWindow.postMessage(message, cfg.origin); } catch (e) {} };
const finish = (error) => { if (st.done) return; st.done = true; if (error) st.error = String(error).slice(0, 300); sync(); };

// Image embeds ask their parent to encode the prompt (textEncoderRequest); the parent
// runs Perchance's encoder host (/text-encoder/host.js), which fetches the encoder's code
// and files from the embed. Same steps as text-to-image-plugin's installTextEncoder.
const enc = { host: null, loading: false, tries: 0, waiting: [] };
const encFail = (event) => {
  try { event.source.postMessage({ type: "textEncoderResult", key: event.data.key, error: "host_load" }, cfg.origin); } catch (e) {}
};
const loadEncoder = () => {
  if (enc.host || enc.loading) return;
  enc.loading = true;
  import(cfg.origin + "/text-encoder/host.js?cloudflareCacheEverything=true" + (enc.tries ? "&try=" + enc.tries : ""))
    .then((m) => {
      enc.host = m.createHost({ serverOrigin: cfg.origin });
      for (const event of enc.waiting.splice(0)) enc.host.receive(event, true);
    })
    .catch((err) => {
      enc.loading = false;
      if (++enc.tries < 3) return setTimeout(loadEncoder, enc.tries === 1 ? 4000 : 20000);
      for (const event of enc.waiting.splice(0)) encFail(event);
      finish("encoder host failed to load: " + err);
    });
};

// Text embeds: verifyUser once ready, then one stream with keep-alives (the embed drops a
// request without them), re-sent once if a reloaded embed forgot it.
let started = false, resent = false, keepAlive = 0;
const startStream = () => toEmbed({ type: "startStream", url: cfg.origin + "/api/generate", postData: cfg.postData, requestId: cfg.requestId, perchanceGeneratorOrigin: location.origin });

window.addEventListener("message", (event) => {
  const m = event.data;
  if (event.origin !== cfg.origin || !m || typeof m !== "object" || !event.source) return;
  if (typeof m.type === "string" && st.types.length < 200) st.types.push(m.type);
  if (cfg.kind === "image") {
    if (m.type === "finished" && typeof m.dataUrl === "string") {
      data.value = m.dataUrl;
      st.seed = typeof m.seedUsed === "number" ? m.seedUsed : null;
      finish(null);
    }
    if (enc.host) enc.host.receive(event);
    else if (m.type === "textEncoderRequest" && typeof m.key === "string" && enc.waiting.length < 256) {
      event.source.postMessage({ type: "textEncoderAck", key: m.key }, cfg.origin);
      enc.waiting.push(event);
      loadEncoder();
    }
  } else {
    if (m.type === "embedIsReady" && !started) {
      started = true;
      toEmbed({ type: "verifyUser" });
      startStream();
      keepAlive = setInterval(() => {
        if (st.done) return clearInterval(keepAlive);
        if (out.dataset.stop === "1") { toEmbed({ type: "stopStream", requestId: cfg.requestId }); return finish("stopped"); }
        toEmbed({ type: "streamKeepAlive", requestId: cfg.requestId });
      }, 800);
    }
    if (m.requestId === cfg.requestId) {
      if (m.type === "streamData" && m.value && typeof m.value.text === "string") {
        st.text += m.value.text;
        if (m.value.stopReason) st.stopReason = String(m.value.stopReason);
        if (m.value.final) finish(null);
      } else if (m.type === "streamEnd") {
        finish(null);
      } else if (m.type === "streamError") {
        if (m.status === "unknown_request_id" && !resent && !st.text) { resent = true; setTimeout(startStream, 1000); }
        else finish(m.status || "stream_error");
      }
    }
  }
  sync();
});

frame.src = cfg.src;
document.body.appendChild(frame);
sync();
"""


def _script_json(value: Any) -> str:
    """JSON for a ``<script type="application/json">`` block: it cannot close the tag."""
    return json.dumps(value, ensure_ascii=False).replace("<", "\\u003c")


def _encode_hash(value: dict[str, Any]) -> str:
    """The embed's URL hash, as ``encodeURIComponent(JSON.stringify(value))``."""
    return quote(json.dumps(value, ensure_ascii=False, separators=(",", ":")), safe="-_.!~*'()")


def host_html(kind: Literal["image", "text"], **config: Any) -> str:
    """The host page for one generation.

    image: ``hash`` is the embed's URL hash payload (text-to-image-plugin's urlHashData).
    text: ``requestId`` and ``postData`` (ai-text-plugin's /api/generate fields).
    """
    origin = IMAGE_ORIGIN if kind == "image" else TEXT_ORIGIN
    if kind == "image":
        src = f"{origin}/embed#{_encode_hash(config['hash'])}"
    else:
        src = f"{origin}/embed"
    cfg = {"kind": kind, **config, "origin": origin, "src": src}
    return (
        "<!doctype html><html><head><meta charset='utf-8'><title>perchance</title></head>"
        "<body style='margin:0'>"
        f'<script type="application/json" id="pc-cfg">{_script_json(cfg)}</script>'
        "<output id='pc-state' hidden></output><textarea id='pc-data' hidden></textarea>"
        f'<script type="module">{HOST_SCRIPT}</script>'
        "</body></html>"
    )


async def open_embed_host(page: Page, kind: Literal["image", "text"], **config: Any) -> None:
    """Open the host page for one generation on ``page``.

    The page first loads the embed's origin top-level: the embed verifies there
    (Cloudflare clearance, Turnstile, userKey in this context's storage), and the host
    page then lives on that same origin (``set_content`` keeps the URL), so the embed
    accepts its messages (it only talks to ``*.perchance.org`` parents).
    """
    origin = IMAGE_ORIGIN if kind == "image" else TEXT_ORIGIN
    try:
        await page.goto(f"{origin}/embed", wait_until="domcontentloaded", timeout=60_000)
    except Exception:
        pass  # a challenge page is still on the right origin
    await page.set_content(host_html(kind, **config))


async def read_state(page: Page) -> HostState | None:
    try:
        raw = await page.evaluate("() => document.getElementById('pc-state')?.textContent ?? ''")
    except Exception:
        return None
    return json.loads(raw) if raw else None


async def read_image(page: Page) -> str | None:
    """image: the finished image as a data URL."""
    try:
        value = await page.evaluate("() => document.getElementById('pc-data')?.value ?? ''")
    except Exception:
        return None
    return value if value.startswith("data:") else None


async def stop_stream(page: Page) -> None:
    """text: ask the host to stop the stream (it tells the embed, then reports done)."""
    try:
        await page.evaluate(
            "() => { const el = document.getElementById('pc-state'); if (el) el.dataset.stop = '1'; }"
        )
    except Exception:
        pass


async def read_embed_text(page: Page, origin: str) -> str:
    """The embed's visible text (its status and "Failed: ..." messages)."""
    # page.frames[0] is the host page itself, which is on the embed's origin too.
    for frame in page.frames[1:]:
        if frame.url.startswith(f"{origin}/embed"):
            try:
                return await frame.evaluate("() => document.body?.innerText?.slice(0, 600) ?? ''")
            except Exception:
                return ""
    return ""


def embed_failure(text: str) -> str | None:
    """The embed's own terminal error line, e.g. "Failed: text encoding refused."."""
    match = re.search(r"Failed:[^\n]*", text)
    # "Failed: ... Retrying..." lines are transient; the embed retries itself.
    if not match or re.search("retrying", match.group(0), re.I):
        return None
    return match.group(0).strip()


def is_cloudflare_challenge(text: str) -> bool:
    """True when a page is still showing Cloudflare's managed challenge."""
    return bool(
        re.search(
            r"just a moment|un momento|einen moment|performing security verification"
            r"|verificaci[oó]n de seguridad",
            text,
            re.I,
        )
    )


def summarize(types: list[str]) -> str:
    """"a,b×12,c": message types with repeats collapsed, for error reports."""
    parts: list[str] = []
    i = 0
    while i < len(types):
        j = i
        while j < len(types) and types[j] == types[i]:
            j += 1
        parts.append(f"{types[i]}×{j - i}" if j - i > 1 else types[i])
        i = j
    return ",".join(parts) or "none"
