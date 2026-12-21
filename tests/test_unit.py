"""Unit tests: no browser. A fake Playwright page answers the library's DOM reads.

Run with: python -m pytest tests/
"""

from __future__ import annotations

import base64
import json
import re
from urllib.parse import unquote

import pytest

from perchance import ImageGenerator, ImageResult, TextGenerator, errors
from perchance._embed import (
    IMAGE_ORIGIN,
    TEXT_ORIGIN,
    embed_failure,
    host_html,
    is_cloudflare_challenge,
    summarize,
)
from perchance.textgenerator import mark_instruction

JPEG = bytes([0xFF, 0xD8, 0xFF, 0xE0, 1, 2, 3])
JPEG_URL = "data:image/jpeg;base64," + base64.b64encode(JPEG).decode()
EMPTY_STATE = {"types": [], "done": False, "error": None, "seed": None, "text": "", "stopReason": None}


class FakeFrame:
    def __init__(self, url: str, text: str) -> None:
        self.url = url
        self._text = text

    async def evaluate(self, script: str):
        assert "innerText" in script
        return self._text


class FakePage:
    def __init__(self, origin: str = IMAGE_ORIGIN) -> None:
        self.origin = origin
        self.gotos: list[str] = []
        self.html = ""
        self.closed = False
        self.stop_requested = False
        self.states: list[dict] = []
        """Host states returned by successive reads; the last one repeats."""
        self.embed_text = ""
        self.data_url = ""
        self._reads = 0

    async def __aenter__(self) -> "FakePage":
        return self

    async def __aexit__(self, *exc) -> None:
        self.closed = True

    async def goto(self, url: str, **_) -> None:
        self.gotos.append(url)

    async def set_content(self, html: str) -> None:
        self.html = html

    async def evaluate(self, script: str):
        if "pc-state" in script and "dataset.stop" in script:
            self.stop_requested = True
            return None
        if "pc-state" in script:
            if not self.states:
                return ""
            state = self.states[min(self._reads, len(self.states) - 1)]
            self._reads += 1
            return json.dumps({**EMPTY_STATE, **state})
        if "pc-data" in script:
            return self.data_url
        raise AssertionError(f"unexpected script: {script}")

    @property
    def frames(self) -> list[FakeFrame]:
        # frames[0] is the host page: on the embed's origin too, but never the embed.
        return [
            FakeFrame(f"{self.origin}/embed", "HOST PAGE, NOT THE EMBED"),
            FakeFrame(f"{self.origin}/embed#x", self.embed_text),
        ]


class FakeContext:
    def __init__(self, page: FakePage) -> None:
        self.page = page
        self.closed = 0

    async def new_page(self) -> FakePage:
        return self.page

    async def close(self) -> None:
        self.closed += 1


def config_of(html: str) -> dict:
    match = re.search(r'<script type="application/json" id="pc-cfg">(.*?)</script>', html, re.S)
    assert match
    return json.loads(match.group(1))


def hash_of(page: FakePage) -> dict:
    return json.loads(unquote(config_of(page.html)["src"].split("#", 1)[1]))


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    async def instant(_):
        return None

    monkeypatch.setattr("perchance.imagegenerator.asyncio.sleep", instant)
    monkeypatch.setattr("perchance.textgenerator.asyncio.sleep", instant)


def image_setup(origin: str = IMAGE_ORIGIN) -> tuple[ImageGenerator, FakePage]:
    page = FakePage(origin)
    return ImageGenerator(context=FakeContext(page)), page


# --- embed host ---


def test_host_html_hosts_the_embed_on_its_origin():
    cfg = config_of(host_html("image", hash={"prompt": "a cat"}))
    assert cfg["origin"] == IMAGE_ORIGIN
    assert cfg["src"].startswith(f"{IMAGE_ORIGIN}/embed#")
    assert json.loads(unquote(cfg["src"].split("#", 1)[1])) == {"prompt": "a cat"}


def test_host_script_runs_as_page_script_with_the_encoder_host():
    # Camoucat's evaluate is an isolated world; the encoder host must run in the page's
    # own world (see _embed.py).
    html = host_html("image", hash={})
    assert re.search(r'<script type="module">[\s\S]*createHost\(\{ serverOrigin: cfg\.origin \}\)', html)
    assert "textEncoderAck" in html


def test_text_host_speaks_ai_text_plugin_protocol():
    html = host_html("text", requestId="r1", postData={"instruction": "hi"})
    cfg = config_of(html)
    assert cfg["src"] == f"{TEXT_ORIGIN}/embed"
    assert cfg["requestId"] == "r1"
    for message in ("embedIsReady", "verifyUser", "startStream", "streamKeepAlive", "stopStream"):
        assert message in html


def test_prompt_cannot_close_the_config_block():
    prompt = "</script><script>alert(1)</script>"
    html = host_html("image", hash={"prompt": prompt})
    assert html.count("</script>") == 2
    assert json.loads(unquote(config_of(html)["src"].split("#", 1)[1]))["prompt"] == prompt


def test_embed_failure_and_helpers():
    assert embed_failure("Preparing...\nFailed: text encoding refused.") == "Failed: text encoding refused."
    assert embed_failure("Failed: network busy. Retrying...") is None
    assert embed_failure("Generating...") is None
    assert is_cloudflare_challenge("Just a moment...")
    assert not is_cloudflare_challenge("Preparing...")
    assert summarize(["readyForData", "textEncoderGot", "textEncoderGot"]) == "readyForData,textEncoderGot×2"
    assert summarize([]) == "none"


# --- images ---


async def test_image_returns_the_embeds_image():
    gen, page = image_setup()
    page.states = [{}, {"types": ["readyForData"]}, {"done": True, "seed": 42}]
    page.data_url = JPEG_URL
    result = await gen.image("a cat", shape="portrait", negative_prompt="blurry", guidance_scale=9)
    assert isinstance(result, ImageResult)
    assert result.file_extension == "jpg"
    assert result.seed == 42
    assert result.size == (512, 768)
    assert result.negative_prompt == "blurry"
    assert result.guidance_scale == 9
    assert (await result.download()).getvalue() == JPEG
    assert page.gotos == [f"{IMAGE_ORIGIN}/embed"]
    assert page.closed


async def test_image_sends_text_to_image_plugin_fields():
    gen, page = image_setup()
    page.states = [{"done": True, "seed": 1}]
    page.data_url = JPEG_URL
    await gen.image("  , a cat, ", shape="landscape", negative_prompt="ugly", seed=7, guidance_scale=5)
    h = hash_of(page)
    assert h["prompt"] == "a cat"
    assert h["resolution"] == "768x512"
    assert h["negativePrompt"] == "ugly"
    assert h["seed"] == 7
    assert h["guidanceScale"] == 5
    assert h["defaultGuidanceScale"] == 7
    assert h["saveChannel"] == "ai-text-to-image-generator"
    assert h["iframeId"] == "pc-embed"


@pytest.mark.parametrize("shape,size", [("portrait", (512, 768)), ("square", (768, 768)), ("landscape", (768, 512))])
async def test_image_shapes(shape, size):
    gen, page = image_setup()
    page.states = [{"done": True}]
    page.data_url = JPEG_URL
    result = await gen.image("x", shape=shape)
    assert hash_of(page)["resolution"] == f"{size[0]}x{size[1]}"
    assert result.size == size


async def test_image_caps_prompt_at_4000_characters():
    gen, page = image_setup()
    page.states = [{"done": True}]
    page.data_url = JPEG_URL
    await gen.image("a" * 5000)
    assert len(hash_of(page)["prompt"]) == 4000


async def test_image_fails_fast_with_the_embeds_error():
    gen, page = image_setup()
    page.states = [{"types": ["readyForData", "textEncoderRequest"]}]
    page.embed_text = "Failed: text encoding refused."
    with pytest.raises(errors.AuthenticationError, match="text encoding refused.*textEncoderRequest"):
        await gen.image("a cat")
    assert page.closed


async def test_image_reports_host_errors():
    gen, page = image_setup()
    page.states = [{"done": True, "error": "encoder host failed to load: TypeError"}]
    with pytest.raises(errors.AuthenticationError, match="encoder host failed to load"):
        await gen.image("a cat")


async def test_image_times_out_with_messages_seen():
    gen, page = image_setup()
    page.states = [{"types": ["readyForData"]}]
    with pytest.raises(errors.ConnectionError, match="did not finish within .*readyForData"):
        await gen.image("a cat", timeout=0.01)
    assert page.closed


async def test_image_rejects_bad_input_before_opening_a_page():
    gen, page = image_setup()
    with pytest.raises(ValueError, match="Invalid shape"):
        await gen.image("a cat", shape="wide")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="Prompt is empty"):
        await gen.image(" , ")
    assert page.gotos == []


async def test_save_writes_the_image(tmp_path):
    result = ImageResult(
        image_id="abc", file_extension="jpg", seed=1, prompt="p", width=1, height=1,
        guidance_scale=7, negative_prompt=None, maybe_nsfw=False, data_url=JPEG_URL,
    )
    path = await result.save(str(tmp_path / "out" / "img.jpg"))
    assert open(path, "rb").read() == JPEG
    assert str(result) == "abc.jpg"


async def test_download_rejects_malformed_data_url():
    result = ImageResult(
        image_id="abc", file_extension="jpg", seed=1, prompt="p", width=1, height=1,
        guidance_scale=7, negative_prompt=None, maybe_nsfw=False, data_url="garbage",
    )
    with pytest.raises(errors.ConnectionError):
        await result.download()


async def test_injected_context_is_not_closed():
    gen, page = image_setup()
    context = gen._context
    await gen.close()
    await gen.close()
    assert context.closed == 0


# --- text ---


def text_setup() -> tuple[TextGenerator, FakePage]:
    page = FakePage(TEXT_ORIGIN)
    return TextGenerator(context=FakeContext(page)), page


def test_mark_instruction_like_ai_text_plugin():
    assert mark_instruction("write a poem") == "write\u00a0a poem"
    assert mark_instruction("hello") == "hello\u00a0"
    assert mark_instruction("") == "\u00a0"


async def test_stream_yields_new_text_then_ends():
    gen, page = text_setup()
    page.states = [{}, {"text": "Hel"}, {"text": "Hello"}, {"text": "Hello there", "done": True}]
    pieces = [p async for p in gen.stream("say hi", stop_sequences=["\n"])]
    assert pieces == ["Hel", "lo", " there"]
    assert not page.stop_requested
    assert page.closed
    assert not gen.is_running()
    cfg = config_of(page.html)
    assert cfg["postData"]["instruction"] == "say\u00a0hi"
    assert cfg["postData"]["stopSequences"] == ["\n"]
    assert cfg["postData"]["generatorName"] == "ai-text-generator"


async def test_text_joins_the_stream():
    gen, page = text_setup()
    page.states = [{"text": "a"}, {"text": "ab", "done": True}]
    assert await gen.text("x") == "ab"


async def test_breaking_early_stops_the_servers_job():
    gen, page = text_setup()
    page.states = [{"text": "one"}, {"text": "one two"}]
    stream = gen.stream("x")
    async for _ in stream:
        break
    await stream.aclose()
    assert page.stop_requested
    assert page.closed


async def test_stream_error_from_the_embed():
    gen, page = text_setup()
    page.states = [{"types": ["embedIsReady", "streamError"], "done": True, "error": "previous_request_stuck"}]
    with pytest.raises(errors.PerchanceError, match="previous_request_stuck"):
        await gen.text("x")


async def test_stream_times_out_when_nothing_arrives():
    gen, page = text_setup()
    page.states = [{"types": ["embedIsReady"]}]
    with pytest.raises(errors.ConnectionError, match="sent nothing"):
        await gen.text("x", timeout=0.01)
    assert page.stop_requested
