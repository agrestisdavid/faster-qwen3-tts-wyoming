from __future__ import annotations

import asyncio
from types import SimpleNamespace

import wyoming_qwen3_tts.handler as handler_module
from wyoming.audio import AudioStart, AudioStop
from wyoming_qwen3_tts.__main__ import configured_speaker, language_code
from wyoming_qwen3_tts.handler import (
    Qwen3TtsEventHandler,
    aligned_pcm16,
    normalize_text,
    pop_complete_phrases,
)


async def _chunks(parts: list[bytes]):
    for part in parts:
        yield part


def test_normalize_text() -> None:
    assert normalize_text("  Hallo\n\nWelt.  ") == "Hallo Welt."
    assert normalize_text("\x00") == ""


def test_pop_complete_phrases_keeps_incomplete_suffix() -> None:
    phrases, remainder = pop_complete_phrases(
        "Das Licht ist an. Die Temperatur betr\u00e4gt 21"
    )

    assert phrases == ["Das Licht ist an."]
    assert remainder == "Die Temperatur betr\u00e4gt 21"


def test_pop_complete_phrases_flushes_long_text_at_word_boundary() -> None:
    phrases, remainder = pop_complete_phrases(
        "eins zwei drei vier f\u00fcnf sechs",
        max_chars=20,
    )

    assert phrases == ["eins zwei drei vier"]
    assert remainder == "f\u00fcnf sechs"


def test_aligned_pcm16_keeps_samples_intact() -> None:
    async def collect() -> list[bytes]:
        return [chunk async for chunk in aligned_pcm16(_chunks([b"\x01", b"\x02\x03", b"\x04"]))]

    assert asyncio.run(collect()) == [b"\x01\x02", b"\x03\x04"]


def test_aligned_pcm16_rejects_trailing_byte() -> None:
    async def collect() -> None:
        async for _chunk in aligned_pcm16(_chunks([b"\x01"])):
            pass

    try:
        asyncio.run(collect())
    except RuntimeError as err:
        assert "incomplete PCM16" in str(err)
    else:
        raise AssertionError("expected an incomplete PCM16 error")


def test_phrase_stream_starts_before_stop_and_has_one_audio_envelope(monkeypatch) -> None:
    requests: list[str] = []
    events = []

    class Response:
        headers = {"x-audio-sample-rate": "24000"}

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        def raise_for_status(self) -> None:
            return None

        async def aiter_bytes(self):
            yield b"\x00\x00\x01\x00"

    class Client:
        def __init__(self, *, timeout):
            self.timeout = timeout

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

        def stream(self, _method, _url, *, json):
            requests.append(json["input"])
            return Response()

    async def run() -> None:
        monkeypatch.setattr(handler_module.httpx, "AsyncClient", Client)
        instance = object.__new__(Qwen3TtsEventHandler)
        instance.cli_args = SimpleNamespace(
            speaker="sohee",
            voice_name="qwen3-realtime-de",
            language="German",
            instruct="",
            connect_timeout=1.0,
            response_timeout=1.0,
            sample_rate=24000,
            qwen_url="http://qwen/v1/audio/speech",
        )

        async def write_event(event) -> None:
            events.append(event)

        instance.write_event = write_event
        queue: asyncio.Queue[str | object] = asyncio.Queue()
        task = asyncio.create_task(instance._handle_stream(queue, None))
        await queue.put("Erster Satz.")
        for _ in range(20):
            if requests:
                break
            await asyncio.sleep(0)
        assert requests == ["Erster Satz."]
        assert not task.done()

        await queue.put("Zweiter Satz.")
        await queue.put(handler_module._STREAM_END)
        await task

    asyncio.run(run())
    assert requests == ["Erster Satz.", "Zweiter Satz."]
    assert sum(AudioStart.is_type(event.type) for event in events) == 1
    assert sum(AudioStop.is_type(event.type) for event in events) == 1


def test_language_code_follows_configured_synthesis_language(monkeypatch) -> None:
    monkeypatch.delenv("TTS_LANGUAGE_CODE", raising=False)

    assert language_code("english") == "en"
    assert language_code("German") == "de"
    assert language_code("spanish") == "es"


def test_language_code_allows_explicit_override(monkeypatch) -> None:
    monkeypatch.setenv("TTS_LANGUAGE_CODE", "en-GB")

    assert language_code("english") == "en-GB"


def test_configured_speaker_follows_unraid_default(monkeypatch) -> None:
    monkeypatch.delenv("WYOMING_TTS_SPEAKER", raising=False)
    monkeypatch.delenv("QWEN3_TTS_SPEAKER", raising=False)
    monkeypatch.setenv("QWEN3_TTS_DEFAULT_VOICE", "dylan")

    assert configured_speaker() == "dylan"


def test_configured_speaker_preserves_explicit_wyoming_override(monkeypatch) -> None:
    monkeypatch.setenv("QWEN3_TTS_DEFAULT_VOICE", "dylan")
    monkeypatch.setenv("WYOMING_TTS_SPEAKER", "ryan")

    assert configured_speaker() == "ryan"


def test_ha_voice_identifier_uses_configured_speaker() -> None:
    instance = object.__new__(Qwen3TtsEventHandler)
    instance.cli_args = SimpleNamespace(
        speaker="dylan",
        voice_name="qwen3-realtime-de",
    )

    assert instance._speaker_from_voice(None) == "dylan"
    assert (
        instance._speaker_from_voice(
            SimpleNamespace(name="qwen3-realtime-de", speaker=None)
        )
        == "dylan"
    )


def test_explicit_wyoming_speaker_or_voice_overrides_default() -> None:
    instance = object.__new__(Qwen3TtsEventHandler)
    instance.cli_args = SimpleNamespace(
        speaker="dylan",
        voice_name="qwen3-realtime-de",
    )

    assert (
        instance._speaker_from_voice(
            SimpleNamespace(name="qwen3-realtime-de", speaker="sohee")
        )
        == "sohee"
    )
    assert (
        instance._speaker_from_voice(SimpleNamespace(name="ryan", speaker=None))
        == "ryan"
    )
