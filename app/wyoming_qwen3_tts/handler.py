from __future__ import annotations

import argparse
import asyncio
import logging
import re
from collections.abc import AsyncIterator
from contextlib import suppress

import httpx
from wyoming.audio import AudioChunk, AudioStart, AudioStop
from wyoming.error import Error
from wyoming.event import Event
from wyoming.info import Describe, Info
from wyoming.server import AsyncEventHandler
from wyoming.tts import (
    Synthesize,
    SynthesizeChunk,
    SynthesizeStart,
    SynthesizeStop,
    SynthesizeStopped,
)

LOGGER = logging.getLogger(__name__)
_STREAM_END = object()
_PHRASE_BOUNDARY = re.compile(r"(?:[.!?;:\u2026]+[\"'\u00bb\u201d)\]]*(?=\s|$)|\n+)")


def normalize_text(text: str | None) -> str:
    return " ".join((text or "").replace("\x00", "").split())


def pop_complete_phrases(text: str, *, max_chars: int = 240) -> tuple[list[str], str]:
    """Return speakable phrases and the still-incomplete suffix."""
    phrases: list[str] = []
    remainder = text.replace("\x00", "")

    while remainder:
        match = _PHRASE_BOUNDARY.search(remainder)
        if match is not None:
            phrase = normalize_text(remainder[: match.end()])
            remainder = remainder[match.end() :].lstrip()
            if phrase:
                phrases.append(phrase)
            continue

        if len(remainder) < max_chars:
            break

        split_at = remainder.rfind(" ", 0, max_chars + 1)
        if split_at < max_chars // 2:
            split_at = max_chars
        phrase = normalize_text(remainder[:split_at])
        remainder = remainder[split_at:].lstrip()
        if phrase:
            phrases.append(phrase)

    return phrases, remainder


async def aligned_pcm16(chunks: AsyncIterator[bytes]) -> AsyncIterator[bytes]:
    pending = b""
    async for chunk in chunks:
        if not chunk:
            continue
        data = pending + chunk
        aligned_size = len(data) - (len(data) % 2)
        if aligned_size:
            yield data[:aligned_size]
        pending = data[aligned_size:]

    if pending:
        raise RuntimeError("Qwen3-TTS returned an incomplete PCM16 sample")


class Qwen3TtsEventHandler(AsyncEventHandler):
    def __init__(
        self,
        wyoming_info: Info,
        cli_args: argparse.Namespace,
        *args,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.wyoming_info_event = wyoming_info.event()
        self.cli_args = cli_args
        self.is_streaming = False
        self._stream_voice = None
        self._stream_buffer = ""
        self._stream_queue: asyncio.Queue[str | object] | None = None
        self._stream_task: asyncio.Task[None] | None = None

    async def handle_event(self, event: Event) -> bool:
        if Describe.is_type(event.type):
            await self.write_event(self.wyoming_info_event)
            return True

        try:
            if Synthesize.is_type(event.type):
                if self.is_streaming:
                    return True
                synthesize = Synthesize.from_event(event)
                await self._handle_text(synthesize.text, synthesize.voice)
                return True

            if SynthesizeStart.is_type(event.type):
                if self.is_streaming:
                    raise RuntimeError("a streaming synthesis is already active")
                start = SynthesizeStart.from_event(event)
                self.is_streaming = True
                self._stream_voice = start.voice
                self._stream_buffer = ""
                self._stream_queue = asyncio.Queue()
                self._stream_task = asyncio.create_task(
                    self._handle_stream(self._stream_queue, start.voice),
                    name="wyoming-qwen3-tts-stream",
                )
                return True

            if SynthesizeChunk.is_type(event.type):
                if not self.is_streaming or self._stream_queue is None:
                    raise RuntimeError("received SynthesizeChunk without SynthesizeStart")
                assert self._stream_task is not None
                if self._stream_task.done():
                    await self._stream_task
                chunk = SynthesizeChunk.from_event(event)
                self._stream_buffer += chunk.text
                phrases, self._stream_buffer = pop_complete_phrases(self._stream_buffer)
                for phrase in phrases:
                    self._stream_queue.put_nowait(phrase)
                return True

            if SynthesizeStop.is_type(event.type):
                if not self.is_streaming:
                    raise RuntimeError("received SynthesizeStop without SynthesizeStart")
                assert self._stream_queue is not None
                assert self._stream_task is not None
                final_phrase = normalize_text(self._stream_buffer)
                if final_phrase:
                    self._stream_queue.put_nowait(final_phrase)
                self._stream_queue.put_nowait(_STREAM_END)
                await self._stream_task
                await self.write_event(SynthesizeStopped().event())
                self._clear_stream_state()
                return True

            return True
        except Exception as err:
            LOGGER.exception("Wyoming Qwen3-TTS synthesis failed")
            await self._cancel_stream()
            await self.write_event(
                Error(text=str(err), code=err.__class__.__name__).event()
            )
            return False

    async def disconnect(self) -> None:
        await self._cancel_stream()

    def _clear_stream_state(self) -> None:
        self.is_streaming = False
        self._stream_voice = None
        self._stream_buffer = ""
        self._stream_queue = None
        self._stream_task = None

    async def _cancel_stream(self) -> None:
        task = self._stream_task
        self._clear_stream_state()
        if task is not None and not task.done():
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task
        elif task is not None:
            with suppress(asyncio.CancelledError, Exception):
                await task

    def _speaker_from_voice(self, voice) -> str:
        if voice is None:
            return self.cli_args.speaker

        speaker: str | None = getattr(voice, "speaker", None)
        if speaker:
            return speaker

        voice_name: str | None = getattr(voice, "name", None)
        if voice_name and voice_name != self.cli_args.voice_name:
            return voice_name

        return self.cli_args.speaker

    def _payload(self, text: str, speaker: str) -> dict[str, object]:
        return {
            "model": "tts-1",
            "input": text,
            "voice": speaker,
            "language": self.cli_args.language,
            "instruct": self.cli_args.instruct,
            "response_format": "pcm",
            "stream": True,
        }

    async def _single_phrase(self, text: str) -> AsyncIterator[str]:
        yield text

    async def _queued_phrases(
        self,
        queue: asyncio.Queue[str | object],
    ) -> AsyncIterator[str]:
        while True:
            item = await queue.get()
            if item is _STREAM_END:
                return
            assert isinstance(item, str)
            yield item

    async def _handle_stream(
        self,
        queue: asyncio.Queue[str | object],
        voice,
    ) -> None:
        await self._synthesize_phrases(self._queued_phrases(queue), voice)

    async def _handle_text(self, text: str, voice) -> None:
        clean_text = normalize_text(text)
        if not clean_text:
            raise ValueError("TTS text is empty")
        await self._synthesize_phrases(self._single_phrase(clean_text), voice)

    async def _synthesize_phrases(
        self,
        phrases: AsyncIterator[str],
        voice,
    ) -> None:
        speaker = self._speaker_from_voice(voice)
        timeout = httpx.Timeout(
            connect=self.cli_args.connect_timeout,
            read=self.cli_args.response_timeout,
            write=self.cli_args.connect_timeout,
            pool=self.cli_args.connect_timeout,
        )
        audio_started = False
        sample_rate = self.cli_args.sample_rate
        total_characters = 0

        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                async for phrase in phrases:
                    clean_text = normalize_text(phrase)
                    if not clean_text:
                        continue
                    total_characters += len(clean_text)
                    async with client.stream(
                        "POST",
                        self.cli_args.qwen_url,
                        json=self._payload(clean_text, speaker),
                    ) as response:
                        response.raise_for_status()
                        header_rate = response.headers.get("x-audio-sample-rate")
                        phrase_rate = int(header_rate) if header_rate else sample_rate
                        if audio_started and phrase_rate != sample_rate:
                            raise RuntimeError(
                                "Qwen3-TTS changed sample rate within a Wyoming response"
                            )
                        sample_rate = phrase_rate

                        async for audio in aligned_pcm16(response.aiter_bytes()):
                            if not audio_started:
                                await self.write_event(
                                    AudioStart(
                                        rate=sample_rate,
                                        width=2,
                                        channels=1,
                                    ).event()
                                )
                                audio_started = True
                            await self.write_event(
                                AudioChunk(
                                    audio=audio,
                                    rate=sample_rate,
                                    width=2,
                                    channels=1,
                                ).event()
                            )

            if not audio_started:
                raise RuntimeError("Qwen3-TTS returned no audio")

            audio_started = False
            await self.write_event(AudioStop().event())
            LOGGER.info(
                "Synthesized %d characters with voice=%s at %d Hz",
                total_characters,
                speaker,
                sample_rate,
            )
        finally:
            if audio_started:
                await self.write_event(AudioStop().event())
