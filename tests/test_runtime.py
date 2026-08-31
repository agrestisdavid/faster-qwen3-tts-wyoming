from __future__ import annotations

import asyncio

from qwen3_tts_worker.runtime import (
    END_OF_STREAM,
    GenerationProgress,
    Job,
    WorkerRuntime,
    generation_options,
)
from qwen3_tts_worker.schemas import SpeechRequest


def resolved_request() -> SpeechRequest:
    return SpeechRequest(
        input="A short synthesis test.",
        voice="sohee",
        language="english",
    )


def test_generation_options_map_request_fields() -> None:
    request = resolved_request()

    assert generation_options(request, max_new_tokens=720) == {
        "non_streaming_mode": request.non_streaming_mode,
        "max_new_tokens": 720,
        "temperature": request.temperature,
        "top_k": request.top_k,
        "top_p": request.top_p,
        "do_sample": request.do_sample,
        "repetition_penalty": request.repetition_penalty,
        "chunk_size": request.streaming_chunk_size,
    }


def test_generation_progress_builds_metrics_without_counting_pause_as_ttfa() -> None:
    job = Job(
        request=resolved_request(),
        request_id="request-1",
        created_at=9.0,
    )
    progress = GenerationProgress(
        started_at=10.0,
        queue_wait_ms=1000.0,
        sample_rate=1000,
    )

    progress.record(bytes(100), emitted_at=10.1, mark_first_audio=False)
    assert progress.first_audio_at is None

    progress.record(bytes(400), emitted_at=10.25)
    metrics = progress.metrics(job, segment_count=2, finished_at=11.0)

    assert metrics.request_id == "request-1"
    assert metrics.queue_wait_ms == 1000.0
    assert metrics.ttfa_ms == 250.0
    assert metrics.total_ms == 1000.0
    assert metrics.samples == 250
    assert metrics.audio_seconds == 0.25
    assert metrics.rtf == 4.0
    assert metrics.segments == 2


def test_iter_pcm_marks_job_cancelled_when_consumer_disconnects() -> None:
    async def run() -> Job:
        runtime = object.__new__(WorkerRuntime)
        job = Job(request=resolved_request())
        await job.chunks.put(b"audio")
        stream = runtime.iter_pcm(job)
        assert await anext(stream) == b"audio"
        await stream.aclose()
        return job

    job = asyncio.run(run())
    assert job.cancelled.is_set()


def test_consumer_skips_cancelled_pending_job() -> None:
    async def run() -> tuple[Job, object]:
        runtime = object.__new__(WorkerRuntime)
        runtime._loop = asyncio.get_running_loop()
        runtime._pending = asyncio.Queue()
        runtime.active_request_id = None
        runtime.last_error = None
        job = Job(request=resolved_request())
        job.done = runtime._loop.create_future()
        job.cancelled.set()
        consumer = asyncio.create_task(runtime._consume())
        await runtime._pending.put(job)
        marker = await asyncio.wait_for(job.chunks.get(), timeout=1)
        consumer.cancel()
        try:
            await consumer
        except asyncio.CancelledError:
            pass
        return job, marker

    job, marker = asyncio.run(run())
    assert marker is END_OF_STREAM
    assert job.done is not None and job.done.cancelled()
