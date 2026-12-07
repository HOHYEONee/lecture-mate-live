"""AudioProcessorAPI implementation with independent capture and ASR workers."""

# [주요 설정 목록] 위치(함수) | 파라미터: 값 (설명)
# AudioProcessor.__init__ | period_seconds: 5.0 (새 오디오 전사 주기), overlap_seconds: 1.0 (직전 오디오 중첩 길이)
# AudioProcessor.__init__ | max_pending_chunks: 12 (전사 대기 청크 상한), delivery_timeout: 5.0초 (외부 큐 전달 대기)
# AudioProcessor.__init__ | boundary_holdback_ms: 250 (청크 끝 단어 확정 보류 시간), device_id: "default" (기본 출력 장치)
# AudioProcessor._deliver | context_chars: 200 (다음 전사에 넘길 최근 문맥; backends.set_context와 함께 조정)
# AudioProcessor.pause | join timeout: 5초 (수집 워커 종료 확인 대기)

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from queue import Full, Queue
import logging
from time import perf_counter
from threading import Event, RLock, Thread

from interface_spec.contracts import ModuleError, ModuleName
from .backends import FasterWhisperTranscriber, WasapiLoopbackSource
from .chunks import SAMPLE_RATE, Chunker, TranscriptAssembler

_END_CAPTURE = object()


class AudioProcessor:
    # [설정] period_seconds: 5.0 (전사 주기), overlap_seconds: 1.0 (직전 청크의 중첩 오디오).
    # [설정] max_pending_chunks: 12 (전사 대기 상한; 초과 시 오류), delivery_timeout: 5.0초 (출력 큐에 전달할 최대 대기 시간).
    # [설정] boundary_holdback_ms: 250 (청크 끝부분 단어를 다음 구간과 대조하도록 보류).
    # [외부 호출] 수집기·전사기와 처리 주기·내부 큐·오류 보관 상태를 준비한다.
    def __init__(self, *, source=None, transcriber=None, period_seconds=5.0,
                 overlap_seconds=1.0, max_pending_chunks=12, delivery_timeout=5.0,
                 boundary_holdback_ms=250):
        if max_pending_chunks < 1 or delivery_timeout <= 0:
            raise ValueError("backlog and delivery timeout must be positive")
        # [다른 파일] processor.AudioProcessor.__init__ → backends.WasapiLoopbackSource(): WasapiLoopbackSource 객체·설정 준비.
        self._source = source if source is not None else WasapiLoopbackSource()
        # [다른 파일] processor.AudioProcessor.__init__ → backends.FasterWhisperTranscriber(): FasterWhisperTranscriber 객체·설정 준비.
        self._transcriber = transcriber if transcriber is not None else FasterWhisperTranscriber()
        self._period = period_seconds
        self._overlap = overlap_seconds
        # [다른 파일] processor.AudioProcessor.__init__ → chunks.Chunker(): Chunker 객체·설정 준비.
        Chunker(period_seconds, overlap_seconds)  # validate before starting workers
        self._max_pending = max_pending_chunks
        self._delivery_timeout = delivery_timeout
        self._boundary_holdback_ms = boundary_holdback_ms
        # [설정] device_id: "default" (기본 WASAPI 출력 사용; set_device로 변경).
        self._device_id = "default"
        self._state = "idle"
        self._model_ready = False
        self._lock = RLock()
        self._halt = Event()
        self._capture_thread = self._worker = None
        # Failed jobs/events remain available for explicit recovery, never discarded.
        self.failed_chunks = deque()
        self.undelivered_events = deque()
        self.errors = []
        self.start_failure_stage = None


    @property
    def capture_settings(self):
        return {
            "enabled": True, "backend": type(self._source).__name__, "device_id": self._device_id,
            "transcriber": type(self._transcriber).__name__,
            "model": getattr(self._transcriber, "model_name", None),
            "device": getattr(self._transcriber, "actual_device", None),
            "device_index": getattr(self._transcriber, "device_index", None),
            "compute_type": getattr(self._transcriber, "actual_compute_type", None),
            "language": getattr(self._transcriber, "language", None),
            "sample_rate": SAMPLE_RATE, "period_s": self._period,
            "overlap_s": self._overlap, "boundary_holdback_ms": self._boundary_holdback_ms,
        }

    # [외부 호출] 앱에서 받은 출력 장치 ID를 저장하며 실행 중에는 변경을 막는다.
    def set_device(self, device_id: str) -> None:
        with self._lock:
            if self._state != "idle":
                raise RuntimeError("change audio device only while idle")
            self._device_id = str(device_id)

    def prepare_model(self) -> None:
        with self._lock:
            if self._state != "idle":
                raise RuntimeError("stop the audio session before preparing its model")
            if self._model_ready:
                return
            if isinstance(self._source, WasapiLoopbackSource):
                if isinstance(self._transcriber, FasterWhisperTranscriber) and self._transcriber.device == "cpu":
                    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="clue-audio-runtime") as pool:
                        runtime = pool.submit(self._prepare_runtime)
                        self._prepare_transcriber()
                        runtime.result()
                else:
                    self._prepare_transcriber()
                    self._prepare_runtime()
            else:
                self._prepare_transcriber()
            self._model_ready = True

    def _prepare_transcriber(self) -> None:
        started = perf_counter()
        self._transcriber.prepare()
        logging.getLogger(__name__).info("audio model_prepare_ms=%.1f", (perf_counter() - started) * 1000)

    def _prepare_runtime(self) -> None:
        started = perf_counter()
        self._source.prepare_runtime()
        logging.getLogger(__name__).info("audio runtime_prepare_ms=%.1f", (perf_counter() - started) * 1000)

    def preopen_device(self) -> None:
        with self._lock:
            if self._state != "idle" or self._device_id != "default" or not isinstance(self._source, WasapiLoopbackSource):
                return
            started = perf_counter()
            try:
                self._source.preopen_default()
            except Exception:
                logging.getLogger(__name__).warning("WASAPI preopen failed; will retry at recording start", exc_info=True)
            else:
                logging.getLogger(__name__).info("audio device_preopen_ms=%.1f", (perf_counter() - started) * 1000)

    def close_preopened_device(self) -> None:
        with self._lock:
            if self._state == "idle":
                self._source.close()

    def release_model(self) -> None:
        with self._lock:
            if self._state != "idle":
                raise RuntimeError("stop the audio session before releasing its model")
            try:
                self._source.close()
            finally:
                close = getattr(self._transcriber, "close", None)
                if close is not None:
                    close()
                self._model_ready = False

    def start(self, session_id, clock, output_queue, on_error) -> None:
        with self._lock:
            if self._state != "idle":
                raise RuntimeError("audio session already active")
            if self.failed_chunks or self.undelivered_events:
                raise RuntimeError("recover retained data before reusing the processor")
            self._session_id, self._clock = session_id, clock
            self._output, self._on_error = output_queue, on_error
            self.errors = []
            self.start_failure_stage = None
            self._jobs = Queue()
            # [다른 파일] processor.AudioProcessor.start → chunks.Chunker(): Chunker 객체·설정 준비.
            self._chunker = Chunker(self._period, self._overlap)
            # [다른 파일] processor.AudioProcessor.start → chunks.TranscriptAssembler(): TranscriptAssembler 객체·설정 준비.
            self._assembler = TranscriptAssembler(session_id, holdback_ms=self._boundary_holdback_ms)
            self._context_text = ""
            self._first_transcript = True
            stage = "model"
            try:
                if hasattr(self._transcriber, "reset_context"):
                    # [다른 파일 / 기본 구현] processor.AudioProcessor.start → backends.FasterWhisperTranscriber.reset_context: 이전 전사 문맥 초기화.
                    self._transcriber.reset_context()
                # [다른 파일 / 기본 구현] processor.AudioProcessor.start → backends.FasterWhisperTranscriber.prepare: 음성 인식 모델 준비.
                self.prepare_model()
                stage = "capture"
                started = perf_counter()
                # [다른 파일 / 기본 구현] processor.AudioProcessor.start → backends.WasapiLoopbackSource.prepare: 루프백 장치·스트림 준비.
                reused = isinstance(self._source, WasapiLoopbackSource) and self._source.start_preopened(
                    self._device_id, clock
                )
                if reused:
                    logging.getLogger(__name__).info("audio device_reuse_ms=%.1f", (perf_counter() - started) * 1000)
                else:
                    self._source.prepare(self._device_id)
                    logging.getLogger(__name__).info("audio device_prepare_ms=%.1f", (perf_counter() - started) * 1000)
                    self._source.start(clock)
                self._capture_started_at = perf_counter()
                logging.getLogger(__name__).info("audio session=%s capture_started_perf_s=%.6f",
                                                 session_id, self._capture_started_at)
            except Exception as exc:
                self.start_failure_stage = stage
                # [같은 파일] AudioProcessor.start → AudioProcessor._report: 오류 기록 및 앱에 통보.
                self._report("AUDIO_START_FAILED", exc)
                try:
                    # [다른 파일 / 기본 구현] processor.AudioProcessor.start → backends.WasapiLoopbackSource.close: 장치·스트림 자원 해제.
                    self._source.close()
                except Exception as cleanup_error:
                    # [같은 파일] AudioProcessor.start → AudioProcessor._report: 오류 기록 및 앱에 통보.
                    self._report("AUDIO_CLOSE_FAILED", cleanup_error)
                raise
            # [같은 파일 / 워커 등록] AudioProcessor.start → AudioProcessor._transcribe: 대기 오디오의 전사·중복 조정·전달.
            self._worker = Thread(target=self._transcribe, name="clue-asr", daemon=True)
            self._worker.start()
            # [같은 파일] AudioProcessor.start → AudioProcessor._launch_capture: 오디오 수집 워커 시작.
            self._launch_capture()
    # [내부] 수집 중지 신호를 해제하고 오디오 수집 스레드를 시작한다.
    def _launch_capture(self):
        self._halt.clear()
        self._state = "running"
        # [같은 파일 / 워커 등록] AudioProcessor._launch_capture → AudioProcessor._capture: 장치 오디오 수집 및 청킹.
        self._capture_thread = Thread(target=self._capture, name="clue-loopback", daemon=True)
        self._capture_thread.start()
    # [내부 → 외부(on_error)] 오류를 ModuleError로 기록하고 앱의 오류 콜백으로 전달한다.
    def _report(self, code, exc):
        # [다른 파일 / 기본 구현] processor.AudioProcessor._report → clock.SessionClock.now_ms: 공통 시계의 현재 세션 시각 확인.
        # [다른 파일] processor.AudioProcessor._report → contracts.ModuleError(): 공통 오류 이벤트 생성.
        error = ModuleError(self._session_id, ModuleName.AUDIO, code, str(exc), False,
                            timestamp_ms=self._clock.now_ms())
        self.errors.append(error)
        # Error callbacks should relay to the app, not run lifecycle methods inline.
        try:
            self._on_error(error)
        except Exception:
            # A broken UI callback must not prevent worker cleanup or tail delivery.
            pass


    # [내부] 오디오 청크를 전사 대기 큐에 넣고 작업 적체 시 오류를 알린 뒤 수집을 멈춘다.
    def _enqueue(self, chunk):
        self._jobs.put(chunk)
        if self._jobs.qsize() > self._max_pending and not self._halt.is_set():
            # [같은 파일] AudioProcessor._enqueue → AudioProcessor._report: 오류 기록 및 앱에 통보.
            self._report("ASR_BACKLOG", RuntimeError("ASR is slower than capture; collection stopped"))
            self._halt.set()
            # [다른 파일 / 기본 구현] processor.AudioProcessor._enqueue → backends.WasapiLoopbackSource.stop: 장치의 새 오디오 수집 중단.
            self._source.stop()


    # [내부] 수집 오디오를 청킹해 전사 큐로 보내고 수집 중단 시 남은 오디오까지 처리한다.
    def _capture(self):
        try:
            # [다른 파일 / 기본 구현] processor.AudioProcessor._capture → backends.WasapiLoopbackSource.has_pending: 미처리 오디오·장치 오류 확인.
            while not self._halt.is_set() or self._source.has_pending():
                if self._halt.is_set():
                    # [다른 파일 / 기본 구현] processor.AudioProcessor._capture → backends.WasapiLoopbackSource.stop: 장치의 새 오디오 수집 중단.
                    self._source.stop()
                # [다른 파일 / 기본 구현] processor.AudioProcessor._capture → backends.WasapiLoopbackSource.read: 취득 시각이 있는 오디오 블록 읽기.
                block = self._source.read()
                if block is not None:
                    cutoff = getattr(self._clock, "evaluation_audio_cutoff_ms", None)
                    if cutoff is not None:
                        samples = max(0, (cutoff - block.start_ms) * SAMPLE_RATE // 1000)
                        if not samples:
                            continue
                        block = replace(block, samples=block.samples[:samples])
                    # [다른 파일] processor.AudioProcessor._capture → chunks.Chunker.feed: 입력 오디오를 5초 주기 청크로 구성.
                    for chunk in self._chunker.feed(block):
                        # [같은 파일] AudioProcessor._capture → AudioProcessor._enqueue: 청크를 전사 대기 큐에 추가.
                        self._enqueue(chunk)
        except Exception as exc:
            # [같은 파일] AudioProcessor._capture → AudioProcessor._report: 오류 기록 및 앱에 통보.
            self._report("AUDIO_CAPTURE_FAILED", exc)
            self._halt.set()
        finally:
            try:
                # [다른 파일 / 기본 구현] processor.AudioProcessor._capture → backends.WasapiLoopbackSource.stop: 장치의 새 오디오 수집 중단.
                self._source.stop()
            except Exception as exc:
                # [같은 파일] AudioProcessor._capture → AudioProcessor._report: 오류 기록 및 앱에 통보.
                self._report("AUDIO_STOP_FAILED", exc)
            # [다른 파일] processor.AudioProcessor._capture → chunks.Chunker.flush: 남은 오디오 확정 및 중첩 상태 초기화.
            for chunk in self._chunker.flush():
                # [같은 파일] AudioProcessor._capture → AudioProcessor._enqueue: 청크를 전사 대기 큐에 추가.
                self._enqueue(chunk)
            self._jobs.put(_END_CAPTURE)
    # [내부 → 외부(output_queue.put)] 확정 전사를 공통 큐로 전달하고 최근 200자를 다음 인식 문맥으로 반영한다.
    def _deliver(self, events, source_end_ms=None):
        for event in events:
            event = replace(event, source_audio_end_ms=source_end_ms)
            if self.undelivered_events:
                self.undelivered_events.append(event)
            else:
                try:
                    self._output.put(event, timeout=self._delivery_timeout)
                    if self._first_transcript:
                        logging.getLogger(__name__).info(
                            "audio session=%s capture_to_first_transcript_ms=%.1f", self._session_id,
                            (perf_counter() - self._capture_started_at) * 1000
                        )
                        self._first_transcript = False
                except Full:
                    self.undelivered_events.append(event)
                    # [같은 파일] AudioProcessor._deliver → AudioProcessor._report: 오류 기록 및 앱에 통보.
                    self._report("INGEST_QUEUE_FULL", RuntimeError("transcript retained for recovery"))
                    self._halt.set()
            # [설정] context_chars: 200 (다음 Whisper 인식 힌트; backends.set_context와 동일하게 유지).
            self._context_text = (self._context_text + " " + event.text).strip()[-200:]
        if events and hasattr(self._transcriber, "set_context"):
            # [다른 파일 / 기본 구현] processor.AudioProcessor._deliver → backends.FasterWhisperTranscriber.set_context: 다음 인식에 쓸 확정 문맥 반영.
            self._transcriber.set_context(self._context_text)

    # [내부] 대기 청크를 전사하고 중복·경계를 정리해 전달하며 실패한 오디오는 보관한다.
    def _transcribe(self):
        source_end_ms = None
        while True:
            chunk = self._jobs.get()
            try:
                if chunk is None:
                    # [같은 파일] AudioProcessor._transcribe → AudioProcessor._deliver: 확정 전사를 외부 큐로 전달.
                    # [다른 파일] processor.AudioProcessor._transcribe → chunks.TranscriptAssembler.flush: 마지막 보류 단어 확정.
                    self._deliver(self._assembler.flush(), source_end_ms)
                    return
                if chunk is _END_CAPTURE:
                    # [같은 파일] AudioProcessor._transcribe → AudioProcessor._deliver: 확정 전사를 외부 큐로 전달.
                    # [다른 파일] processor.AudioProcessor._transcribe → chunks.TranscriptAssembler.flush: 마지막 보류 단어 확정.
                    self._deliver(self._assembler.flush(), source_end_ms)
                    source_end_ms = None
                    continue
                try:
                    # [다른 파일 / 기본 구현] processor.AudioProcessor._transcribe → backends.FasterWhisperTranscriber.transcribe: 오디오 청크를 전사.
                    spans = self._transcriber.transcribe(chunk.samples)
                    # [다른 파일] processor.AudioProcessor._transcribe → chunks.TranscriptAssembler.assemble: 발화 시간·경계·중복 조정.
                    events = self._assembler.assemble(chunk, spans)
                except Exception as exc:
                    self.failed_chunks.append(chunk)
                    # [같은 파일] AudioProcessor._transcribe → AudioProcessor._report: 오류 기록 및 앱에 통보.
                    self._report("AUDIO_TRANSCRIBE_FAILED", exc)
                    self._halt.set()
                    continue
                # [같은 파일] AudioProcessor._transcribe → AudioProcessor._deliver: 확정 전사를 외부 큐로 전달.
                # Round up to keep a chunk crossing the send boundary out of evaluation.
                duration_ms = (len(chunk.samples) * 1000 + SAMPLE_RATE - 1) // SAMPLE_RATE
                source_end_ms = chunk.start_ms + duration_ms
                self._deliver(events, source_end_ms)
            finally:
                self._jobs.task_done()

    # [외부 호출] 새 오디오 수집만 중단하고 이미 받은 오디오의 전사는 계속 처리한다.
    def request_collection_stop(self) -> None:
        self._halt.set()

    def pause(self) -> None:
        with self._lock:
            if self._state in ("idle", "paused", "prepared"):
                return
            self._halt.set()
            try:
                # [다른 파일 / 기본 구현] processor.AudioProcessor.pause → backends.WasapiLoopbackSource.stop: 장치의 새 오디오 수집 중단.
                self._source.stop()
            except Exception as exc:
                # [같은 파일] AudioProcessor.pause → AudioProcessor._report: 오류 기록 및 앱에 통보.
                self._report("AUDIO_STOP_FAILED", exc)
            # [설정] join timeout: 5초 (수집 워커의 일시정지 확인 대기 한도).
            self._capture_thread.join(timeout=5)
            if self._capture_thread.is_alive():
                raise RuntimeError("audio capture did not acknowledge pause")
            self._state = "paused"
    # [외부 호출] 일시정지 상태와 오류를 확인하고 수집 장치를 다시 준비한다.
    def prepare_resume(self) -> None:
        with self._lock:
            if self._state == "prepared":
                return
            if self._state != "paused" or self.errors:
                raise RuntimeError("resume requires a paused session without unresolved errors")
            # [다른 파일 / 기본 구현] processor.AudioProcessor.prepare_resume → backends.WasapiLoopbackSource.prepare: 루프백 장치·스트림 준비.
            self._source.prepare(self._device_id)
            self._state = "prepared"
    # [외부 호출] 앱이 재개한 공통 시계로 장치를 시작하고 수집 스레드를 재시작한다.
    def resume(self) -> None:
        with self._lock:
            if self._state != "prepared":
                raise RuntimeError("call prepare_resume before resuming the shared clock")
            # [다른 파일 / 기본 구현] processor.AudioProcessor.resume → backends.WasapiLoopbackSource.start: 공통 시계로 장치 수집 시작.
            self._source.start(self._clock)
            # [같은 파일] AudioProcessor.resume → AudioProcessor._launch_capture: 오디오 수집 워커 시작.
            self._launch_capture()
    # [외부 호출] 수집을 멈추고 잔여 전사·전달을 기다린 뒤 장치를 닫으며 오류가 있으면 알린다.
    def stop(self) -> None:
        with self._lock:
            if self._state == "idle":
                return
            # [같은 파일] AudioProcessor.stop → AudioProcessor.pause: 새 오디오 수집 중단.
            self.pause()
            self._jobs.put(None)
            self._worker.join()
            try:
                # [다른 파일 / 기본 구현] processor.AudioProcessor.stop → backends.WasapiLoopbackSource.close: 장치·스트림 자원 해제.
                self._source.close()
            except Exception as exc:
                # [같은 파일] AudioProcessor.stop → AudioProcessor._report: 오류 기록 및 앱에 통보.
                self._report("AUDIO_CLOSE_FAILED", exc)
            finally:
                self._state = "idle"
            if self.errors:
                raise RuntimeError("audio stopped with errors; inspect errors and retained data")
