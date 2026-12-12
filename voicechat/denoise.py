"""Опциональный real-time шумодав микрофона (fast-dpdfnet / DPDFNet ONNX).

Включается переменной окружения AF_DENOISE=1 (по умолчанию включён, если лежит
модель models/dpdfnet_baseline_bt_fp32.onnx). Модель: форк
github.com/suyash-singh101/fast-dpdfnet (~/.avatarvoice/... не требует GPU),
FP32 seq_bt — ~0.55% CPU на поток на Apple Silicon.

Интерфейс: MicDenoiser.process(16k float32 mono произвольной длины) ->
float32 mono той же суммарной длины (с внутренним баффером до кратных 10 мс).
"""

import logging
import os
import concurrent.futures

import numpy as np

log = logging.getLogger("voicechat.denoise")

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_DEFAULT_MODEL = os.path.join(_ROOT, "models", "dpdfnet_baseline_bt_fp32.onnx")

_engine = None
_engine_tried = False
_executor = concurrent.futures.ThreadPoolExecutor(
    max_workers=2, thread_name_prefix="dpdfnet"
)


def get_engine():
    """Ленивый синглтон FastDPDFNet; None если недоступен."""
    global _engine, _engine_tried
    if _engine_tried:
        return _engine
    _engine_tried = True
    if os.environ.get("AF_DENOISE", "1") != "1":
        log.info("AF_DENOISE!=1 — шумодав выключен")
        return None
    path = os.environ.get("AF_DPDFNET_MODEL", _DEFAULT_MODEL)
    if not os.path.exists(path):
        log.info(f"модель {path} не найдена — шумодав выключен")
        return None
    try:
        from fast_dpdfnet import FastDPDFNet

        _engine = FastDPDFNet(
            path, intra_op_threads=int(os.environ.get("AF_DPDFNET_THREADS", "2"))
        )
        log.info(f"dpdfnet-шумодав включён: {os.path.basename(path)}")
    except Exception as exc:  # noqa: BLE001
        log.warning(f"шумодав отключен (не удалось загрузить модель): {exc}")
        _engine = None
    return _engine


class MicDenoiser:
    """Поточная обёртка на одну сессию: буферизует вход в блоки по 160 сэмплов (10 мс @16k)."""

    _FRAME = 160  # 10 ms @ 16 kHz — минимальный кратный блок process_chunk

    def __init__(self):
        self.engine = get_engine()
        self.state = self.engine.create_stream() if self.engine else None
        self._buf = np.empty(0, dtype=np.float32)

    @property
    def active(self) -> bool:
        return self.engine is not None

    def _run(self) -> np.ndarray:
        n = (self._buf.size // self._FRAME) * self._FRAME
        if n == 0:
            return np.empty(0, dtype=np.float32)
        block, self._buf = np.ascontiguousarray(self._buf[:n]), self._buf[n:].copy()
        out = self.engine.process_chunk(block, self.state, sample_rate=16000)
        out = np.asarray(out, dtype=np.float32)
        # защита от рассинхронизации длины
        if out.size > n:
            out = out[:n]
        elif out.size < n:
            out = np.concatenate([out, np.zeros(n - out.size, dtype=np.float32)])
        return out

    def process(self, samples: np.ndarray) -> np.ndarray:
        """Синхронный вызов (в executor-потоке). Возвращает готовый кусок или пусто."""
        if not self.active:
            return samples
        self._buf = np.concatenate([self._buf, samples.astype(np.float32, copy=False)])
        return self._run()

    async def aprocess(self, samples: np.ndarray) -> np.ndarray:
        """Для asyncio: шумодав в отдельном потоке, движок не блокирует event loop."""
        if not self.active:
            return samples
        import asyncio

        return await asyncio.get_running_loop().run_in_executor(
            _executor, self.process, samples
        )
