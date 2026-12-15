"""有界、保序的解码 → 主线程处理 → 单消费者流水线。"""

import os
from contextlib import closing
from queue import Empty, Full, Queue
from threading import Event, Thread


def load_yolo(weights, task):
    # 禁止可选依赖自动安装和在线检查，模型只能来自本地文件。
    os.environ.setdefault("YOLO_OFFLINE", "true")
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    from ultralytics import YOLO

    model = YOLO(str(weights), task=task)
    if model.task != task:
        raise RuntimeError(f"需要 YOLO {task} 权重，实际为 {model.task}")
    return model


def predict_yolo(model, images, use_fp16, **options):
    precision = {"half": use_fp16}
    if type(model).__module__.startswith("ultralytics."):
        from ultralytics.utils import DEFAULT_CFG_DICT
        # 新版本已将 half 改为 quantize，避免每个批次打印弃用警告。
        if "quantize" in DEFAULT_CFG_DICT:
            precision = {"quantize": 16 if use_fp16 else None}
    return model.predict(images, device=0, verbose=False, **precision, **options)


def run_pipeline(source, transform, consume, enabled=True):
    """source 是可关闭的生成器。只有正常结束时才发送哨兵。"""
    if not enabled:
        with closing(source):
            for item in source:
                consume(transform(item))
        return

    decoded = Queue(maxsize=1)
    ready = Queue(maxsize=1)
    cancelled = Event()
    end = object()
    errors = Queue()

    def send(channel, item):
        while not cancelled.is_set():
            try:
                channel.put(item, timeout=.05)
                return True
            except Full:
                pass
        return False

    def receive(channel):
        while not cancelled.is_set():
            try:
                item = channel.get(timeout=.05)
            except Empty:
                continue
            if item is end:
                return
            yield item

    def produce():
        with closing(source):
            for item in source:
                if not send(decoded, item):
                    return
        send(decoded, end)

    def drain():
        for result in receive(ready):
            consume(result)

    def worker(fn):
        try:
            fn()
        except BaseException as exc:
            errors.put(exc)
            cancelled.set()

    threads = []
    try:
        for fn in (produce, drain):
            thread = Thread(target=worker, args=(fn,), name="mtt-" + fn.__name__)
            thread.start()
            threads.append(thread)
        for item in receive(decoded):
            if not send(ready, transform(item)):
                break
        send(ready, end)
    except BaseException:
        cancelled.set()
        raise
    finally:
        for thread in threads:
            thread.join()
    if not errors.empty():
        raise errors.get()
