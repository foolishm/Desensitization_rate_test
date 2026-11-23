# -*- coding: utf-8 -*-
"""逐帧分析（人脸 + 马赛克）与多线程有序流水线。

预处理原本是单线程逐帧串行；OpenCV 调用会释放 GIL，用几个工作线程同时处理不同帧
可以接近线性提速。`FrameAnalyzerPool.run` 负责投递、限制在飞帧数、并按帧号顺序吐出结果，
调用方拿到的顺序与单线程时完全一致。
"""

import os
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import cv2

from app import settings as cfg
from app.detect.detector import FaceDetector
from app.detect.plate import PlateDetector
from app.detect.mosaic import (
    checker_mosaic_masks_kind, frame_mosaic_record, record_display_rects,
)


class FrameResult(object):
    """一帧的分析结果。"""

    __slots__ = ("boxes", "plates", "record", "display_rects", "mosaic_kind")

    def __init__(self, boxes, record, display_rects, mosaic_kind="", plates=None):
        self.boxes = boxes                  # 人脸框 [(x, y, w, h), ...]
        self.plates = plates or []          # 车牌框 [(x, y, w, h), ...]
        self.record = record                # 马赛克记录 {"checker": [...], "solid": [...]} 或 None
        self.display_rects = display_rects  # 供播放窗口画的马赛克框
        self.mosaic_kind = mosaic_kind      # fine / coarse / 空：本帧命中的格子档


def analyze_frame(det, frame, with_mosaic, kinds=None, plate_det=None):
    """分析一帧。人脸、车牌各自可选；马赛克只看 with_mosaic。

    det：当前线程的人脸检测器。未启用时传 None。
    kinds：要跑的马赛克类型。预处理池锁定档位后只传那一种。
    plate_det：当前线程的车牌定位器。未启用时传 None。
    """
    record = None
    display_rects = []
    mosaic_kind = ""
    plates = []
    boxes = []
    if with_mosaic:
        # 脱敏视频：棋盘格掩码只算一次。人脸关掉时仍然记录马赛克
        paint, tight, mosaic_kind = checker_mosaic_masks_kind(frame, kinds=kinds)
        record = frame_mosaic_record(frame, checker_mask=tight)
        if record is not None:
            display_rects = record_display_rects(record)
        if det is not None:
            _, boxes = det.detect_and_draw(frame, mosaic_mask=paint)
    elif det is not None:
        # 原视频，或参数关掉涂抹：只检测人脸，不跑马赛克
        _, boxes = det.detect_and_draw(frame, skip_mosaic=True)
    # 车牌和马赛克、人脸开关都无关
    if plate_det is not None:
        plates = plate_det.detect(frame)
    return FrameResult(boxes, record, display_rects, mosaic_kind, plates)


def default_workers():
    """工作线程数：留两个核给解码 / UI，最多 6 个（实测 6 个之后收益已很小）。"""
    return max(1, min(6, (os.cpu_count() or 2) - 2))


# OpenCV 自己的算子级多线程会和帧级多线程抢核，池子运行期间把它关掉，全部结束后恢复。
# 用计数器处理原视频 / 脱敏视频两个池子同时在跑的情况。
_cv_threads_lock = threading.Lock()
_cv_threads_active = 0
_cv_threads_saved = None


def _cv_single_thread_enter():
    global _cv_threads_active, _cv_threads_saved
    with _cv_threads_lock:
        # 第一个池子进来时保存原设置并切到单线程
        if _cv_threads_active == 0:
            _cv_threads_saved = cv2.getNumThreads()
            cv2.setNumThreads(1)
        _cv_threads_active += 1


def _cv_single_thread_exit():
    global _cv_threads_active, _cv_threads_saved
    with _cv_threads_lock:
        _cv_threads_active = max(0, _cv_threads_active - 1)
        # 最后一个池子退出时恢复
        if _cv_threads_active == 0 and _cv_threads_saved is not None:
            cv2.setNumThreads(_cv_threads_saved)
            _cv_threads_saved = None


# 连续多少帧只命中同一档格子后，后面只跑这一档（空镜帧不再两档都扫）
_STYLE_LOCK_HITS = 8

# 原视频和脱敏视频共用这一个执行器。一路结束不 shutdown。
_executor_lock = threading.Lock()
_executor = None
_executor_users = 0
_worker_local = threading.local()


def _acquire_executor(workers):
    """取出进程内唯一的分析执行器，并在有人分析时把 OpenCV 收成单线程。"""
    global _executor, _executor_users
    with _executor_lock:
        if _executor is None:
            _executor = ThreadPoolExecutor(max_workers=workers)
        # 从没有分析变成有分析时才收紧 OpenCV
        if _executor_users == 0:
            _cv_single_thread_enter()
        _executor_users += 1
        return _executor


def _release_executor():
    """一路分析结束。执行器留给另一路，没人分析时才恢复 OpenCV 线程数。"""
    global _executor_users
    with _executor_lock:
        _executor_users = max(0, _executor_users - 1)
        if _executor_users == 0:
            _cv_single_thread_exit()
    return


def analysis_executor():
    """当前进程的分析执行器。还没有人分析时返回 None。"""
    return _executor


class FrameAnalyzerPool(object):
    """多线程有序帧分析池。工作线程进程内共用，YuNet 不跨线程共用。"""

    def __init__(self, with_mosaic, workers=None):
        self.with_mosaic = with_mosaic
        self.workers = workers or default_workers()
        self._lock = threading.Lock()
        self._pool = _acquire_executor(self.workers)
        self._closed = False
        self._hits = {"fine": 0, "coarse": 0}
        enabled = cfg.enabled_mosaic_kinds()
        self._enabled = enabled
        # 只勾一种时从第一帧就只跑它，不必先把另外几种试一遍
        self._style = enabled[0] if len(enabled) == 1 else "unknown"

    def _detector(self):
        """当前工作线程的人脸检测器。开关关掉时不创建，已创建的也不再使用。"""
        det = None
        if cfg.FACE_DETECT_ENABLED:
            det = getattr(_worker_local, "det", None)
            if det is None:
                det = FaceDetector()
                _worker_local.det = det
        return det

    def _plate_detector(self):
        """当前线程的车牌定位器。开关关掉时不创建，已创建的也不再使用。"""
        det = None
        if cfg.PLATE_DETECT_ENABLED:
            det = getattr(_worker_local, "plate", None)
            backend = int(cfg.PLATE_BACKEND)
            # 参数改了网络后，这条线程上的旧会话不再用
            # 没有 backend 的对象是测试替身，保持不动
            if det is None or getattr(det, "backend", backend) != backend:
                if det is not None and hasattr(det, "close"):
                    det.close()
                det = PlateDetector()
                _worker_local.plate = det
        return det

    def _active_kinds(self):
        """已锁定或只勾了一种时只返回那一档，否则返回参数页勾选的全部。"""
        kinds = cfg.enabled_mosaic_kinds()
        # 锁定后空镜也不再扫其它类型
        if self._style != "unknown":
            kinds = (self._style,)
        return kinds

    def _observe_style(self, kind):
        """统计命中档；同一档攒够次数且其它勾选档为 0 就锁定。"""
        if kind and self._style == "unknown":
            with self._lock:
                # 锁定后并发观察不再改
                if self._style == "unknown" and kind in self._hits:
                    self._hits[kind] += 1
                    others = [name for name in self._enabled if name != kind]
                    if (self._hits[kind] >= _STYLE_LOCK_HITS
                            and all(self._hits[name] == 0 for name in others)):
                        self._style = kind

    def _task(self, frame):
        result = analyze_frame(
            self._detector(), frame, self.with_mosaic,
            kinds=self._active_kinds() if self.with_mosaic else None,
            plate_det=self._plate_detector())
        # 脱敏视频才根据命中档锁定，原视频不跑马赛克
        if self.with_mosaic:
            self._observe_style(result.mosaic_kind)
        return result

    def run(self, frames, still_alive):
        """按顺序消费 frames 迭代器（产出 frame），按同样顺序产出 (idx, FrameResult)。

        在飞帧数限制为 2 × 工作线程数，避免解码跑得太快把内存吃满。
        still_alive() 返回 False 时停止投递并丢弃未取回的结果。
        """
        pending = deque()
        limit = 2 * self.workers
        idx = 0
        try:
            for frame in frames:
                if not still_alive():
                    break
                pending.append((idx, self._pool.submit(self._task, frame)))
                idx += 1
                # 在飞帧数达到上限：先把最早的一帧结果吐出去
                if len(pending) >= limit:
                    done_idx, fut = pending.popleft()
                    yield done_idx, fut.result()
            # 解码结束或被顶替：把剩余结果按序吐完（被顶替时调用方会自行忽略）
            while pending:
                done_idx, fut = pending.popleft()
                yield done_idx, fut.result()
        finally:
            # 调用方中断时把这一路已提交的帧跑完，不关闭共享执行器
            for _done_idx, fut in pending:
                fut.result()

    def close(self):
        """结束这一路的占用。不关闭共享执行器，也不释放另一路还在用的检测器。"""
        if not self._closed:
            self._closed = True
            # 只减少占用计数。执行器留给仍在分析的另一路
            _release_executor()
