# -*- coding: utf-8 -*-
"""人脸检测和车牌定位各自开关：开哪个跑哪个，两个都能开。

关掉的一项不调用模型。报告里这一项写「未检测」，不把 0 框当成漏检。

用法：python tests/test_detect_switches.py
"""

import sys

import numpy as np
import tkinter as tk

import _bootstrap  # noqa: F401

import desensitization_checker as dc
import face_video_detector as f
from app import settings as cfg
from app.detect import analyze as az
from app.report.desens_docx import _add_conclusion
from docx import Document


class _Face(object):
    def __init__(self):
        self.calls = 0

    def detect_and_draw(self, frame, mosaic_mask=None, skip_mosaic=False):
        self.calls += 1
        return frame, [(8, 8, 10, 10)]


class _Plate(object):
    def __init__(self):
        self.calls = 0

    def detect(self, frame):
        return_boxes = [(1, 2, 12, 8)]
        self.calls += 1
        return return_boxes


def _blank():
    return np.zeros((48, 64, 3), np.uint8)


def check_analyze_frame():
    """不传的检测器不会被调用。马赛克不依赖人脸检测器。"""
    ok = True
    frame = _blank()
    face = _Face()
    plate = _Plate()
    both = f.analyze_frame(face, frame, False, plate_det=plate)
    ok = ok and face.calls == 1 and plate.calls == 1
    ok = ok and both.boxes == [(8, 8, 10, 10)] and both.plates == [(1, 2, 12, 8)]

    face_only = _Face()
    only_face = f.analyze_frame(face_only, frame, False, plate_det=None)
    ok = ok and face_only.calls == 1 and only_face.boxes and only_face.plates == []

    plate_only = _Plate()
    only_plate = f.analyze_frame(None, frame, False, plate_det=plate_only)
    ok = ok and plate_only.calls == 1 and only_plate.boxes == [] and only_plate.plates

    neither = f.analyze_frame(None, frame, True, plate_det=None)
    ok = ok and neither.boxes == [] and neither.plates == []
    return ok


def check_pool_switches():
    """关掉之后，线程上已经建过的模型也不再拿出来用。"""
    ok = True
    old_face = cfg.FACE_DETECT_ENABLED
    old_plate = cfg.PLATE_DETECT_ENABLED
    old_det = getattr(az._worker_local, "det", None)
    old_plate_det = getattr(az._worker_local, "plate", None)
    sentinel_face = object()
    sentinel_plate = object()
    az._worker_local.det = sentinel_face
    az._worker_local.plate = sentinel_plate
    pool = az.FrameAnalyzerPool(with_mosaic=False, workers=1)
    try:
        cfg.FACE_DETECT_ENABLED = False
        cfg.PLATE_DETECT_ENABLED = False
        ok = ok and pool._detector() is None and pool._plate_detector() is None
        cfg.FACE_DETECT_ENABLED = True
        cfg.PLATE_DETECT_ENABLED = True
        ok = ok and pool._detector() is sentinel_face
        ok = ok and pool._plate_detector() is sentinel_plate
    finally:
        cfg.FACE_DETECT_ENABLED = old_face
        cfg.PLATE_DETECT_ENABLED = old_plate
        az._worker_local.det = old_det
        az._worker_local.plate = old_plate_det
        pool.close()
    return ok


def check_rate_words():
    """关掉写未检测；打开但没有目标仍是无需脱敏。"""
    ok = True
    ok = ok and dc.rate_text(False, None) == "未检测"
    ok = ok and dc.rate_text(False, 0.0) == "未检测"
    ok = ok and dc.rate_text(True, None) == "无需脱敏"
    ok = ok and dc.rate_text(True, 50.0) == "50.00%"
    ok = ok and dc.total_rate_text(False, False, None) == "未检测"
    ok = ok and dc.total_rate_text(True, False, None) == "无需脱敏"
    ok = ok and dc.total_rate_text(False, True, 25.0) == "25.00%"
    return ok


def check_face_boxes_hidden():
    """人脸检测关掉时，缓存里的人脸框不画。"""
    ok = True
    old = cfg.FACE_DETECT_ENABLED
    root = tk.Tk()
    root.withdraw()
    try:
        view = f._VideoView(root, "原视频", lambda: None, config_key="show_boxes_src")
        view.show_boxes = True
        view.face_boxes_by_frame = {0: [(0, 0, 80, 80)]}
        view.detected_frames = 1
        frame = np.zeros((200, 200, 3), dtype=np.uint8)
        cfg.FACE_DETECT_ENABLED = True
        shown = view._draw_boxes(frame.copy(), 0)
        cfg.FACE_DETECT_ENABLED = False
        hidden = view._draw_boxes(frame.copy(), 0)
        ok = ok and int(shown[1, 1, 1]) >= 200
        ok = ok and int(hidden[1, 1, 1]) < 200
    finally:
        cfg.FACE_DETECT_ENABLED = old
        root.destroy()
    return ok


def _side():
    return {
        "path": "a.mp4", "fps": 10.0, "total": 10, "width": 640, "height": 360,
        "face_frames": 0, "face_count": 0, "plate_frames": 1, "plate_count": 1,
    }


def check_conclusion_skips_disabled_face():
    """只开车牌时，结论里人脸写未检测，车牌仍给百分比。"""
    doc = Document()
    report = {
        "na": True,
        "plate_na": False,
        "align": "fps",
        "src": _side(),
        "dst": _side(),
        "scale": (1.0, 1.0),
        "offset": 0,
        "faces_should": 0,
        "faces_unique_dst": 0,
        "faces_done": 0,
        "rate": 0.0,
        "plates_should": 2,
        "plates_done": 1,
        "plates_unique_dst": 1,
        "plate_rate": 50.0,
        "total_should": 2,
        "total_done": 1,
        "total_rate": 50.0,
        "should": 1,
        "detected_dst_frames": 1,
        "missed": 1,
        "skipped": 0,
        "params": {"FACE_DETECT_ENABLED": False, "PLATE_DETECT_ENABLED": True},
    }
    _add_conclusion(doc, report)
    text = "\n".join(p.text for p in doc.paragraphs)
    for table in doc.tables:
        for row in table.rows:
            text += "\n" + " | ".join(cell.text for cell in row.cells)
    ok = "未检测" in text and "50.00%" in text and "无需脱敏" not in text
    return ok


def main():
    ok = True
    ok = ok and check_analyze_frame()
    ok = ok and check_pool_switches()
    ok = ok and check_rate_words()
    ok = ok and check_face_boxes_hidden()
    ok = ok and check_conclusion_skips_disabled_face()
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
