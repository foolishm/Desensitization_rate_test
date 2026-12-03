# -*- coding: utf-8 -*-
"""视频下方摘要要同时写出人脸帧数和车牌帧数。"""

import _bootstrap  # noqa: F401

import face_video_detector as f
from app import settings as cfg


class _Label(object):
    def __init__(self):
        self.text = ""

    def config(self, text):
        self.text = text
        return


class _View(object):
    def __init__(self, path):
        self.video_path = path
        self.width = 640
        self.height = 360
        self.fps = 25.0
        self.lbl_info = _Label()

    def playback_frames_text(self):
        return "当前帧：1 / 10"


def main():
    exit_code = 1
    old_face = cfg.FACE_DETECT_ENABLED
    old_plate = cfg.PLATE_DETECT_ENABLED
    app = f.FaceVideoApp.__new__(f.FaceVideoApp)
    src = _View("src.mp4")
    dst = _View("dst.mp4")
    app.view_dst = dst
    info = {
        "faces": [(0, [(1, 1, 2, 2)])],
        "plates": [(0, [(3, 3, 4, 4)]), (2, [(5, 5, 6, 6)])],
        "mosaics": {1: {}},
    }
    ok = True
    try:
        cfg.FACE_DETECT_ENABLED = True
        cfg.PLATE_DETECT_ENABLED = True
        app._update_view_analyze_label(src, 100, 10, 10, info)
        text = src.lbl_info.text
        ok = ok and "1 人脸帧" in text and "2 车牌帧" in text
        app._update_view_analyze_label(dst, 100, 10, 10, info)
        dst_text = dst.lbl_info.text
        ok = ok and "2 车牌帧" in dst_text and "马赛克帧：1 帧" in dst_text
        cfg.PLATE_DETECT_ENABLED = False
        app._update_view_analyze_label(src, 100, 10, 10, info)
        off = src.lbl_info.text
        ok = ok and "车牌未检测" in off and "1 人脸帧" in off
        cfg.FACE_DETECT_ENABLED = False
        cfg.PLATE_DETECT_ENABLED = True
        app._update_view_analyze_label(src, 40, 4, 10, None)
        pending = src.lbl_info.text
        ok = ok and "人脸未检测" in pending and "检出车牌帧：分析中…" in pending
    finally:
        cfg.FACE_DETECT_ENABLED = old_face
        cfg.PLATE_DETECT_ENABLED = old_plate
    if ok:
        print("PASS")
        exit_code = 0
    else:
        print("FAIL")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
