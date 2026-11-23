# -*- coding: utf-8 -*-
"""已检测帧用预处理缓存画框；未检测帧不画、不现场检测。"""

import numpy as np
import tkinter as tk

import _bootstrap
import face_video_detector as f


def _green_at(img, y, x):
    """检测框是 BGR 绿色 (0, 255, 0)。"""
    pix = img[y, x]
    return int(pix[1]) >= 200 and int(pix[0]) <= 40 and int(pix[2]) <= 40


def main():
    exit_code = 1
    root = tk.Tk()
    root.withdraw()
    view = f._VideoView(root, "原视频", lambda: None, config_key="show_boxes_src")
    view.show_boxes = True
    view.face_boxes_by_frame = {0: [(0, 0, 80, 80)]}
    view.detected_frames = 1
    frame = np.zeros((200, 200, 3), dtype=np.uint8)

    # 已检测帧：必须用预处理缓存框
    stored = view._draw_boxes(frame.copy(), 0)
    stored_ok = _green_at(stored, 1, 1)

    # 未检测帧：不画缓存框，也不现场检测
    view.detected_frames = 0
    undet = view._draw_boxes(frame.copy(), 0)
    undet_ok = not _green_at(undet, 1, 1)

    root.destroy()
    if stored_ok and undet_ok:
        print("PASS: detected uses cache, undetected draws nothing")
        exit_code = 0
    else:
        print(
            "FAIL: stored_ok=%s undet_ok=%s" % (stored_ok, undet_ok)
        )
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
