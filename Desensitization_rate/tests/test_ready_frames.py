# -*- coding: utf-8 -*-
"""分析未结束时，顺播取预处理留下的帧，不依赖第二路顺序读。"""

import tkinter as tk

import numpy as np

import _bootstrap
import face_video_detector as f


def main():
    root = tk.Tk()
    root.withdraw()
    view = f.VideoView(root, "原视频", lambda path=None: None)
    ok = True
    try:
        view.keep_decoded_frame(1, "a")
        view.keep_decoded_frame(2, "b")
        # 没在播放时只留最新一帧
        ok = ok and view.take_decoded_frame(1) is None
        ok = ok and view.take_decoded_frame(2) == "b"
        view.playing = True
        view._decode_idx = 3
        view.keep_decoded_frame(4, "c")
        view.keep_decoded_frame(5, "d")
        view.keep_decoded_frame(2, "old")
        ok = ok and view.take_decoded_frame(2) is None
        ok = ok and view.take_decoded_frame(4) == "c"
        ok = ok and view.take_decoded_frame(5) == "d"
        ok = ok and view.take_decoded_frame(6) is None
        view._last_cw = 320
        view._last_ch = 180
        big = np.zeros((1080, 1920, 3), np.uint8)
        fitted = view._fit_for_display(big)
        ok = ok and fitted.shape[1] <= 320 and fitted.shape[0] <= 180
        ok = ok and view._fit_for_display(fitted) is fitted
    finally:
        root.destroy()
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
