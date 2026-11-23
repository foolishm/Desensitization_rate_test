# -*- coding: utf-8 -*-
"""主窗口可缩放下限，以及两块滚动区的描边和内底。"""

import tkinter as tk

import _bootstrap  # noqa: F401
import face_video_detector as f
from app.theme import BG_PANEL, BORDER


def main():
    root = tk.Tk()
    app = f.FaceVideoApp(root)
    root.update_idletasks()
    ok = True
    try:
        ok = ok and root.geometry().startswith("1280x720")
        ok = ok and root.minsize()[1] == 600
        ok = ok and root.minsize()[0] >= 980
        ok = ok and int(app._desens_right.cget("width")) == 460
        ok = ok and not hasattr(app, "_detect_pane")
        ok = ok and app._stats_frame.cget("highlightbackground") == BORDER
        ok = ok and app._stats_frame.cget("bg") == BG_PANEL
        ok = ok and app._miss_frame.cget("highlightbackground") == BORDER
        ok = ok and app._miss_frame.cget("bg") == BG_PANEL
        # 标题在列表框外面
        ok = ok and not app._widget_is_under(app.lbl_miss_title, app._miss_frame)
        ok = ok and not app._widget_is_under(app.lbl_miss_title, app._stats_frame)
    finally:
        try:
            app._on_close()
        except Exception:
            root.destroy()
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
