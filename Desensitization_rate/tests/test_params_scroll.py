# -*- coding: utf-8 -*-
"""参数页：小窗口应可滚动；全屏内容能放下时滚轮不得再空滚。"""

import tkinter as tk

import _bootstrap
import face_video_detector as f


def _params_canvas(app):
    return app._params_canvas


def dump(app, tag):
    c = _params_canvas(app)
    app._sync_params_scroll()
    app.root.update_idletasks()
    app.root.update()
    bbox = c.bbox("all")
    content_h = bbox[3] - bbox[1] if bbox else 0
    ch = c.winfo_height()
    before = c.yview()
    c.yview_scroll(5, "units")
    after = c.yview()
    c.yview_moveto(0)
    print(tag, "canvas_h", ch, "content_h", content_h, "fits", content_h <= ch,
          "yview_before", before, "yview_after_scroll5", after)
    return content_h, ch, before, after


def main():
    exit_code = 1
    root = tk.Tk()
    app = f.FaceVideoApp(root)
    root.geometry("1120x720")
    root.update()
    app.show_params_page()
    root.update()
    root.update_idletasks()

    small_c, small_v, _, small_after = dump(app, "small")
    small_can_scroll = small_after[0] > 0.001

    root.geometry("1920x1080+0+0")
    root.update()
    root.update_idletasks()
    app._sync_params_scroll()
    root.update()
    full_c, full_v, full_before, full_after = dump(app, "1080p")

    app._toggle_maximize()
    root.update()
    root.update_idletasks()
    app._sync_params_scroll()
    root.update()
    max_c, max_v, max_before, max_after = dump(app, "maximize")

    # 小窗口内容超出视口时必须能滚
    # 全屏若内容已放下，滚动后 yview 必须仍停在顶部
    full_ok = True
    if full_c <= full_v:
        full_ok = full_after[0] <= 0.001
    max_ok = True
    if max_c <= max_v:
        max_ok = max_after[0] <= 0.001

    # 三栏默认收起，小窗口往往一屏能放下，这时不能空滚。
    # 全部展开后内容变高，必须还能往下滚。
    sections = []

    def _walk(widget):
        if hasattr(widget, "_body") and hasattr(widget, "_expanded"):
            sections.append(widget)
        for child in widget.winfo_children():
            _walk(child)
        return

    _walk(app._params_canvas)
    for section in sections:
        if not section._expanded:
            app._toggle_param_section(section)
    root.update()
    root.update_idletasks()
    open_c, open_v, _, open_after = dump(app, "opened")
    open_can_scroll = open_c > open_v and open_after[0] > 0.001
    collapsed_ok = (not small_can_scroll) if small_c <= small_v else small_can_scroll

    print("collapsed_ok", collapsed_ok, "full_ok", full_ok, "max_ok", max_ok,
          "open_can_scroll", open_can_scroll, "sections", len(sections))
    if collapsed_ok and full_ok and max_ok and open_can_scroll and len(sections) == 3:
        print("PASS")
        exit_code = 0
    else:
        print("FAIL")
    app._on_close()
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
