# -*- coding: utf-8 -*-
"""采集页：只列出车牌漏脱敏，并能在三个页签之间切换。"""

import tkinter as tk

import _bootstrap  # noqa: F401
import face_video_detector as f


def _check_steps():
    """步长抽帧、矩形转四边形、待保存列表按帧号合并。"""
    frames = f.step_frame_indices(0, 10, 3, 100)
    ok = frames == [0, 10, 20]
    ok = ok and f.step_frame_indices(95, 10, 5, 100) == [95]
    ok = ok and f.step_frame_indices(-1, 10, 3, 100) == []
    ok = ok and f.step_frame_indices(0, 0, 3, 100) == []
    misses = list(range(0, 500))
    sampled = f.sample_marked_frames(misses, 0, 10, 20)
    ok = ok and sampled == list(range(0, 200, 10))
    # 步长按漏检条数计。4 条里隔 10 条只能取到第一条
    ok = ok and f.sample_marked_frames([3, 8, 12, 40], 0, 10, 20) == [3]
    sparse = [10, 11, 12, 20, 21, 22, 30, 31, 32, 40, 41, 42]
    ok = ok and f.sample_marked_frames(sparse, 0, 3, 4) == [10, 20, 30, 40]
    # 起点之前的漏检不占步长。剩下从第 21 帧起，隔 2 条取
    ok = ok and f.sample_marked_frames(sparse, 21, 2, 3) == [21, 30, 32]
    quads = f.rects_to_quads([(1, 2, 10, 4), (0, 0, 0, 3)])
    ok = ok and quads == [((1, 2), (11, 2), (11, 6), (1, 6))]
    pending = []
    f.upsert_pending(pending, 20, quads, 2.5)
    f.upsert_pending(pending, 5, [], None)
    f.upsert_pending(pending, 20, [], 2.5)
    ok = ok and [item["index"] for item in pending] == [5, 20]
    ok = ok and pending[1]["boxes"] == []
    ok = ok and f.next_pending_index(pending, 5) == 20
    ok = ok and f.next_pending_index(pending, 20) is None
    marks = [10, 20, 30, 40, 50]
    ok = ok and f.neighbor_frame(marks, 20, True) == 30
    ok = ok and f.neighbor_frame(marks, 20, False) == 10
    ok = ok and f.neighbor_frame(marks, 50, True) is None
    ok = ok and f.neighbor_frame(marks, 10, False) is None
    # 跳过帧数按列表条数计。当前这一条不计入。不在列表里时从紧邻的一条开始数
    ok = ok and f.neighbor_frame(marks, 20, True, 2) == 40
    ok = ok and f.neighbor_frame(marks, 30, False, 2) == 10
    ok = ok and f.neighbor_frame(marks, 20, False, 2) is None
    ok = ok and f.neighbor_frame(marks, 20, True, 4) is None
    ok = ok and f.neighbor_frame(marks, 25, True, 1) == 30
    ok = ok and f.neighbor_frame(marks, 25, True, 2) == 40
    ok = ok and f.neighbor_frame(marks, 25, False, 2) == 10
    ok = ok and "负样本" in f.pending_line(5, 0, None, 25)
    ok = ok and "2框" in f.pending_line(20, 2, 65, 25)
    ok = ok and "01:05" in f.pending_line(20, 2, 65, 25)
    return ok


def _check_rows():
    """人脸漏检和已经脱敏的车牌不进入采集列表，剩下的按原帧号排序。"""
    report = {
        "src": {"fps": 25},
        "rows": [
            {"src_frame": 20, "src_plates": 1, "dst_plates": 1, "src_time": 2},
            {"src_frame": 10, "src_plates": 1, "dst_plates": 0, "src_time": 1},
            {"src_frame": 8, "src_faces": 1, "src_plates": 0, "dst_plates": 0},
            {"src_frame": 30, "src_plates": 2, "dst_plates": 1, "src_time": 65},
        ],
    }
    rows = f.plate_miss_rows(report)
    ok = [item["src_frame"] for item in rows] == [20, 30]
    ok = ok and "已采集" in f.collect_line(rows[0], True, 25)
    ok = ok and "未采集" in f.collect_line(rows[1], False, 25)
    ok = ok and f.collect_line(rows[0], False, 25).startswith("00:02")
    ok = ok and "01:05" in f.collect_line(rows[1], False, 25)
    ok = ok and f.plate_miss_rows(None) == []
    return ok


def _check_pages():
    """采集页能打开，切回检测页后采集快捷键不再挂着。"""
    root = tk.Tk()
    app = f.FaceVideoApp(root)
    root.update_idletasks()
    ok = True
    try:
        ok = ok and app.btn_page_collect.cget("text") == "采集"
        app.show_collect_page()
        root.update_idletasks()
        ok = ok and app.page_collect.winfo_ismapped()
        ok = ok and not app.page_detect.winfo_ismapped()
        ok = ok and app._collect_keys
        ok = ok and app.lbl_collect_empty.cget("text") == "请先在检测页完成一次检测"
        ok = ok and app.btn_auto_step.cget("text") == "按步长提取"
        ok = ok and app.btn_auto_miss.cget("text") == "提取漏检"
        ok = ok and app.btn_pending_save.cget("text") == "确认采集"
        ok = ok and app.nav_mode_var.get() == "pending"
        ok = ok and app._nav_mode_btns["miss"].cget("text") == "漏检"
        ok = ok and app._nav_mode_btns["video"].cget("text") == "视频帧"
        app._set_nav_mode("video")
        ok = ok and app.nav_mode_var.get() == "video"
        ok = ok and app.lbl_collect_auto.cget("text") == "B / N 按视频帧跳"
        app._extract_by_step()
        ok = ok and app.lbl_collect_auto.cget("text") == "请先打开原视频"
        app._extract_misses()
        ok = ok and app.lbl_collect_auto.cget("text") == "请先打开原视频"
        misses = []
        for index in range(80):
            misses.append({
                "src_frame": index * 10, "src_plates": 1, "dst_plates": 1, "src_time": index,
            })
        app.last_desens_report = {"src": {"fps": 25}, "rows": misses}
        app._refresh_collect_list()
        root.update_idletasks()
        app.collect_list.yview_moveto(0.45)
        root.update_idletasks()
        before = app.collect_list.yview()[0]
        app.collect_list.selection_set(40)
        app._refresh_collect_list()
        root.update_idletasks()
        after = app.collect_list.yview()[0]
        ok = ok and abs(after - before) < 0.08
        ok = ok and app.lbl_collect_wait.cget("text") == "请先在检测页导入原视频"
        app.view_src.video_path = r"E:\no_such_collect_video.mp4"
        app.show_collect_page()
        root.update_idletasks()
        # 检测页已经有原视频路径时，不能再提示去导入
        ok = ok and app.lbl_collect_wait.cget("text") != "请先在检测页导入原视频"
        app.view_src.video_path = None
        app.show_detect_page()
        root.update_idletasks()
        ok = ok and app.page_detect.winfo_ismapped()
        ok = ok and not app.page_collect.winfo_ismapped()
        ok = ok and not app._collect_keys
        app.show_params_page()
        root.update_idletasks()
        ok = ok and app.page_params.winfo_ismapped()
        ok = ok and not app.page_collect.winfo_ismapped()
    finally:
        try:
            app._on_close()
        except Exception:
            root.destroy()
    return ok


def main():
    ok = _check_steps() and _check_rows() and _check_pages()
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
