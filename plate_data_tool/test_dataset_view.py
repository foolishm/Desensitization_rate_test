# -*- coding: utf-8 -*-
"""数据集页的文件名、标签和移动删除。不打开窗口。"""

import os
import shutil
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import annotate


def _touch(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
    return


class _Log(object):
    """不创建 Tk 的日志，只记下当前行和已换行的内容。"""

    def __init__(self):
        self.lines = [""]
        return

    def delete(self, start, end):
        self.lines[-1] = ""
        return

    def insert(self, index, text):
        # 换行另起一行，其余是整行替换
        if text == "\n":
            self.lines.append("")
        else:
            self.lines[-1] = text
        return

    def mark_set(self, name, index):
        return

    def see(self, index):
        return

    def get(self, start, end):
        return self.lines[-1]


class _Box(object):
    """不创建 Tk 的列表，只记录插入和删除。"""

    def __init__(self, items):
        self.items = list(items)
        self.selected = None
        return

    def delete(self, index, end=None):
        # 整表清空和删一条都要能对上界面列表
        if end == "end":
            del self.items[:]
        else:
            del self.items[index]
        return

    def insert(self, index, name):
        if index == "end":
            self.items.append(name)
        else:
            self.items.insert(index, name)
        return

    def selection_clear(self, start, end=None):
        self.selected = None
        return

    def selection_set(self, row):
        self.selected = row
        return

    def see(self, row):
        return


def _tool():
    """不跑 DataTool.__init__，避免弹出窗口。"""
    tool = annotate.DataTool.__new__(annotate.DataTool)
    tool._names = {
        "train": ["a.jpg", "b.jpg", "c.jpg"],
        "val": ["m.jpg"],
    }
    tool._filling = False
    tool._current = ("train", "b.jpg")
    tool.train_list = _Box(tool._names["train"])
    tool.val_list = _Box(tool._names["val"])
    tool.opened = []
    tool.data_root = ""
    tool.editor = type("Editor", (), {"dirty": False, "clear_image": lambda: None})()

    def _open_name(split, name):
        tool.opened.append((split, name))
        tool._current = (split, name)
        return

    tool._open_name = _open_name
    tool._save_if_dirty = lambda: None
    return tool


def _check_lists(tool):
    """内存里的文件名和界面列表一致。"""
    same = tool.train_list.items == tool._names["train"]
    same = same and tool.val_list.items == tool._names["val"]
    return same


def main():
    ok = True
    ok = ok and annotate._base_stem("car_city_plates_000000_w640") == "car_city_plates_000000"
    ok = ok and annotate._base_stem("car_city_plates_000000") == "car_city_plates_000000"
    names = annotate._related_names("car_city_plates_000000_w640.jpg", True)
    ok = ok and "car_city_plates_000000.jpg" in names
    ok = ok and "car_city_plates_000000_w640.jpg" in names
    ok = ok and annotate._related_names("only.jpg", False) == ["only.jpg"]
    box = [((10, 20), (110, 20), (110, 60), (10, 60))]
    text = annotate._label_text(200, 100, box)
    root = tempfile.mkdtemp(prefix="plate_view_")
    try:
        image = os.path.join(root, "images", "train", "sample.jpg")
        _touch(image, "")
        label = os.path.join(root, "labels", "train", "sample.txt")
        _touch(label, text)
        quads = annotate.quads_from_label(label, 200, 100)
        ok = ok and quads and quads[0][0] == (10, 20) and quads[0][2] == (110, 60)
        other = os.path.join(root, "images", "train", "sample_w640.jpg")
        _touch(other, "")
        annotate._write_existing_labels(root, ["sample.jpg", "sample_w640.jpg"], "0 0.1 0.2 0.3 0.4\n")
        written = os.path.join(root, "labels", "train", "sample_w640.txt")
        ok = ok and os.path.isfile(written)
        annotate._move_named(root, "sample.jpg", "train", "val")
        ok = ok and os.path.isfile(os.path.join(root, "images", "val", "sample.jpg"))
        ok = ok and not os.path.isfile(image)
        other_root = tempfile.mkdtemp(prefix="plate_train_")
        try:
            annotate._move_named(root, "sample.jpg", "val", "train", other_root)
            moved_image = os.path.join(other_root, "images", "train", "sample.jpg")
            moved_label = os.path.join(other_root, "labels", "train", "sample.txt")
            ok = ok and os.path.isfile(moved_image) and os.path.isfile(moved_label)
            ok = ok and not os.path.isfile(os.path.join(root, "images", "val", "sample.jpg"))
            annotate._move_named(other_root, "sample.jpg", "train", "val", root)
        finally:
            shutil.rmtree(other_root)
        annotate._delete_named(root, "sample.jpg")
        ok = ok and not os.path.isfile(os.path.join(root, "images", "val", "sample.jpg"))
        ok = ok and not os.path.isfile(os.path.join(root, "labels", "val", "sample.txt"))
    finally:
        shutil.rmtree(root)
    tool = _tool()

    def _refuse_reload():
        raise RuntimeError("reload")

    tool._reload = _refuse_reload
    tool._step(1)
    ok = ok and tool.opened == [("train", "c.jpg")]
    ok = ok and tool._names["train"] == ["a.jpg", "b.jpg", "c.jpg"]
    ok = ok and _check_lists(tool)
    tool._step(1)
    # 已经是最后一张时不再读图
    ok = ok and tool.opened == [("train", "c.jpg")]
    old_sync = annotate._sync_root_for
    old_move = annotate._move_named
    old_delete = annotate._delete_named
    annotate._sync_root_for = lambda root: None
    annotate._move_named = lambda root, filename, src, dst: None
    annotate._delete_named = lambda root, filename: None
    try:
        tool._current = ("train", "b.jpg")
        tool.opened = []
        tool._move_current()
        ok = ok and tool._names["train"] == ["a.jpg", "c.jpg"]
        ok = ok and tool._names["val"] == ["b.jpg", "m.jpg"]
        ok = ok and tool.opened == [("val", "b.jpg")]
        ok = ok and _check_lists(tool)
        tool._names = {
            "train": ["a.jpg", "b.jpg", "b_w640.jpg", "c.jpg"],
            "val": [],
        }
        tool.train_list = _Box(tool._names["train"])
        tool.val_list = _Box(tool._names["val"])
        tool._current = ("train", "b.jpg")
        tool.opened = []
        annotate._sync_root_for = lambda root: "train_data"
        tool._delete_current()
        ok = ok and tool._names["train"] == ["a.jpg", "c.jpg"]
        ok = ok and tool.opened == [("train", "c.jpg")]
        ok = ok and _check_lists(tool)
    finally:
        annotate._sync_root_for = old_sync
        annotate._move_named = old_move
        annotate._delete_named = old_delete
    quad = ((0, 0), (40, 0), (40, 20), (0, 20))
    ok = ok and annotate._nearest_edge(quad, 20, 0, 4) == 0
    ok = ok and annotate._nearest_edge(quad, 20, 10, 4) == -1
    moved = annotate._move_edge(quad, 0, 0, -5)
    ok = ok and moved == ((0, -5), (40, -5), (40, 20), (0, 20))
    ok = ok and annotate._drag_cursor("corner", quad, 0) == "size_nw_se"
    ok = ok and annotate._drag_cursor("corner", quad, 1) == "size_ne_sw"
    ok = ok and annotate._drag_cursor("edge", quad, 0) == "size_ns"
    ok = ok and annotate._drag_cursor("edge", quad, 1) == "size_we"
    ok = ok and annotate._drag_cursor(None, quad, -1) == "arrow"
    ok = ok and annotate._detect_progress("detect train 3/9") == ("train", 3, 9)
    ok = ok and annotate._detect_progress("detect val 1/2") == ("val", 1, 2)
    ok = ok and annotate._detect_progress("train labeled 1  empty 0  new 1") is None
    ok = ok and annotate._train_progress("epoch 2  trained 4/100") == ("train", 2, 4, 100)
    ok = ok and annotate._train_progress("epoch 2  val 10/20") == ("val", 2, 10, 20)
    ok = ok and annotate._train_progress(
        "epoch 2  train 0.1000 (4)  val 0.2000 (10)  thr 0.80  P 0.500  R 0.500  hit 1/2  pred 2  f1 0.500") is None
    log = _Log()
    seen = []
    # 缓冲停在 epoch 2  后面时，不能把这半行画出来，也不能拿去改进度
    line, cr = annotate._feed_marked_log(
        log, "", "\repoch 2  trained 4/2397\repoch 2  ", seen.append)
    ok = ok and line == "epoch 2  " and cr is False
    ok = ok and log.lines == ["epoch 2  trained 4/2397"]
    ok = ok and seen == ["epoch 2  trained 4/2397"]
    line, cr = annotate._feed_marked_log(log, line, "trained 8/2397", seen.append, cr)
    ok = ok and line == "epoch 2  trained 8/2397"
    ok = ok and log.lines == ["epoch 2  trained 4/2397"]
    ok = ok and seen == ["epoch 2  trained 4/2397"]
    # 行尾回车表示这一行已经写完，不用等下一批
    line, cr = annotate._feed_marked_log(log, "", "\repoch 2  trained 8/2397\r", seen.append)
    ok = ok and line == "" and cr is True
    ok = ok and log.lines == ["epoch 2  trained 8/2397"]
    ok = ok and seen[-1] == "epoch 2  trained 8/2397"
    line, cr = annotate._feed_marked_log(log, line, "\r\n", seen.append, cr)
    summary = "epoch 2  train 0.1000 (10)  val 0.2000 (2)  thr 0.80  P 0.500  R 0.500  hit 1/2  pred 2  f1 0.500"
    line, cr = annotate._feed_marked_log(log, line, summary + "\r\n", seen.append, cr)
    ok = ok and line == "" and cr is False
    ok = ok and log.lines == [summary, ""]
    ok = ok and "epoch 2  " not in seen
    ok = ok and summary in seen
    # 训练结束和验证开始挤在同一截时，两条都要改进度条，训练条才走满
    seen = []
    log = _Log()
    both = "\repoch 1  trained 2397/2397\r\repoch 1  val 331/331\r"
    line, cr = annotate._feed_marked_log(log, "", both, seen.append)
    ok = ok and seen == ["epoch 1  trained 2397/2397", "epoch 1  val 331/331"]
    ok = ok and log.lines == ["epoch 1  val 331/331"]
    # 验证走完后紧跟汇总和下一轮，验证条也要先记到最后一张
    seen = []
    log = _Log()
    tail = (
        "\repoch 1  val 331/331\r"
        "epoch 1  train 0.1 (2397)  val 0.2 (331)  thr 0.80  P 0.5  R 0.5  hit 1/2  pred 2  f1 0.5\r\n"
        "\repoch 2  trained 4/2397\r")
    line, cr = annotate._feed_marked_log(log, "", tail, seen.append)
    ok = ok and "epoch 1  val 331/331" in seen
    ok = ok and "epoch 2  trained 4/2397" in seen
    ok = ok and log.lines == [
        "epoch 1  train 0.1 (2397)  val 0.2 (331)  thr 0.80  P 0.5  R 0.5  hit 1/2  pred 2  f1 0.5",
        "epoch 2  trained 4/2397",
    ]
    if not ok:
        raise SystemExit(1)
    print("ok")
    return


if __name__ == "__main__":
    main()
