# -*- coding: utf-8 -*-
"""采集页：按检测页的车牌漏脱敏时刻跳到原视频，并用车牌数据工具的方式框选。"""

import importlib.util
import os

import tkinter as tk
from tkinter import ttk

from app import settings as cfg
from app.paths import _project_root
from app.theme import ACCENT, BG, BG_CARD, BG_HOVER, BG_PANEL, BORDER, FG, FG_MUTED
from app.ui.desens import DesensMixin


def plate_miss_rows(report):
    """本次检测里仍被检出的车牌帧。人脸漏检不收进来。"""
    rows = []
    # 还没有检测结果时列表为空
    if report:
        for row in report.get("rows") or []:
            # 原视频有牌，且对齐后的脱敏帧仍检出牌
            if row.get("src_plates", 0) > 0 and row.get("dst_plates", 0) > 0:
                rows.append(row)
        rows.sort(key=lambda item: item.get("src_frame", 0))
    return rows


def collect_line(row, saved, src_fps):
    """列表一行：原视频时间、帧号、是否已经写入训练集。"""
    clock = DesensMixin._miss_clock(row.get("src_frame") or 0, src_fps)
    # 检测结果带了时间戳时，用时间戳而不是帧号除帧率
    if row.get("src_time") is not None:
        clock = DesensMixin._clock_hms(row["src_time"])
    state = "已采集" if saved else "未采集"
    text = "%s  原帧%d  %s" % (clock, row.get("src_frame") or 0, state)
    return text


def step_frame_indices(start, step, count, total):
    """从起点按步长取帧号。取满数量或到视频结尾就停。"""
    frames = []
    # 步长、数量、起点不合法时不抽
    if step >= 1 and count >= 1 and total > 0 and start >= 0 and start < total:
        index = start
        while len(frames) < count and index < total:
            frames.append(index)
            index += step
    return frames


def sample_marked_frames(indices, start, step, count):
    """起点之后的漏检帧按条数间隔取。步长 10 表示隔 10 条漏检取一张，最多 count 张。"""
    picked = []
    # 步长或数量不合法时一张都不取
    if step >= 1 and count >= 1 and start >= 0:
        eligible = [int(index) for index in indices if index >= start]
        slot = 0
        # 第 0 条、第 step 条、第 2*step 条，间隔按漏检条数而不是视频帧号
        while slot < len(eligible) and len(picked) < count:
            picked.append(eligible[slot])
            slot += step
    return picked


def rects_to_quads(rects):
    """检测框是左上角加宽高。标注器用四个角，按左上、右上、右下、左下排。"""
    quads = []
    for rect in rects or []:
        x = int(rect[0])
        y = int(rect[1])
        width = int(rect[2])
        height = int(rect[3])
        # 没有面积的框不带进待保存列表
        if width > 0 and height > 0:
            quads.append((
                (x, y),
                (x + width, y),
                (x + width, y + height),
                (x, y + height),
            ))
    return quads


def copy_quads(quads):
    """复制框，避免画面上的改动直接改到列表里。"""
    copied = []
    for quad in quads or []:
        copied.append(tuple((int(point[0]), int(point[1])) for point in quad))
    return copied


def upsert_pending(items, index, boxes, src_time):
    """按帧号放入待保存列表。同一帧已在列表里时换成这次的框。"""
    found = None
    for item in items:
        if item["index"] == index:
            found = item
    # 新帧插进去后按帧号排，下一帧就是列表里的下一项
    if found is None:
        items.append({
            "index": int(index),
            "boxes": copy_quads(boxes),
            "src_time": src_time,
        })
        items.sort(key=lambda item: item["index"])
    else:
        found["boxes"] = copy_quads(boxes)
        found["src_time"] = src_time
    return items


def next_pending_index(items, current):
    """待保存列表里，比当前帧号更大的第一帧。没有时返回 None。"""
    nxt = None
    for item in items:
        if item["index"] > current:
            nxt = item["index"]
            break
    return nxt


def neighbor_frame(indices, current, forward, step=1):
    """按列表条数前进或后退。步长 1 是相邻一条。条数不够时返回 None。"""
    found = None
    ordered = []
    seen = set()
    for index in sorted(int(item) for item in indices):
        # 同一帧只算一条
        if index not in seen:
            seen.add(index)
            ordered.append(index)
    # 步长不合法时不跳
    if step >= 1:
        if forward:
            ahead = [index for index in ordered if index > current]
            # 当前帧不在列表里时，从紧邻的下一条开始数
            if step <= len(ahead):
                found = ahead[step - 1]
        else:
            behind = [index for index in ordered if index < current]
            # 从紧邻的上一条往回数第 step 条
            if step <= len(behind):
                found = behind[-step]
    return found


def pending_line(index, box_count, src_time, src_fps):
    """待保存一行：时间、帧号、框数。没有框时标成负样本。"""
    clock = DesensMixin._miss_clock(index, src_fps)
    # 有检测时间戳时不用帧号除帧率
    if src_time is not None:
        clock = DesensMixin._clock_hms(src_time)
    kind = "负样本" if box_count <= 0 else "%d框" % box_count
    text = "%s  帧%d  %s" % (clock, index, kind)
    return text


def _dataset_module():
    """加载车牌数据工具。和本仓库并列放置，找不到时返回 None。"""
    path = os.path.join(os.path.dirname(_project_root()), "plate_data_tool", "annotate.py")
    module = None
    # 数据工具不在旁边时，采集页只提示，不打断检测
    if os.path.isfile(path):
        spec = importlib.util.spec_from_file_location("plate_dataset_annotate", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return module


def _page_annotator(module):
    """嵌进主窗口的标注器。框选和保存沿用数据工具，不另开窗口。"""

    class PageAnnotator(module.DatasetAnnotator):
        def __init__(self, video_path, on_saved=None, on_hold=None, on_hold_next=None,
                     on_hold_prev=None, on_show_pending=None):
            self._on_saved = on_saved
            self._on_hold = on_hold
            self._on_hold_next = on_hold_next
            self._on_hold_prev = on_hold_prev
            self._on_show_pending = on_show_pending
            self.side_panel = None
            module.DatasetAnnotator.__init__(self, video_path)

        def _remember(self, notify=True):
            """确认后写 json 和图片标签。整批写入时先不刷新列表。"""
            module.DatasetAnnotator._remember(self)
            # 列表还没挂上，或这一批还没写完时只落盘
            if notify and self._on_saved is not None:
                self._on_saved()
            return

        def _on_quit(self):
            """Q 和 Esc 只把当前帧记入待保存列表，不写入训练集。"""
            # 采集页有待保存回调时不落盘
            if self._on_hold is not None:
                self._on_hold()
            else:
                self._remember()
            return

        def _on_next(self):
            """N 把当前帧记入待保存列表，再按采集页所选依据前进。"""
            # 没有待保存回调时仍按数据工具原来的步长前进并落盘
            if self._on_hold_next is not None:
                self._on_hold_next()
            else:
                module.DatasetAnnotator._on_next(self)
            return

        def _on_prev(self):
            """离开当前帧前先把改过的框记入待保存列表，不写入训练集。"""
            if self.dirty and self._on_hold is not None:
                self._on_hold()
            self.dirty = False
            module.PlateAnnotator._on_prev(self)
            # 后退落到待保存帧时，仍显示列表里的框
            if self._on_show_pending is not None:
                self._on_show_pending(self.index)
            return

        def _on_jump(self):
            """跳帧前先把改过的框记入待保存列表，不写入训练集。"""
            if self.dirty and self._on_hold is not None:
                self._on_hold()
            self.dirty = False
            module.PlateAnnotator._on_jump(self)
            if self._on_show_pending is not None:
                self._on_show_pending(self.index)
            return

        def _on_key(self, event):
            """S 只记下当前帧。B 后退，P 不再后退。其余按键交给原来的标注器。"""
            result = None
            focused = None
            if self.root is not None:
                focused = self.root.focus_get()
            typing = focused == self.skip_entry
            key = event.keysym.lower()
            # 正在改跳过帧数时，字母留给输入框
            if not typing and key == "s" and self._on_hold is not None:
                self._on_hold()
                self._show()
                result = "break"
            elif not typing and key == "b" and self._on_hold_prev is not None:
                self._on_hold_prev()
                result = "break"
            elif not typing and key == "p" and self._on_hold_prev is not None:
                # 采集页后退改到 B
                result = "break"
            else:
                result = module.PlateAnnotator._on_key(self, event)
            return result

        def _toggle_fullscreen(self):
            """全屏留给主窗口自己的标题栏，这里不再改窗口尺寸。"""
            return

        def _lines(self):
            """去掉独立窗口才有的全屏说明。"""
            lines = []
            for line in module.DatasetAnnotator._lines(self):
                # F11 / Q 关闭属于独立标注窗口，嵌进来后不提示
                if line.startswith("F11") or line.startswith("Q "):
                    continue
                # N 不再直接写入训练集，B / N 都先记下再按左侧选项跳
                if line.startswith("N "):
                    line = "S 只记下当前帧"
                if line.startswith("P "):
                    line = "B 记下并后退   N 记下并前进"
                lines.append(line)
            lines.append("视频帧按跳过帧数，其余按左侧列表")
            lines.append("确认采集后才写入训练集")
            return lines

        def attach(self, host, root):
            """把画面和右侧操作放进采集页。窗口还没撑开时先按较小尺寸画。"""
            self.root = root
            self.area_w = 640
            self.area_h = 360
            self._build_embedded(host)
            self._reset_view()
            self._show()
            host.after_idle(self._sync_area)
            return

        def _build_embedded(self, host):
            """左侧画面、右侧步长和训练/验证集。不创建新的 Tk。"""
            host.grid_rowconfigure(0, weight=1)
            host.grid_columnconfigure(0, weight=1)
            self.video_box = tk.Frame(host, bg="black")
            self.video_box.grid(row=0, column=0, sticky="nsew")
            self.video_label = tk.Label(self.video_box, bg="black", bd=0)
            self.video_label.place(x=0, y=0)
            self.side_panel = tk.Frame(host, width=self.panel_w, bg="#2b2b2b")
            self.side_panel.grid(row=0, column=1, sticky="ns")
            self.side_panel.grid_propagate(False)
            ui_font = ("Microsoft YaHei", 12)
            tk.Label(
                self.side_panel, text="跳过帧数", fg="white", bg="#2b2b2b", font=ui_font,
            ).pack(anchor="w", padx=16, pady=(20, 6))
            self.skip_var = tk.StringVar(value=str(self.step))
            self.skip_entry = tk.Entry(
                self.side_panel, textvariable=self.skip_var, font=ui_font, width=10)
            self.skip_entry.pack(anchor="w", padx=16)
            tk.Button(
                self.side_panel, text="确认", command=self._confirm_skip, font=ui_font,
            ).pack(anchor="w", padx=16, pady=(8, 0))
            self.split_var = tk.StringVar(value=self.split)
            tk.Label(
                self.side_panel, text="保存到", fg="white", bg="#2b2b2b", font=ui_font,
            ).pack(anchor="w", padx=16, pady=(16, 6))
            self.btn_split_train = tk.Button(
                self.side_panel, text="训练集", command=lambda: self._choose_split("train"),
                font=ui_font, relief="flat", bd=0, padx=12, pady=4)
            self.btn_split_train.pack(anchor="w", padx=16)
            self.btn_split_val = tk.Button(
                self.side_panel, text="验证集", command=lambda: self._choose_split("val"),
                font=ui_font, relief="flat", bd=0, padx=12, pady=4)
            self.btn_split_val.pack(anchor="w", padx=16, pady=(6, 0))
            self._paint_split()
            self._pack_scale_choices(self.side_panel)
            self.help_var = tk.StringVar()
            tk.Label(
                self.side_panel, textvariable=self.help_var, justify="left", anchor="nw",
                fg="#f0f0f0", bg="#2b2b2b", font=ui_font, wraplength=self.panel_w - 32,
            ).pack(anchor="nw", fill="both", expand=True, padx=16, pady=16)
            self.video_label.bind("<Button-1>", lambda e: self._mouse("down", e))
            self.video_label.bind("<B1-Motion>", lambda e: self._mouse("move", e))
            self.video_label.bind("<ButtonRelease-1>", lambda e: self._mouse("up", e))
            self.video_label.bind("<Button-3>", lambda e: self._mouse("right", e))
            self.video_label.bind("<Motion>", lambda e: self._mouse("move", e))
            self.video_label.bind("<MouseWheel>", self._on_wheel)
            self.video_label.bind("<Button-2>", self._on_pan_down)
            self.video_label.bind("<B2-Motion>", self._on_pan_move)
            self.video_label.bind("<ButtonRelease-2>", self._on_pan_up)
            self.video_box.bind("<Configure>", self._on_box_configure)
            self.video_label.configure(takefocus=1)
            return

        def release_widgets(self):
            """关掉解码，并拆掉嵌进来的控件。"""
            self.close()
            box = self.video_box
            side = self.side_panel
            # 控件可能还没建好
            if box is not None:
                box.destroy()
                self.video_box = None
            if side is not None:
                side.destroy()
                self.side_panel = None
            return

    return PageAnnotator


class CollectMixin(object):
    """第三个页签。列表来自检测结果，框选写入车牌数据工具的数据集。"""

    def _build_collect_page(self, parent):
        """左侧漏检和待保存，右侧留给标注画面。"""
        self._collect_rows = []
        self._pending = []
        self._collect_ann = None
        self._collect_keys = False
        self._collect_module = None
        self._collect_filling = False
        self._pending_filling = False
        left = tk.Frame(parent, bg=BG_CARD, width=300,
                        highlightthickness=1, highlightbackground=BORDER)
        left.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 12))
        left.pack_propagate(False)
        ui_font = ("Microsoft YaHei UI", 9)
        self.lbl_collect_title = tk.Label(
            left, text="漏脱敏车牌", bg=BG_CARD, fg=FG,
            font=("Microsoft YaHei UI", 10, "bold"), anchor="w")
        self.lbl_collect_title.pack(fill=tk.X, padx=12, pady=(12, 6))
        box = tk.Frame(left, bg=BG_PANEL, highlightthickness=1, highlightbackground=BORDER)
        box.pack(fill=tk.BOTH, expand=True, padx=8, pady=(0, 4))
        scroll = ttk.Scrollbar(box, orient=tk.VERTICAL)
        self.collect_list = tk.Listbox(
            box, bg=BG_PANEL, fg=FG, selectbackground=ACCENT,
            selectforeground="#ffffff", activestyle="none",
            relief=tk.FLAT, highlightthickness=0, bd=0,
            font=ui_font, yscrollcommand=scroll.set)
        scroll.config(command=self.collect_list.yview)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.collect_list.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.collect_list.bind("<<ListboxSelect>>", self._on_collect_pick)
        self.lbl_collect_empty = tk.Label(
            box, text="请先在检测页完成一次检测", bg=BG_PANEL, fg=FG_MUTED,
            font=ui_font, wraplength=240, justify="center")
        self.lbl_collect_empty.place(relx=0.5, rely=0.5, anchor="center")
        form = tk.Frame(left, bg=BG_CARD)
        form.pack(fill=tk.X, padx=8, pady=(4, 4))
        self.auto_start_var = tk.StringVar(value="0")
        self.auto_step_var = tk.StringVar(value="10")
        self.auto_count_var = tk.StringVar(value="20")
        self._pack_auto_field(form, "起点", self.auto_start_var)
        self.btn_auto_here = tk.Button(
            form, text="当前帧", command=self._use_current_start, font=ui_font)
        self.btn_auto_here.grid(row=0, column=2, padx=(6, 0), sticky="w")
        self._pack_auto_field(form, "步长", self.auto_step_var, row=1)
        self._pack_auto_field(form, "数量", self.auto_count_var, row=1, column=2)
        self.btn_auto_step = tk.Button(
            form, text="按步长提取", command=self._extract_by_step, font=ui_font)
        self.btn_auto_step.grid(row=2, column=0, columnspan=2, pady=(6, 0), sticky="w")
        self.btn_auto_miss = tk.Button(
            form, text="提取漏检", command=self._extract_misses, font=ui_font)
        self.btn_auto_miss.grid(row=2, column=2, pady=(6, 0), sticky="w")
        self.nav_mode_var = tk.StringVar(value="pending")
        self._nav_mode_btns = {}
        nav = tk.Frame(form, bg=BG_CARD)
        nav.grid(row=3, column=0, columnspan=4, sticky="w", pady=(6, 0))
        tk.Label(
            nav, text="B/N", bg=BG_CARD, fg=FG, font=ui_font,
        ).pack(side=tk.LEFT)
        for mode, text in (("miss", "漏检"), ("pending", "待保存"), ("video", "视频帧")):
            button = tk.Button(
                nav, text=text, font=ui_font, relief=tk.FLAT, cursor="hand2",
                command=lambda chosen=mode: self._set_nav_mode(chosen))
            button.pack(side=tk.LEFT, padx=(4, 0))
            self._nav_mode_btns[mode] = button
        self._paint_nav_mode()
        tk.Label(
            left, text="待保存", bg=BG_CARD, fg=FG,
            font=("Microsoft YaHei UI", 10, "bold"), anchor="w",
        ).pack(fill=tk.X, padx=12, pady=(8, 6))
        pending_box = tk.Frame(left, bg=BG_PANEL, highlightthickness=1, highlightbackground=BORDER)
        pending_box.pack(fill=tk.BOTH, expand=True, padx=8, pady=(0, 4))
        pending_scroll = ttk.Scrollbar(pending_box, orient=tk.VERTICAL)
        self.pending_list = tk.Listbox(
            pending_box, bg=BG_PANEL, fg=FG, selectbackground=ACCENT,
            selectforeground="#ffffff", activestyle="none",
            relief=tk.FLAT, highlightthickness=0, bd=0,
            font=ui_font, yscrollcommand=pending_scroll.set)
        pending_scroll.config(command=self.pending_list.yview)
        pending_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.pending_list.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.pending_list.bind("<<ListboxSelect>>", self._on_pending_pick)
        actions = tk.Frame(left, bg=BG_CARD)
        actions.pack(fill=tk.X, padx=8, pady=(0, 4))
        self.btn_pending_delete = tk.Button(
            actions, text="删除", command=self._delete_pending, font=ui_font)
        self.btn_pending_delete.pack(side=tk.LEFT)
        self.btn_pending_clear = tk.Button(
            actions, text="全部删除", command=self._clear_pending, font=ui_font)
        self.btn_pending_clear.pack(side=tk.LEFT, padx=(8, 0))
        self.btn_pending_save = tk.Button(
            actions, text="确认采集", command=self._commit_pending, font=ui_font)
        self.btn_pending_save.pack(side=tk.LEFT, padx=(8, 0))
        self.lbl_collect_auto = tk.Label(
            left, text="", bg=BG_CARD, fg=FG_MUTED, anchor="w", justify="left",
            font=ui_font, wraplength=276)
        self.lbl_collect_auto.pack(fill=tk.X, padx=12, pady=(0, 8))
        self._collect_host = tk.Frame(parent, bg=BG)
        self._collect_host.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.lbl_collect_wait = tk.Label(
            self._collect_host, text="请先在检测页导入原视频", bg=BG, fg=FG_MUTED,
            font=("Microsoft YaHei UI", 11))
        self.lbl_collect_wait.place(relx=0.5, rely=0.5, anchor="center")
        return

    def _pack_auto_field(self, parent, label, variable, row=0, column=0):
        """一行：标签加输入框。起点在第 0 行，步长和数量在第 1 行。"""
        tk.Label(
            parent, text=label, bg=BG_CARD, fg=FG, font=("Microsoft YaHei UI", 9),
        ).grid(row=row, column=column, sticky="w", pady=(2, 0))
        entry = tk.Entry(
            parent, textvariable=variable, font=("Microsoft YaHei UI", 9), width=6)
        entry.grid(row=row, column=column + 1, sticky="w", padx=(4, 8), pady=(2, 0))
        return entry

    def _collect_video_path(self):
        """当前原视频。检测结果里的路径优先，否则用预览窗口已经打开的文件。"""
        path = ""
        info = getattr(self, "src_info", None)
        view = getattr(self, "view_src", None)
        # 分析完成后以报告用的那条路径为准
        if info and info.get("path"):
            path = info["path"]
        elif view is not None and view.video_path:
            path = view.video_path
        return path

    def _dataset_annotate(self):
        """数据工具只加载一次。"""
        module = self._collect_module
        # 第一次打开采集页时再去找旁边的标注程序
        if module is None:
            module = _dataset_module()
            self._collect_module = module
        return module

    def _close_collect_ann(self):
        """释放标注用的解码器。没有打开过时直接返回。"""
        ann = getattr(self, "_collect_ann", None)
        # 还没进入采集页
        if ann is not None:
            ann.release_widgets()
            self._collect_ann = None
        det = getattr(self, "_collect_score", None)
        # 自动采集为了收紧 X_V1.0 的框，可能开过一个检测器
        if det is not None:
            det.close()
            self._collect_score = None
        return

    def _sync_collect_video(self, open_now=None):
        """原视频换了就拆掉旧标注。人正在看采集页时立刻打开新视频。"""
        path = self._collect_video_path()
        ann = getattr(self, "_collect_ann", None)
        current = ""
        if ann is not None:
            current = ann.video_path
        same = False
        # 两边都有路径时按绝对路径比较，避免同一文件写法不同
        if path and current:
            same = os.path.abspath(path) == os.path.abspath(current)
        elif not path and not current:
            same = True
        if not same:
            self._close_collect_ann()
        if open_now is None:
            page = getattr(self, "page_collect", None)
            # 刚 pack 上来时 ismapped 仍可能是假，调用方要打开时直接传入
            open_now = page is not None and bool(page.winfo_ismapped())
        if open_now and path and self._collect_ann is None:
            self._open_collect_ann(path)
        self._refresh_collect_wait()
        return

    def _open_collect_ann(self, path):
        """打开原视频并嵌进采集页。打不开时留下提示。"""
        module = self._dataset_annotate()
        opened = False
        # 数据工具不在仓库旁边
        if module is None:
            self.lbl_collect_wait.config(text="未找到车牌数据工具，无法采集")
            self.lbl_collect_wait.place(relx=0.5, rely=0.5, anchor="center")
        else:
            ann = None
            try:
                ann = _page_annotator(module)(
                    path,
                    on_saved=self._refresh_collect_list,
                    on_hold=self._hold_current,
                    on_hold_next=self._hold_and_next,
                    on_hold_prev=self._hold_and_prev,
                    on_show_pending=self._overlay_if_pending,
                )
                # 视频打不开时不留一个空的标注器
                if ann.cap is not None and ann.cap.isOpened() and ann.frame is not None:
                    ann.attach(self._collect_host, self.root)
                    self._collect_ann = ann
                    opened = True
                else:
                    ann.close()
                    self.lbl_collect_wait.config(text="无法打开原视频")
                    self.lbl_collect_wait.place(relx=0.5, rely=0.5, anchor="center")
            except Exception:
                if ann is not None:
                    ann.close()
                self._collect_ann = None
                self.lbl_collect_wait.config(text="无法打开原视频")
                self.lbl_collect_wait.place(relx=0.5, rely=0.5, anchor="center")
        if opened:
            self.lbl_collect_wait.place_forget()
        return

    def _refresh_collect_wait(self):
        """没有标注画面时说明原因。"""
        label = getattr(self, "lbl_collect_wait", None)
        # 页面还没建好
        if label is not None:
            if self._collect_ann is not None:
                label.place_forget()
            elif not self._collect_video_path():
                label.config(text="请先在检测页导入原视频")
                label.place(relx=0.5, rely=0.5, anchor="center")
        return

    def _saved_collect_frames(self):
        """已经写入标注结果的帧号。标注器还没打开时为空。"""
        saved = set()
        ann = getattr(self, "_collect_ann", None)
        if ann is not None:
            saved = set(ann.frames)
        return saved

    def _refresh_collect_list(self):
        """按最近一次检测结果重画左侧列表，并标出已采集的帧。"""
        listing = getattr(self, "collect_list", None)
        # 采集页还没建好（检测先结束）时先不刷
        if listing is not None:
            report = getattr(self, "last_desens_report", None)
            rows = plate_miss_rows(report)
            src_fps = 0
            if report is not None:
                src_fps = (report.get("src") or {}).get("fps") or 0
            saved = self._saved_collect_frames()
            selected = listing.curselection()
            keep = selected[0] if selected else None
            # delete 会把滚动条拉回顶部，先记下当前可见位置
            scroll_top = listing.yview()[0]
            self._collect_rows = rows
            # 重画列表会再次触发选中事件，这里只改文字，不重新跳帧
            self._collect_filling = True
            try:
                listing.delete(0, tk.END)
                for row in rows:
                    listing.insert(
                        tk.END,
                        collect_line(row, row.get("src_frame") in saved, src_fps))
                if rows:
                    self.lbl_collect_title.config(text="漏脱敏车牌（%d）" % len(rows))
                    self.lbl_collect_empty.place_forget()
                    # 刷新标记时尽量留在原来点的那一行
                    if keep is not None and keep < len(rows):
                        listing.selection_set(keep)
                        listing.activate(keep)
                    listing.yview_moveto(scroll_top)
                else:
                    self.lbl_collect_title.config(text="漏脱敏车牌")
                    # 做过检测但没有车牌漏检，和还没检测分开说
                    if report is None:
                        self.lbl_collect_empty.config(text="请先在检测页完成一次检测")
                    else:
                        self.lbl_collect_empty.config(text="本次没有漏脱敏车牌")
                    self.lbl_collect_empty.place(relx=0.5, rely=0.5, anchor="center")
            finally:
                self._collect_filling = False
        return

    def _auto_status(self, text):
        """自动采集的说明。控件还没建好时不写。"""
        label = getattr(self, "lbl_collect_auto", None)
        if label is not None:
            label.config(text=text)
        return

    def _source_ready(self):
        """原视频这一轮检测已经结束，车牌框才是齐的。"""
        view = getattr(self, "view_src", None)
        ready = view is not None and bool(getattr(view, "analysis_done", False))
        return ready

    def _src_fps(self):
        """原视频帧率。报告、预处理结果、预览窗口依次取。"""
        fps = 0
        report = getattr(self, "last_desens_report", None)
        info = getattr(self, "src_info", None)
        view = getattr(self, "view_src", None)
        if report is not None and (report.get("src") or {}).get("fps"):
            fps = report["src"]["fps"]
        elif info and info.get("fps"):
            fps = info["fps"]
        elif view is not None and view.fps:
            fps = view.fps
        return fps

    def _src_time(self, index):
        """这一帧的检测时间戳。预处理没记下时返回 None。"""
        clock = None
        info = getattr(self, "src_info", None)
        times = []
        if info:
            times = info.get("times") or []
        if 0 <= index < len(times):
            clock = times[index]
        return clock

    def _plates_at(self, index):
        """原视频这一帧已经检出的车牌框。没有时是空。"""
        view = getattr(self, "view_src", None)
        rects = []
        if view is not None:
            rects = view.plate_boxes_by_frame.get(index) or []
        return rects

    def _quads_at(self, index):
        """这一帧的标注框。X_V1.0 重新检测，框按高分核收紧。"""
        ann = self._collect_ann
        rects = self._plates_at(index)
        # 缓存里的分数图框是整片高分区域，比车牌大一圈
        if int(cfg.PLATE_BACKEND) == 1 and ann is not None:
            ann.index = index
            ann._read()
            if ann.frame is not None:
                rects = self._score_boxes(ann.frame)
        return rects_to_quads(rects)

    def _score_boxes(self, frame):
        """用当前的 X_V1.0 在这一帧上出框。检测器在这一轮提取里复用。"""
        from app.detect.plate import PlateDetector
        det = getattr(self, "_collect_score", None)
        if det is None or det.backend != 1:
            if det is not None:
                det.close()
            det = PlateDetector()
            self._collect_score = det
        return det.detect(frame)

    def _find_pending(self, index):
        """待保存列表里的这一帧。没有时返回 None。"""
        found = None
        for item in self._pending:
            if item["index"] == index:
                found = item
        return found

    def _use_current_start(self):
        """把起点改成当前画面所在帧。"""
        ann = self._collect_ann
        if ann is None:
            self._auto_status("请先打开原视频")
        else:
            self.auto_start_var.set(str(ann.index))
            self._auto_status("起点已改为第 %d 帧" % ann.index)
            if ann.video_label is not None:
                ann.video_label.focus_set()
        return

    def _read_auto_numbers(self):
        """读起点、步长、数量。有一项不是整数时返回 None。"""
        start_text = self.auto_start_var.get().strip()
        step_text = self.auto_step_var.get().strip()
        count_text = self.auto_count_var.get().strip()
        numbers = None
        if start_text.isdigit() and step_text.isdigit() and count_text.isdigit():
            numbers = (int(start_text), int(step_text), int(count_text))
        return numbers

    def _extract_by_step(self):
        """按起点和步长抽帧。有检测框就带上，没有就当负样本。"""
        ann = self._collect_ann
        if ann is None:
            self._auto_status("请先打开原视频")
        elif not self._source_ready():
            self._auto_status("请等原视频检测完成")
        else:
            numbers = self._read_auto_numbers()
            # 三个框都要是整数，步长和数量至少为 1
            if numbers is None or numbers[1] < 1 or numbers[2] < 1:
                self._auto_status("起点、步长和数量要填整数")
            else:
                frames = step_frame_indices(numbers[0], numbers[1], numbers[2], ann.total)
                if not frames:
                    self._auto_status("起点超出视频")
                else:
                    # 这一次提取替换待保存列表，不把上一轮多出来的帧留着
                    self._pending = []
                    for index in frames:
                        upsert_pending(
                            self._pending, index, self._quads_at(index),
                            self._src_time(index))
                    self._show_index(frames[0])
                    self._refresh_pending_list(frames[0])
                    self._auto_status("已放入待保存 %d 帧" % len(frames))
                    if ann.video_label is not None:
                        ann.video_label.focus_set()
        return

    def _extract_misses(self):
        """从起点之后的漏检里按条数步长抽样，放进待保存列表。"""
        ann = self._collect_ann
        report = getattr(self, "last_desens_report", None)
        if ann is None:
            self._auto_status("请先打开原视频")
        elif report is None:
            self._auto_status("请先在检测页完成一次检测")
        elif not self._source_ready():
            self._auto_status("请等原视频检测完成")
        else:
            numbers = self._read_auto_numbers()
            rows = plate_miss_rows(report)
            # 三个框都要是整数，步长和数量至少为 1
            if numbers is None or numbers[1] < 1 or numbers[2] < 1:
                self._auto_status("起点、步长和数量要填整数")
            elif not rows:
                self._auto_status("本次没有漏脱敏车牌")
            else:
                indices = [int(row["src_frame"]) for row in rows]
                frames = sample_marked_frames(indices, numbers[0], numbers[1], numbers[2])
                times = {int(row["src_frame"]): row.get("src_time") for row in rows}
                if not frames:
                    self._auto_status("起点之后没有漏检帧")
                else:
                    self._pending = []
                    for index in frames:
                        upsert_pending(
                            self._pending, index, self._quads_at(index), times.get(index))
                    self._show_index(frames[0])
                    self._refresh_pending_list(frames[0])
                    self._auto_status("已放入待保存 %d 帧" % len(frames))
                    if ann.video_label is not None:
                        ann.video_label.focus_set()
        return

    def _hold_current(self):
        """把画面上的框记入待保存列表，不写入训练集，也不换帧。"""
        ann = self._collect_ann
        if ann is not None:
            old = self._find_pending(ann.index)
            clock = self._src_time(ann.index)
            # 这一帧是从漏检列表来的，保留它原来的时间戳
            if old is not None and old.get("src_time") is not None and clock is None:
                clock = old["src_time"]
            upsert_pending(self._pending, ann.index, ann.boxes, clock)
            ann.dirty = False
            self._refresh_pending_list(ann.index)
            self._auto_status("第 %d 帧已记入待保存" % ann.index)
        return

    def _set_nav_mode(self, mode):
        """B 和 N 共用这一种跳转依据。"""
        self.nav_mode_var.set(mode)
        self._paint_nav_mode()
        names = {"miss": "漏检列表", "pending": "待保存", "video": "视频帧"}
        self._auto_status("B / N 按%s跳" % names.get(mode, "待保存"))
        ann = self._collect_ann
        if ann is not None and ann.video_label is not None:
            ann.video_label.focus_set()
        return

    def _paint_nav_mode(self):
        """当前依据用强调色，其余用普通按钮色。"""
        current = self.nav_mode_var.get()
        for mode, button in self._nav_mode_btns.items():
            if mode == current:
                button.config(bg=ACCENT, fg="#ffffff", activebackground=ACCENT, activeforeground="#ffffff")
            else:
                button.config(bg=BG_HOVER, fg=FG, activebackground=BG_HOVER, activeforeground=FG)
        return

    def _nav_target(self, ann, current, forward):
        """按当前依据算出要去的帧。到边界时返回 None。"""
        mode = self.nav_mode_var.get()
        target = None
        if mode == "video":
            step = ann._skip_count()
            moved = current + step if forward else current - step
            if 0 <= moved < ann.total:
                target = moved
        else:
            step = ann._skip_count()
            indices = [item["index"] for item in self._pending]
            # 漏检和待保存按列表条数跳，用的是右侧跳过帧数
            if mode == "miss":
                indices = []
                seen = set()
                for row in self._collect_rows:
                    index = int(row.get("src_frame") or 0)
                    if index not in seen:
                        seen.add(index)
                        indices.append(index)
            target = neighbor_frame(indices, current, forward, step)
        return target

    def _nav_blocked_text(self, forward):
        """这一侧已经没有帧时的说明。"""
        mode = self.nav_mode_var.get()
        text = "已经是最后一帧" if forward else "已经是第一帧"
        if mode == "miss" and not self._collect_rows:
            text = "没有可跳的漏检帧"
        elif mode == "miss":
            text = "已经是最后一条漏检" if forward else "已经是第一条漏检"
        elif mode == "pending":
            text = "已经是待保存的最后一帧" if forward else "已经是待保存的第一帧"
        return text

    def _select_collect_frame(self, index):
        """漏检列表选中这一帧。刷新文字时不把画面再跳一次。"""
        listing = getattr(self, "collect_list", None)
        found = None
        if listing is not None:
            for row_index, row in enumerate(self._collect_rows):
                if int(row.get("src_frame") or 0) == index:
                    found = row_index
                    break
        if found is not None:
            self._collect_filling = True
            try:
                listing.selection_clear(0, tk.END)
                listing.selection_set(found)
                listing.activate(found)
                listing.see(found)
            finally:
                self._collect_filling = False
        return

    def _move_marked(self, forward):
        """先把当前帧记入待保存，再按依据前进或后退。到边界时停住。"""
        ann = self._collect_ann
        if ann is not None:
            current = ann.index
            self._hold_current()
            target = self._nav_target(ann, current, forward)
            if target is None:
                self._refresh_pending_list(current)
                ann._show()
                self._auto_status(self._nav_blocked_text(forward))
            else:
                self._show_index(target)
                # 漏检还没进待保存时，画面先用检测框，下一次 B / N 再记下
                if self.nav_mode_var.get() == "miss":
                    if self._find_pending(target) is None:
                        ann.boxes = self._quads_at(target)
                        ann.dirty = False
                        ann._show()
                    self._select_collect_frame(target)
                self._refresh_pending_list(target)
                self._auto_status("第 %d 帧已记入待保存" % current)
            if ann.video_label is not None:
                ann.video_label.focus_set()
        return

    def _hold_and_next(self):
        """记下当前帧，再按左侧依据前进。"""
        self._move_marked(True)
        return

    def _hold_and_prev(self):
        """记下当前帧，再按左侧依据后退。"""
        self._move_marked(False)
        return

    def _overlay_if_pending(self, index):
        """这一帧在待保存列表里时，用列表中的框盖过已经写入的标注。"""
        ann = self._collect_ann
        item = self._find_pending(index) if ann is not None else None
        if item is not None:
            ann.boxes = copy_quads(item["boxes"])
            ann.dirty = False
            ann._show()
        return

    def _show_index(self, index):
        """显示这一帧。待保存列表里有它时，用列表中的框而不是已写入的标注。"""
        ann = self._collect_ann
        if ann is not None and 0 <= index < ann.total:
            ann._goto(index)
            self._overlay_if_pending(index)
            # 不在待保存列表里时，_goto 没有重画
            if self._find_pending(index) is None:
                ann._show()
        return

    def _refresh_pending_list(self, select=None):
        """重画待保存列表。select 给出时选中该帧。"""
        listing = getattr(self, "pending_list", None)
        if listing is not None:
            scroll_top = listing.yview()[0]
            self._pending_filling = True
            try:
                listing.delete(0, tk.END)
                chosen = None
                fps = self._src_fps()
                for row_index, item in enumerate(self._pending):
                    listing.insert(tk.END, pending_line(
                        item["index"], len(item["boxes"]), item.get("src_time"), fps))
                    if select is not None and item["index"] == select:
                        chosen = row_index
                if chosen is not None:
                    listing.selection_set(chosen)
                    listing.activate(chosen)
                    listing.see(chosen)
                else:
                    listing.yview_moveto(scroll_top)
            finally:
                self._pending_filling = False
        return

    def _on_pending_pick(self, event=None):
        """点待保存的一帧，画面停在该帧并画出列表里的框。"""
        if self._pending_filling:
            return
        picked = self.pending_list.curselection()
        ann = self._collect_ann
        if picked and ann is not None:
            item = self._pending[picked[0]]
            if ann.dirty and ann.index != item["index"]:
                self._hold_current()
            self._show_index(item["index"])
        return

    def _delete_pending(self):
        """从待保存列表去掉选中帧。已经写入训练集的文件先不动。"""
        listing = getattr(self, "pending_list", None)
        picked = ()
        if listing is not None:
            picked = listing.curselection()
        if picked:
            item = self._pending[picked[0]]
            del self._pending[picked[0]]
            ann = self._collect_ann
            # 正在看的就是删掉的这一帧，画面上的改动不再写回列表
            if ann is not None and ann.index == item["index"]:
                ann.dirty = False
            self._refresh_pending_list()
            self._auto_status("已从待保存去掉第 %d 帧" % item["index"])
        return

    def _clear_pending(self):
        """清空待保存列表。已经写入训练集的文件先不动。"""
        count = len(self._pending)
        self._pending = []
        ann = self._collect_ann
        # 画面上还没记下去的改动不再写回已清空的列表
        if ann is not None:
            ann.dirty = False
        self._refresh_pending_list()
        text = "待保存列表是空的"
        if count:
            text = "已清空待保存 %d 帧" % count
        self._auto_status(text)
        return

    def _commit_pending(self):
        """把待保存列表写入当前选中的训练集或验证集。已有的同帧会被覆盖。"""
        ann = self._collect_ann
        if ann is None:
            self._auto_status("请先打开原视频")
        elif not self._pending:
            self._auto_status("待保存列表是空的")
        else:
            kept = []
            written = 0
            chosen = ann._current_split()
            for item in self._pending:
                ann.index = item["index"]
                ann._read()
                # 这一帧读不出来就留在列表里
                if ann.frame is None:
                    kept.append(item)
                else:
                    ann.boxes = copy_quads(item["boxes"])
                    ann.dirty = False
                    ann.split = chosen
                    if ann.split_var is not None:
                        ann.split_var.set(chosen)
                    ann._remember(notify=False)
                    written += 1
            self._pending = kept
            self._refresh_pending_list()
            self._refresh_collect_list()
            self._auto_status("已写入 %d 帧" % written)
            if ann.video_label is not None:
                ann.video_label.focus_set()
        return

    def _on_collect_pick(self, event=None):
        """点一条漏检时刻，把该帧和检测框放进待保存列表并显示。"""
        # 刷新已采集标记时会重设选中行，那一次不跳帧
        if self._collect_filling:
            return
        picked = self.collect_list.curselection()
        ann = self._collect_ann
        if picked and ann is not None:
            row = self._collect_rows[picked[0]]
            index = int(row["src_frame"])
            # 正在画的框先记入待保存，不写入训练集
            if ann.dirty:
                self._hold_current()
            # 已经在列表里的帧保留改过的框，不重新覆盖成检测框
            if self._find_pending(index) is None and 0 <= index < ann.total:
                upsert_pending(
                    self._pending, index, rects_to_quads(self._plates_at(index)),
                    row.get("src_time"))
            if 0 <= index < ann.total:
                self._show_index(index)
            self._refresh_pending_list(index)
            self._refresh_collect_list()
        return

    def _arm_collect_keys(self):
        """只在采集页接收 B、N 这些键。"""
        if not self._collect_keys:
            self.root.bind_all("<Key>", self._on_collect_key)
            self._collect_keys = True
        return

    def _disarm_collect_keys(self):
        """离开采集页后，快捷键不再改标注。"""
        if getattr(self, "_collect_keys", False):
            self.root.unbind_all("<Key>")
            self._collect_keys = False
        return

    def _on_collect_key(self, event):
        """把按键交给嵌进来的标注器。正在输入数字时不拦截。"""
        result = None
        focused = self.root.focus_get()
        ann = getattr(self, "_collect_ann", None)
        page = getattr(self, "page_collect", None)
        on_page = ann is not None and page is not None and page.winfo_ismapped()
        # 起点、步长、数量里打字。跳过帧数的回车和 Esc 仍交给标注器
        if isinstance(focused, tk.Entry):
            if on_page and focused == ann.skip_entry and event.keysym in ("Return", "Escape"):
                result = ann._on_key(event)
        elif on_page:
            result = ann._on_key(event)
        return result

    def show_collect_page(self):
        """切换到采集页，并按当前原视频准备标注。"""
        self.page_detect.pack_forget()
        self.page_params.pack_forget()
        self.page_collect.pack(fill=tk.BOTH, expand=True)
        self.btn_page_collect.config(bg=ACCENT, fg="#ffffff")
        self.btn_page_detect.config(bg=BG_HOVER, fg=FG)
        self.btn_page_params.config(bg=BG_HOVER, fg=FG)
        # 不看 ismapped。刚切页时它还是假，已导入的原视频会被当成没有
        self._sync_collect_video(open_now=True)
        self._refresh_collect_list()
        self._arm_collect_keys()
        return
