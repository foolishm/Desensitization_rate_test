# -*- coding: utf-8 -*-
"""参数设置页。"""

import tkinter as tk
from tkinter import ttk

from app import settings as cfg
from app.settings import (
    PARAM_DEFS, apply_params, get_default_params, load_config, save_config,
)
from app.theme import (
    ACCENT, ACCENT_GREEN, ACCENT_HOVER, BG, BG_CARD, BG_HOVER, BG_PANEL, BORDER,
    BTN_GREEN_BORDER, BTN_NORMAL_BORDER, FG, FG_FAINT, FG_MUTED, TB_MDL2_FONT,
)
from app.ui import dialogs as messagebox

# 参数页分栏。顺序固定；颜色只用于标题左侧色条。车牌色与画面车牌框一致。
_PARAM_SECTIONS = (
    ("face", "人脸检测", "开关、置信度、肤色与五官", ACCENT),
    ("plate", "车牌检测", "开关、网络、置信度与短边", "#3cb4ff"),
    ("common", "预处理", "轨迹丢失、缩放与马赛克", FG_MUTED),
)
_CHEVRON_OPEN = "\uE70D"
_CHEVRON_SHUT = "\uE76C"

# 全屏时参数卡片不要拉到整屏宽，避免左侧说明和右侧控件隔太远
_PARAMS_CARD_MAX_WIDTH = 960


class ParamsMixin(object):
    def _build_params_page(self, parent):
        """构建参数设置页（参数列表可滚动，按钮固定底部）。"""
        # 标题
        head = tk.Frame(parent, bg=BG)
        head.pack(fill=tk.X, padx=8, pady=(4, 8))
        tk.Label(head, text="检测参数", bg=BG, fg=FG,
                 font=("Microsoft YaHei UI", 13, "bold")).pack(side=tk.LEFT)
        tk.Label(head, text="保存后需重新导入视频才会按新参数分析。",
                 bg=BG, fg=FG_MUTED, font=("Microsoft YaHei UI", 9)).pack(
            side=tk.LEFT, padx=(12, 0))

        # 底部操作条（与列表分开，避免挡住最后一项）
        btn_bar = tk.Frame(parent, bg=BG_PANEL, highlightthickness=1,
                           highlightbackground=BORDER)
        btn_bar.pack(side=tk.BOTTOM, fill=tk.X)
        # 按钮条与参数卡片同宽居中，避免全屏时「恢复/保存」贴在屏幕两端
        self._params_btn_inner = tk.Frame(btn_bar, bg=BG_PANEL)
        self._params_btn_inner.pack(fill=tk.X, padx=16, pady=10)
        self._make_btn(self._params_btn_inner, "恢复默认值", self._restore_param_defaults,
                       accent=False).pack(side=tk.LEFT)
        self._make_btn(self._params_btn_inner, "保存", self._save_params, accent=True).pack(
            side=tk.RIGHT)

        # 参数列表（Canvas + Scrollbar 放进同一容器，左右并排，可滚轮滚动）
        scroll_frame = tk.Frame(parent, bg=BG)
        scroll_frame.pack(fill=tk.BOTH, expand=True, padx=(0, 0), pady=(0, 10))

        sbar = ttk.Scrollbar(scroll_frame, orient=tk.VERTICAL)
        sbar.pack(side=tk.RIGHT, fill=tk.Y)

        scroll = tk.Canvas(scroll_frame, bg=BG, highlightthickness=0,
                           yscrollcommand=sbar.set)
        scroll.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        sbar.configure(command=scroll.yview)
        self._params_canvas = scroll
        self._params_sbar = sbar

        wrap = tk.Frame(scroll, bg=BG)
        self._params_window = scroll.create_window((0, 0), window=wrap, anchor="nw")
        wrap.bind("<Configure>", self._sync_params_scroll)
        scroll.bind("<Configure>", self._sync_params_scroll)
        # 鼠标滚轮滚动（内容不足一屏时不滚动，避免全屏空滚）
        scroll.bind("<Enter>", lambda e: scroll.bind_all(
            "<MouseWheel>", self._on_params_mousewheel))
        scroll.bind("<Leave>", lambda e: scroll.unbind_all("<MouseWheel>"))

        # 当前生效参数值：按 PARAM_DEFS 从 settings 实时读取，新增参数无需再手写一份键列表
        current = {p["key"]: getattr(cfg, p["key"]) for p in PARAM_DEFS}
        self._param_vars = {}
        self._param_bool_btns = {}   # 布尔参数的「开/关」按钮引用（恢复默认值时同步样式）
        self._param_multi_btns = {}  # 多选参数的各选项按钮
        self._param_choice_val2label = {}  # choice 参数的 (label2val, val2label) 映射
        self._param_defs = PARAM_DEFS

        grouped = {}
        for p in PARAM_DEFS:
            grouped.setdefault(p.get("group") or "common", []).append(p)
        known = [item[0] for item in _PARAM_SECTIONS]
        # 已知分栏按固定顺序；以后新增的分组接在后面，避免参数被丢掉
        section_order = [item for item in _PARAM_SECTIONS if item[0] in grouped]
        for name in grouped:
            if name not in known:
                section_order.append((name, name, "", FG_MUTED))
        for name, title, hint, color in section_order:
            self._build_param_section(wrap, title, hint, color, grouped[name], current)
        return

    def _build_param_section(self, parent, title, hint, color, params, current):
        """一栏可收起的参数。标题点击后展开或收起，默认收起。"""
        section = tk.Frame(parent, bg=BG_CARD, highlightthickness=1,
                           highlightbackground=BORDER)
        section.pack(fill=tk.X, pady=(0, 10), padx=(0, 8))
        header = tk.Frame(section, bg=BG_CARD, cursor="hand2")
        header.pack(fill=tk.X)
        accent = tk.Frame(header, bg=color, width=3)
        accent.pack(side=tk.LEFT, fill=tk.Y)
        accent.pack_propagate(False)
        chevron = tk.Label(
            header, text=_CHEVRON_SHUT, bg=BG_CARD, fg=FG_MUTED,
            font=(TB_MDL2_FONT[0], 12), cursor="hand2")
        chevron.pack(side=tk.LEFT, padx=(12, 4))
        texts = tk.Frame(header, bg=BG_CARD)
        texts.pack(side=tk.LEFT, fill=tk.X, expand=True, pady=10)
        title_lbl = tk.Label(
            texts, text=title, bg=BG_CARD, fg=FG,
            font=("Microsoft YaHei UI", 11, "bold"), anchor="w", cursor="hand2")
        title_lbl.pack(anchor="w")
        hint_lbl = tk.Label(
            texts, text=hint, bg=BG_CARD, fg=FG_FAINT,
            font=("Microsoft YaHei UI", 8), anchor="w", cursor="hand2")
        hint_lbl.pack(anchor="w", pady=(1, 0))
        chip = tk.Frame(header, bg=BG_HOVER, highlightthickness=1,
                        highlightbackground=BORDER)
        chip.pack(side=tk.RIGHT, padx=(8, 14), pady=12)
        count_lbl = tk.Label(
            chip, text="%d 项" % len(params), bg=BG_HOVER, fg=FG_MUTED,
            font=("Microsoft YaHei UI", 8), cursor="hand2")
        count_lbl.pack(padx=8, pady=2)
        body = tk.Frame(section, bg=BG_CARD)
        # 默认收起：参数行先建好，不放进标题栏下面
        line = tk.Frame(body, bg=BORDER, height=1)
        line.pack(fill=tk.X)
        line.pack_propagate(False)
        for index, p in enumerate(params):
            self._add_param_row(body, p, current, index < len(params) - 1)
        section._expanded = False
        section._body = body
        section._chevron = chevron
        section._header = header
        section._header_bg = (chevron, texts, title_lbl, hint_lbl)
        self._bind_section_header(section, header)
        return

    def _bind_section_header(self, section, widget):
        """标题栏及其子控件都响应点击和悬停。色条不加入变色列表，颜色保持不变。"""
        widget.bind("<Button-1>", lambda e, s=section: self._toggle_param_section(s))
        widget.bind("<Enter>", lambda e, s=section: self._set_section_header_bg(s, BG_HOVER))
        widget.bind("<Leave>", lambda e, s=section: self._section_header_leave(s))
        for child in widget.winfo_children():
            self._bind_section_header(section, child)
        return

    def _set_section_header_bg(self, section, bg):
        section._header.config(bg=bg)
        for widget in section._header_bg:
            widget.config(bg=bg)
        return

    def _section_header_leave(self, section):
        """指针还在标题栏里时，从子控件移开不算离开。"""
        header = section._header
        x = header.winfo_pointerx()
        y = header.winfo_pointery()
        left = header.winfo_rootx()
        top = header.winfo_rooty()
        inside = (left <= x < left + header.winfo_width()
                  and top <= y < top + header.winfo_height())
        # 真正移出标题栏才恢复底色
        if not inside:
            self._set_section_header_bg(section, BG_CARD)
        return

    def _toggle_param_section(self, section):
        """展开或收起一栏，并让滚动区域跟着内容高度变。"""
        # 收起：藏起参数行，箭头改为向右
        if section._expanded:
            section._body.pack_forget()
            section._chevron.config(text=_CHEVRON_SHUT)
            section._expanded = False
        else:
            section._body.pack(fill=tk.X)
            section._chevron.config(text=_CHEVRON_OPEN)
            section._expanded = True
        self.root.update_idletasks()
        self._sync_params_scroll()
        return

    def _add_param_row(self, parent, p, current, draw_line):
        """栏内的一行参数。最后一行不再画分隔线。"""
        key = p["key"]
        row = tk.Frame(parent, bg=BG_CARD)
        row.pack(fill=tk.X)

        left = tk.Frame(row, bg=BG_CARD)
        left.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(16, 8), pady=8)
        tk.Label(left, text=p["label"], bg=BG_CARD, fg=FG,
                 font=("Microsoft YaHei UI", 10)).pack(anchor="w")
        help_lbl = tk.Label(left, text=p["help"], bg=BG_CARD, fg=FG_FAINT,
                            font=("Microsoft YaHei UI", 8), wraplength=560,
                            justify="left")
        help_lbl.pack(anchor="w", pady=(2, 0))
        left.bind(
            "<Configure>",
            lambda e, lbl=help_lbl: lbl.config(
                wraplength=max(240, e.width - 8)))

        if p["type"] == "bool":
            var = tk.BooleanVar(value=bool(current[key]))
            self._param_vars[key] = var
            # 用「开/关」切换按钮代替勾选框，选中/未选中对比明显
            btn = tk.Button(row, text="开" if var.get() else "关",
                            width=4,
                            bg=ACCENT_GREEN if var.get() else BG_HOVER,
                            fg="#04110a" if var.get() else FG_MUTED,
                            activebackground=ACCENT_HOVER,
                            activeforeground="#ffffff",
                            relief=tk.FLAT, cursor="hand2",
                            font=("Microsoft YaHei UI", 9, "bold"),
                            bd=0, highlightthickness=1,
                            highlightbackground=BTN_GREEN_BORDER if var.get() else BTN_NORMAL_BORDER,
                            highlightcolor=BTN_GREEN_BORDER if var.get() else BTN_NORMAL_BORDER)
            btn.config(command=lambda v=var, b=btn: self._toggle_bool(v, b))
            btn.pack(side=tk.RIGHT, padx=16)
            self._param_bool_btns[key] = btn
        elif p["type"] == "multi":
            selected = current[key]
            # 配置里可能是逗号分隔的字符串
            if isinstance(selected, str):
                selected = [part.strip() for part in selected.split(",") if part.strip()]
            vars_map = {}
            box = tk.Frame(row, bg=BG_CARD)
            box.pack(side=tk.RIGHT, padx=12, pady=8)
            kind_btns = {}
            for opt_key, opt_label in p.get("options", []):
                var = tk.BooleanVar(value=opt_key in selected)
                btn = tk.Button(
                    box, text=opt_label,
                    bg=ACCENT_GREEN if var.get() else BG_HOVER,
                    fg="#04110a" if var.get() else FG_MUTED,
                    activebackground=ACCENT_HOVER, activeforeground="#ffffff",
                    relief=tk.FLAT, cursor="hand2",
                    font=("Microsoft YaHei UI", 9),
                    bd=0, highlightthickness=1,
                    highlightbackground=BTN_GREEN_BORDER if var.get() else BTN_NORMAL_BORDER,
                    highlightcolor=BTN_GREEN_BORDER if var.get() else BTN_NORMAL_BORDER)
                btn.config(command=lambda v=var, b=btn: self._toggle_kind(v, b))
                btn.pack(side=tk.LEFT, padx=3)
                vars_map[opt_key] = var
                kind_btns[opt_key] = btn
            all_btn = tk.Button(
                box, text="全选",
                bg=BG_HOVER, fg=FG, relief=tk.FLAT, cursor="hand2",
                font=("Microsoft YaHei UI", 9, "bold"),
                bd=0, highlightthickness=1,
                highlightbackground=BTN_NORMAL_BORDER,
                command=lambda opts=p.get("options", []): self._select_all_kinds(opts))
            all_btn.pack(side=tk.LEFT, padx=(8, 0))
            self._param_vars[key] = vars_map
            self._param_multi_btns[key] = kind_btns
        elif p["type"] == "int":
            var = tk.StringVar(value=str(int(current[key])))
            self._make_param_spinbox(
                row, var, p.get("min", 0), p.get("max", 1000),
                p.get("step", 1)).pack(side=tk.RIGHT, padx=16, pady=10)
            self._param_vars[key] = var
        elif p["type"] == "choice":
            # options 可能是 [(显示文本, 值)] 或 [值]
            opts = p.get("options", [])
            if opts and isinstance(opts[0], (tuple, list)):
                # (显示文本, 值) 形式：用 Combobox 显示文本，内部存值
                label2val = {str(t): v for t, v in opts}
                val2label = {str(v): t for t, v in opts}
                labels = [str(t) for t, _ in opts]
                # 当前值对应的显示文本
                cur_label = val2label.get(str(int(current[key])), labels[0])
                var = tk.StringVar(value=cur_label)
                cb = ttk.Combobox(row, textvariable=var, values=labels,
                                  state="readonly", width=18)
                cb.pack(side=tk.RIGHT, padx=16, pady=10)
                self._param_vars[key] = var
                self._param_choice_val2label[key] = (label2val, val2label)
            else:
                # 纯值列表：同样用深色 Combobox，避免 OptionMenu 系统默认样式
                var = tk.StringVar(value=str(int(current[key])))
                options = [str(o) for o in opts]
                cb = ttk.Combobox(row, textvariable=var, values=options,
                                  state="readonly", width=18)
                cb.pack(side=tk.RIGHT, padx=16, pady=10)
                self._param_vars[key] = var
        else:
            # 浮点参数
            var = tk.StringVar(value=f"{float(current[key]):.2f}")
            self._make_param_spinbox(
                row, var, p.get("min", 0.0), p.get("max", 1.0),
                p.get("step", 0.1)).pack(side=tk.RIGHT, padx=16, pady=10)
            self._param_vars[key] = var
        if draw_line:
            line = tk.Frame(parent, bg=BORDER, height=1)
            line.pack(fill=tk.X, padx=16)
            line.pack_propagate(False)
        return

    def _sync_params_scroll(self, event=None):
        """按视口与内容高度同步参数列表滚动区域。

        内容不超过一屏时把 scrollregion 锁成视口大小并回到顶部，
        避免全屏时到顶仍能空滚。
        """
        canvas = getattr(self, "_params_canvas", None)
        if canvas is None:
            return
        if not canvas.winfo_exists():
            return
        view_w = canvas.winfo_width()
        view_h = canvas.winfo_height()
        if view_w < 10 or view_h < 10:
            return
        # 视口很宽时卡片居中限宽，小窗口仍铺满
        if view_w > _PARAMS_CARD_MAX_WIDTH:
            content_w = _PARAMS_CARD_MAX_WIDTH
            origin_x = (view_w - content_w) // 2
        else:
            content_w = view_w
            origin_x = 0
        canvas.itemconfigure(self._params_window, width=content_w)
        canvas.coords(self._params_window, origin_x, 0)
        inner = getattr(self, "_params_btn_inner", None)
        # 底部按钮跟随卡片左右边，全屏时不要贴在屏幕两端
        if inner is not None and inner.winfo_exists():
            inner.pack_configure(padx=max(16, origin_x))
        bbox = canvas.bbox("all")
        if bbox is None:
            return
        content_h = bbox[3] - bbox[1]
        # 内容能完整放下：滚动区等于视口，锁在顶部
        if content_h <= view_h:
            canvas.configure(scrollregion=(0, 0, view_w, view_h))
            canvas.yview_moveto(0)
        else:
            canvas.configure(scrollregion=(0, 0, view_w, content_h))
        return

    def _on_params_mousewheel(self, event):
        """参数列表滚轮：仅当内容超出视口时滚动。"""
        canvas = getattr(self, "_params_canvas", None)
        if canvas is None:
            return
        bbox = canvas.bbox("all")
        if bbox is None:
            return
        content_h = bbox[3] - bbox[1]
        view_h = canvas.winfo_height()
        # 一屏能显示完则不滚动
        if content_h <= view_h:
            canvas.yview_moveto(0)
        else:
            canvas.yview_scroll(int(-event.delta / 120), "units")
        return

    def _make_param_spinbox(self, parent, var, from_, to, increment):
        """参数页数值输入框：深色 ttk.Spinbox，与下拉框视觉一致。"""
        box = ttk.Spinbox(
            parent, from_=from_, to=to, increment=increment,
            textvariable=var, width=10)
        return box

    def _save_params(self):
        """收集参数输入、校验、应用、持久化。"""
        new_params = {}
        err = None
        try:
            for p in self._param_defs:
                key = p["key"]
                var = self._param_vars[key]
                # 布尔开关直接取当前按钮状态
                if p["type"] == "bool":
                    new_params[key] = bool(var.get())
                elif p["type"] == "int":
                    val = int(var.get())
                    if "min" in p and val < p["min"]:
                        raise ValueError(f"{p['label']} 不能小于 {p['min']}")
                    if "max" in p and val > p["max"]:
                        raise ValueError(f"{p['label']} 不能大于 {p['max']}")
                    new_params[key] = val
                elif p["type"] == "multi":
                    chosen = [name for name, flag in var.items() if flag.get()]
                    new_params[key] = chosen
                elif p["type"] == "choice":
                    mapping = getattr(self, "_param_choice_val2label", {}).get(key)
                    # 有显示文本映射时从 Combobox 文案转回实际数值
                    if mapping:
                        label2val, _ = mapping
                        label = var.get()
                        new_params[key] = label2val.get(label, None)
                    else:
                        new_params[key] = int(var.get())
                else:
                    # 浮点参数
                    val = float(var.get())
                    if "min" in p and val < p["min"]:
                        raise ValueError(f"{p['label']} 不能小于 {p['min']}")
                    if "max" in p and val > p["max"]:
                        raise ValueError(f"{p['label']} 不能大于 {p['max']}")
                    new_params[key] = val
        except ValueError as e:
            err = str(e)
        # 校验失败只提示错误，不写配置
        if err is not None:
            messagebox.showerror("参数错误", err, parent=self.root)
        else:
            apply_params(new_params)
            persist = load_config()
            persist.update(new_params)
            save_config(persist)
            self._sync_skin_btn()
            # 涂抹开关变化时，脱敏视频的马赛克框按钮立刻变成可设 / 禁用
            if hasattr(self, "view_dst"):
                self.view_dst._sync_mosaic_btn()
                self.view_dst._refresh_overlay()
            self._clear_videos()   # 参数已变，清空旧视频数据，让用户用新参数重新分析
            messagebox.showinfo("成功", "参数已保存，请重新导入视频进行分析。",
                                parent=self.root)
        return

    def _clear_videos(self):
        """清空已导入的视频及其分析结果（参数变化后旧结果已失效）。"""
        # 清空预处理结果
        self.src_info = None
        self.dst_info = None
        self._desens_progress_src = 0
        self._desens_progress_dst = 0
        self._desens_done_src = 0
        self._desens_done_dst = 0
        self._desens_total_src = 0
        self._desens_total_dst = 0
        self._desens_gen_src += 1   # 让旧的预处理线程退出
        self._desens_gen_dst += 1

        # 释放两个视频窗口
        if hasattr(self, "view_src"):
            self.view_src._release()
            self.view_src.video_path = None
            self.view_src.total_frames = 0
            self.view_src.face_boxes_by_frame = {}
            self.view_src.plate_boxes_by_frame = {}
            self.view_src.btn_play.config(state=tk.DISABLED, text="播放", bg=BG_HOVER, fg=FG)
            self.view_src._paint_canvas_bg()
            self.view_src.lbl_info.config(text="未导入视频")
        if hasattr(self, "view_dst"):
            self.view_dst._release()
            self.view_dst.video_path = None
            self.view_dst.total_frames = 0
            self.view_dst.face_boxes_by_frame = {}
            self.view_dst.plate_boxes_by_frame = {}
            self.view_dst.mosaic_rects_by_frame = {}
            self.view_dst.btn_play.config(state=tk.DISABLED, text="播放", bg=BG_HOVER, fg=FG)
            self.view_dst._paint_canvas_bg()
            self.view_dst.lbl_info.config(text="未导入视频")

        # 重置右侧面板状态
        self.lbl_src_state.config(text="原视频：未导入")
        self.lbl_dst_state.config(text="脱敏视频：未导入")
        self.src_progress.config(value=0)
        self.dst_progress.config(value=0)
        self.check_progress.config(value=0)
        self.lbl_check_state.config(text="检测进度：未开始")
        self._set_desens_result("")
        self._drop_desens_report()

    def _restore_param_defaults(self):
        """把参数控件填回默认值（不立即保存，等用户点保存）。"""
        defaults = get_default_params()
        for p in self._param_defs:
            key = p["key"]
            if p["type"] == "bool":
                self._param_vars[key].set(bool(defaults[key]))
                # 同步开关按钮样式
                btn = self._param_bool_btns.get(key)
                if btn:
                    if defaults[key]:
                        btn.config(text="开", bg=ACCENT_GREEN, fg="#04110a",
                                   highlightbackground=BTN_GREEN_BORDER,
                                   highlightcolor=BTN_GREEN_BORDER)
                    else:
                        btn.config(text="关", bg=BG_HOVER, fg=FG_MUTED,
                                   highlightbackground=BTN_NORMAL_BORDER,
                                   highlightcolor=BTN_NORMAL_BORDER)
            elif p["type"] == "multi":
                selected = defaults[key]
                btns = self._param_multi_btns.get(key, {})
                for name, flag in self._param_vars[key].items():
                    flag.set(name in selected)
                    btn = btns.get(name)
                    if btn is not None:
                        self._paint_kind(btn, name in selected)
            elif p["type"] == "int":
                self._param_vars[key].set(str(int(defaults[key])))
            elif p["type"] == "choice":
                mapping = getattr(self, "_param_choice_val2label", {}).get(key)
                if mapping:
                    _, val2label = mapping
                    label = val2label.get(str(int(defaults[key])))
                    self._param_vars[key].set(label if label else str(int(defaults[key])))
                else:
                    self._param_vars[key].set(str(int(defaults[key])))
            else:
                self._param_vars[key].set(f"{float(defaults[key]):.2f}")

    def _paint_kind(self, btn, on):
        """多选按钮的选中样式。"""
        if on:
            btn.config(bg=ACCENT_GREEN, fg="#04110a",
                       highlightbackground=BTN_GREEN_BORDER,
                       highlightcolor=BTN_GREEN_BORDER)
        else:
            btn.config(bg=BG_HOVER, fg=FG_MUTED,
                       highlightbackground=BTN_NORMAL_BORDER,
                       highlightcolor=BTN_NORMAL_BORDER)

    def _toggle_kind(self, var, btn):
        """切换一种马赛克类型。"""
        var.set(not var.get())
        self._paint_kind(btn, var.get())

    def _select_all_kinds(self, options):
        """把马赛克类型全部勾上。"""
        btns = self._param_multi_btns.get("MOSAIC_KINDS", {})
        flags = self._param_vars.get("MOSAIC_KINDS", {})
        for opt_key, _label in options:
            flag = flags.get(opt_key)
            btn = btns.get(opt_key)
            # 缺按钮时跳过，避免恢复过程中控件还没建好
            if flag is not None and btn is not None:
                flag.set(True)
                self._paint_kind(btn, True)

    def _toggle_bool(self, var, btn):
        """切换布尔参数的开/关状态，并同步按钮样式。"""
        var.set(not var.get())
        if var.get():
            btn.config(text="开", bg=ACCENT_GREEN, fg="#04110a",
                       highlightbackground=BTN_GREEN_BORDER,
                       highlightcolor=BTN_GREEN_BORDER)
        else:
            btn.config(text="关", bg=BG_HOVER, fg=FG_MUTED,
                       highlightbackground=BTN_NORMAL_BORDER,
                       highlightcolor=BTN_NORMAL_BORDER)

    def _sync_skin_btn(self):
        """同步主界面肤色按钮文字到当前 SKIN_FILTER_ENABLED 状态。"""
        if cfg.SKIN_FILTER_ENABLED:
            self.btn_skin.config(text="肤色过滤：开", bg=ACCENT_GREEN, fg="#04110a")
        else:
            self.btn_skin.config(text="肤色过滤：关", bg=BG_HOVER, fg=FG_MUTED)

    def toggle_skin_filter(self):
        """切换肤色校验开关（运行时动态切换，并持久化到配置）。"""
        cfg.SKIN_FILTER_ENABLED = not cfg.SKIN_FILTER_ENABLED
        if cfg.SKIN_FILTER_ENABLED:
            self.btn_skin.config(text="肤色过滤：开", bg=ACCENT_GREEN, fg="#04110a")
        else:
            self.btn_skin.config(text="肤色过滤：关", bg=BG_HOVER, fg=FG_MUTED)
        persist = load_config()
        persist["SKIN_FILTER_ENABLED"] = cfg.SKIN_FILTER_ENABLED
        save_config(persist)

    # ==================== 参数设置对话框 ====================
