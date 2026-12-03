# -*- coding: utf-8 -*-
"""原视频 / 脱敏视频预览播放器。"""

import os
import queue
import sys
import threading
import time
import tkinter as tk
from tkinter import ttk

import cv2

from app import settings as cfg
from app.settings import load_config, save_config
from app.theme import (
    ACCENT, ACCENT_GREEN, ACCENT_HOVER, ACCENT_RED, ACCENT_WARN, BG_CARD, BG_HOVER,
    BG_VIDEO, BORDER, BTN_ACCENT_BORDER, BTN_ACCENT_PRESS, BTN_GREEN_BORDER,
    BTN_GREEN_PRESS, BTN_NORMAL_BORDER, BTN_NORMAL_HOVER, BTN_NORMAL_PRESS, FG,
    FG_FAINT, FG_MUTED, MOSAIC_BOX_COLOR, PLATE_BOX_COLOR,
)
from app.ui.drop import _hdrop_paths, _warn_drop_not_video, pick_dropped_video
from app.video.formats import (
    decode_seek, duration_seconds, format_frame_count, normalize_frame_count,
    probe_frame_count,
)
from app.settings import BOX_COLOR, BOX_THICKNESS

# 顺播期间预处理可能跑在播放前面。只留这一窗口里的帧，避免整段视频堆在内存里。
_READY_KEEP = 120


class VideoView:
    """封装单个视频的预览窗口：画布 + 播放/暂停按钮 + 进度条 + 时间标签。

    独立维护自己的 VideoCapture 和播放线程，用于原视频/脱敏视频的比对预览。
    """

    def __init__(self, parent, title, on_import, config_key="show_boxes", padx=(0, 10),
                 mosaic_toggle=False):
        self.title = title
        self.on_import = on_import  # 导入按钮回调（由主程序注入）
        self.config_key = config_key  # 配置持久化的键名（每个开关单独记录）
        self.mosaic_toggle = mosaic_toggle  # 是否提供「马赛克框」开关（只有脱敏视频需要）
        self.video_path = None
        self.cap = None
        self.total_frames = 0
        self.fps = 25.0
        self.width = 0
        self.height = 0
        self.playing = False
        self._play_gen = 0           # 播放线程代次，重新导入后旧线程不能再改按钮和进度
        self._stop = threading.Event()
        self._seek_pending = None    # 松手后待跳转的帧号；播放线程消费
        self._updating_progress = False  # 程序改进度条时忽略 Scale 回调
        self._scrubbing = False      # 按住进度条：播放停解码，滑块不被拽回
        self._scrub_frame = 0        # 拖动目标帧，只由进度条写
        self._scrub_bound = False    # 已 bind_all 松手
        self._linear_seek = False    # True=裸流，后退只能重开文件
        self._decode_idx = -1        # 顺播逻辑上的帧号
        self._cap_pos = -1           # 播放用 VideoCapture 实际停在哪一帧
        self._ready_frames = {}      # 预处理检测完的原帧，顺播优先拿这里
        self._ready_lock = threading.Lock()
        self._cap_lock = threading.Lock()
        self._seek_gen = 0           # 跳转代次，新拖动作废旧线程
        self._exact_loading = False  # 列表精确跳转显示「加载中」
        self._queued_exact_gen = 0   # 显示队列里精确帧的代次
        self._exact_lock = threading.Lock()
        self._tk_image = None
        self._last_frame = None      # 最近显示帧（缩放时重绘）
        self._last_cw = 0
        self._last_ch = 0
        self._display_q = queue.Queue(maxsize=2)
        self._display_pos = 0
        self._shown_pos = 0          # 画面上正在显示的帧号，信息行用它
        self.show_boxes = bool(load_config().get(self.config_key, True))
        self.face_boxes_by_frame = {}
        self.plate_boxes_by_frame = {}
        self.mosaic_config_key = self.config_key + "_mosaic"
        self.show_mosaic = (self.mosaic_toggle
                            and bool(load_config().get(self.mosaic_config_key, True)))
        self.mosaic_rects_by_frame = {}
        self._frame_idx = 0          # 当前画面帧号
        self.detected_frames = 0     # 已检测帧数；只播 0..detected_frames-1
        self.analysis_done = False   # 这一路预处理是否结束
        self._overlay_detected = -1  # 暂停态上次按检测进度重画时的值
        self._last_raw = None        # 未画框原图

        # 外层容器（整列：标题栏 + 画布 + 控制条）
        self.frame = tk.Frame(parent, bg=BG_CARD, highlightthickness=1,
                              highlightbackground=BORDER)
        self.frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=padx)

        # 标题栏
        head = tk.Frame(self.frame, bg=BG_CARD)
        head.pack(fill=tk.X, padx=12, pady=(10, 8))
        tk.Label(head, text=title, bg=BG_CARD, fg=FG,
                 font=("Microsoft YaHei UI", 11, "bold")).pack(side=tk.LEFT)
        self.btn_import = tk.Button(head, text="导入视频", command=self.on_import,
                                    bg=ACCENT, fg="#ffffff",
                                    activebackground=ACCENT_HOVER, activeforeground="#ffffff",
                                    relief=tk.FLAT, cursor="hand2",
                                    font=("Microsoft YaHei UI", 9), padx=12, pady=3,
                                    bd=0, highlightthickness=1,
                                    highlightbackground=BTN_ACCENT_BORDER,
                                    highlightcolor=BTN_ACCENT_BORDER)
        self._bind_press_feedback(self.btn_import, BTN_ACCENT_PRESS, ACCENT)
        self.btn_import.pack(side=tk.RIGHT)
        self.btn_play = tk.Button(head, text="播放", command=self.toggle_play,
                                  bg=BG_HOVER, fg=FG, state=tk.DISABLED,
                                  activebackground=BTN_NORMAL_HOVER, activeforeground="#ffffff",
                                  relief=tk.FLAT, cursor="hand2",
                                  font=("Microsoft YaHei UI", 9), padx=12, pady=3,
                                  bd=0, highlightthickness=1,
                                  highlightbackground=BTN_NORMAL_BORDER,
                                  highlightcolor=BTN_NORMAL_BORDER,
                                  disabledforeground=FG_FAINT)
        self._bind_press_feedback(self.btn_play, BTN_NORMAL_PRESS, BG_HOVER)
        self.btn_play.pack(side=tk.RIGHT, padx=(0, 8))

        # 显示检测框：与参数页开关同一套开/关按钮，避免系统复选框样式突兀
        self.btn_boxes = tk.Button(
            head, command=self._on_boxes_toggle,
            relief=tk.FLAT, cursor="hand2",
            font=("Microsoft YaHei UI", 9), padx=10, pady=3,
            bd=0, highlightthickness=1)
        self.btn_boxes.pack(side=tk.RIGHT, padx=(0, 8))
        self._sync_boxes_btn()

        # 显示马赛克框：只有脱敏视频窗口有这个开关（原视频不检测马赛克）
        self.btn_mosaic = None
        if self.mosaic_toggle:
            self.btn_mosaic = tk.Button(
                head, command=self._on_mosaic_toggle,
                relief=tk.FLAT, cursor="hand2",
                font=("Microsoft YaHei UI", 9), padx=10, pady=3,
                bd=0, highlightthickness=1)
            self.btn_mosaic.pack(side=tk.RIGHT, padx=(0, 8))
            self._sync_mosaic_btn()

        # 画面区：面板尺寸由父布局分配，不随图片请求尺寸膨胀
        self.video_panel = tk.Frame(self.frame, bg=BG_VIDEO)
        self.video_panel.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 4))
        self.video_panel.pack_propagate(False)
        self.canvas = tk.Label(self.video_panel, bg=BG_VIDEO, bd=0,
                               highlightthickness=0)
        self.canvas.pack(fill=tk.BOTH, expand=True)
        self.canvas.bind("<Configure>", self._on_video_resize)
        self.video_panel.bind("<Configure>", self._on_video_resize)
        # 空画面提示：可把视频拖进这块区域导入
        self.lbl_drop_hint = tk.Label(
            self.video_panel, text="将视频拖到此处导入",
            bg=BG_VIDEO, fg=FG_MUTED,
            font=("Microsoft YaHei UI", 10))
        self.lbl_drop_hint.place(relx=0.5, rely=0.5, anchor="center")
        self.lbl_loading = tk.Label(
            self.video_panel, text="加载中",
            bg=BG_VIDEO, fg=FG_MUTED,
            font=("Microsoft YaHei UI", 12))
        self._drop_hooks = []       # [(hwnd, old_proc, wndproc)]，必须持有回调防 GC
        self._pending_drop_path = None   # WndProc 里只记路径，主循环再导入
        self._pending_drop_bad = False
        self.frame.after(200, self._on_video_resize)
        self.frame.after(250, self._enable_file_drop)

        # 播放进度条（紧贴视频下方）：进度条 + 时间
        ctrl = tk.Frame(self.frame, bg=BG_CARD)
        ctrl.pack(fill=tk.X, padx=12, pady=(4, 0))
        self.lbl_time = tk.Label(ctrl, text="00:00 / 00:00", bg=BG_CARD, fg=FG_MUTED,
                                 font=("Consolas", 9))
        self.lbl_time.pack(side=tk.RIGHT, padx=(8, 0))
        self.progress = ttk.Scale(ctrl, from_=0, to=1000, orient=tk.HORIZONTAL,
                                  command=self._on_scrub)
        self.progress.pack(side=tk.LEFT, fill=tk.X, expand=True)
        # 拖动中只改时间标签；松手再跳转，避免裸流 cap.set 连跳 GOP
        self.progress.bind("<ButtonPress-1>", self._on_scrub_press)
        self.progress.bind("<ButtonRelease-1>", self._on_scrub_release)

        # 脱敏相关数据标签（多行：文件信息 + 帧率 + 分析进度，由主程序更新）
        self.lbl_info = tk.Label(self.frame, text="未导入视频", bg=BG_CARD, fg=FG_MUTED,
                                 font=("Microsoft YaHei UI", 8), anchor="w", justify="left")
        self.lbl_info.pack(fill=tk.X, padx=12, pady=(8, 0))

        # 分析进度条（由主程序更新）
        self.analyze_progress = ttk.Progressbar(self.frame, orient=tk.HORIZONTAL,
                                                mode="determinate", maximum=100)
        self.analyze_progress.pack(fill=tk.X, padx=12, pady=(4, 12))

        # 主线程渲染轮询器（每 ~15ms 从显示队列取帧刷新画面）
        self.frame.after(15, self._render_tick)

    # ---------- 主线程渲染 ----------
    def _render_tick(self):
        """主线程定时器：从显示队列取最新帧刷新画面与进度。

        窗口尺寸变化时（即便暂停、队列无新帧），也会用缓存帧重绘，保证画面跟随窗口缩放。
        """
        self._consume_pending_drop()
        need_redraw = False
        try:
            frame = self._display_q.get_nowait()
            # 精确跳转未完成时，只接受这一代的帧，旧帧不能把时间和进度条改回去
            if self._exact_loading:
                if self._queued_exact_gen == self._seek_gen:
                    self._exact_loading = False
                    self._hide_loading()
                    self._show(frame)
                    if not self._scrubbing:
                        self._update_progress(self._display_pos)
                        self._update_time(self._display_pos)
            else:
                self._show(frame)
                # 按住进度条时不要用播放位置覆盖滑块和时间
                if not self._scrubbing:
                    self._update_progress(self._display_pos)
                    self._update_time(self._display_pos)
        except queue.Empty:
            # 加载中不重绘旧画面；队列空时只在窗口尺寸变化后重绘缓存帧
            if self._exact_loading:
                pass
            elif self._last_frame is not None:
                cw, ch = self._alloc_size()
                if cw != self._last_cw or ch != self._last_ch:
                    need_redraw = True
        if need_redraw:
            self._show(self._last_frame)
        self.frame.after(15, self._render_tick)

    def _consume_pending_drop(self):
        """主循环消费 WndProc 记下的拖入路径。"""
        path = self._pending_drop_path
        bad = self._pending_drop_bad
        self._pending_drop_path = None
        self._pending_drop_bad = False
        if path:
            self.on_import(path)
        elif bad:
            _warn_drop_not_video()
        return

    # ---------- 载入 ----------
    def load(self, path):
        self._release()
        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            return False
        self.cap = cap
        self.video_path = path
        reported = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        # OpenCV 给不出总帧 = 没有索引，cap.set 只会前进 GOP
        self._linear_seek = normalize_frame_count(reported) <= 0
        self.total_frames = probe_frame_count(path, reported)
        self.fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        self.width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.btn_play.config(state=tk.NORMAL)

        # 先显示第 0 帧；检测进度还没开始，这一帧暂不画预处理框
        self._frame_idx = 0
        self._decode_idx = -1
        self._seek_pending = None
        self.detected_frames = 0
        self.analysis_done = False
        self._overlay_detected = -1
        ok, frame = cap.read()
        if ok:
            self._decode_idx = 0
            self._cap_pos = 0
            self._last_raw = frame
            self._show(self._draw_boxes(frame, 0))
        self._updating_progress = True
        try:
            self.progress.set(0)
        finally:
            self._updating_progress = False
        self._seek_pending = None
        self._update_time(0)
        # 填充脱敏相关信息（文件名 + 元数据）
        name = os.path.basename(path)
        self.lbl_info.config(
            text=f"文件：{name}\n分辨率：{self.width}×{self.height}\n"
                 f"帧率：{self.fps:.1f} fps · {self.playback_frames_text()}\n待分析…")
        return True

    # ---------- 播放 ----------
    def toggle_play(self):
        if self.playing:
            self.pause()
        else:
            self.play()

    def _on_boxes_toggle(self):
        """显示检测框开关切换：更新状态并持久化到配置文件（每个开关单独记录）。"""
        self.show_boxes = not self.show_boxes
        self._sync_boxes_btn()
        cfg = load_config()
        cfg[self.config_key] = self.show_boxes
        save_config(cfg)
        self._refresh_overlay()
        return

    def _sync_boxes_btn(self):
        """同步检测框按钮的开/关外观。"""
        # 开启时用绿色，关闭时用灰色，与参数页布尔开关一致
        if self.show_boxes:
            self.btn_boxes.config(
                text="检测框：开", bg=ACCENT_GREEN, fg="#04110a",
                activebackground=BTN_GREEN_PRESS, activeforeground="#04110a",
                highlightbackground=BTN_GREEN_BORDER,
                highlightcolor=BTN_GREEN_BORDER)
        else:
            self.btn_boxes.config(
                text="检测框：关", bg=BG_HOVER, fg=FG_MUTED,
                activebackground=BTN_NORMAL_HOVER, activeforeground="#ffffff",
                highlightbackground=BTN_NORMAL_BORDER,
                highlightcolor=BTN_NORMAL_BORDER)
        return

    def mosaic_detect_enabled(self):
        """参数页「预处理涂抹马赛克」打开时才检测、显示马赛克框。"""
        return bool(self.mosaic_toggle and cfg.MOSAIC_MASK_ENABLED)

    def _on_mosaic_toggle(self):
        """马赛克框开关切换：更新状态并持久化到配置文件。"""
        # 涂抹关闭时按钮禁用，忽略点击
        if self.mosaic_detect_enabled():
            self.show_mosaic = not self.show_mosaic
            self._sync_mosaic_btn()
            persist = load_config()
            persist[self.mosaic_config_key] = self.show_mosaic
            save_config(persist)
            self._refresh_overlay()
        return

    def _sync_mosaic_btn(self):
        """同步马赛克框按钮：涂抹关则禁用；涂抹开则恢复用户上次的开/关外观。"""
        if self.btn_mosaic is None:
            pass
        elif not self.mosaic_detect_enabled():
            # 参数关掉涂抹：框不可设置，也不画
            self.show_mosaic = False
            self.btn_mosaic.config(
                text="马赛克框：关", state=tk.DISABLED, cursor="arrow",
                bg=BG_HOVER, fg=FG_FAINT, disabledforeground=FG_FAINT,
                activebackground=BG_HOVER, activeforeground=FG_FAINT,
                highlightbackground=BTN_NORMAL_BORDER,
                highlightcolor=BTN_NORMAL_BORDER)
        else:
            # 刚从「不可设置」恢复时，读回用户上次的显示偏好
            if str(self.btn_mosaic["state"]) == tk.DISABLED:
                self.show_mosaic = bool(load_config().get(self.mosaic_config_key, True))
            self.btn_mosaic.config(state=tk.NORMAL, cursor="hand2")
            # 开启为橙色，与画面里的橙色马赛克框对应
            if self.show_mosaic:
                self.btn_mosaic.config(
                    text="马赛克框：开", bg=ACCENT_WARN, fg="#1a1204",
                    activebackground=ACCENT_WARN, activeforeground="#1a1204",
                    highlightbackground=ACCENT_WARN,
                    highlightcolor=ACCENT_WARN)
            else:
                self.btn_mosaic.config(
                    text="马赛克框：关", bg=BG_HOVER, fg=FG_MUTED,
                    activebackground=BTN_NORMAL_HOVER, activeforeground="#ffffff",
                    highlightbackground=BTN_NORMAL_BORDER,
                    highlightcolor=BTN_NORMAL_BORDER)
        return

    def _last_detected_frame(self):
        """已检测的最后一帧号。一帧都还没有时返回 -1。"""
        last = self.detected_frames - 1
        return last

    def _clamp_play_target(self, target):
        """播放和拖动都不能超过已检测的最后一帧。还没检出时返回 None。"""
        last = self._last_detected_frame()
        result = target
        # 预处理还没产出任何帧
        if last < 0:
            result = None
        elif target > last:
            result = last
        elif target < 0:
            result = 0
        return result

    def _frame_detected(self, frame_idx):
        """这一帧是否已经完成预处理。"""
        result = frame_idx is not None and 0 <= int(frame_idx) < self.detected_frames
        return result

    def _refresh_overlay(self):
        """按当前开关，用未画框的原帧重绘检测框。"""
        if self._last_raw is None:
            pass
        else:
            self._show(self._draw_boxes(self._last_raw, self._frame_idx))
        return

    def _draw_boxes(self, frame, frame_idx):
        """若开关开启，在已检测帧上画预处理缓存里的人脸框。未检测的帧不画，也不现场检测。"""
        out = frame
        boxes = None
        # 已检测帧：没有记录就是没有人脸
        if self.show_boxes and cfg.FACE_DETECT_ENABLED and self._frame_detected(frame_idx):
            boxes = self.face_boxes_by_frame.get(frame_idx) or ()
        if boxes:
            out = frame.copy()
            for i, (x, y, w, h) in enumerate(boxes, start=1):
                cv2.rectangle(out, (x, y), (x + w, y + h), BOX_COLOR, BOX_THICKNESS)
                cv2.putText(out, f"Face {i}", (x, max(y - 10, 15)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2,
                            cv2.LINE_AA)
        out = self._draw_plate_boxes(out, frame, frame_idx)
        out = self._draw_mosaic_rects(out, frame, frame_idx)
        return out

    def _draw_plate_boxes(self, out, frame, frame_idx):
        """检测框打开时画已检测帧上的车牌框。没有记录就是没有车牌。"""
        result = out
        plates = None
        if self.show_boxes and cfg.PLATE_DETECT_ENABLED and self._frame_detected(frame_idx):
            plates = self.plate_boxes_by_frame.get(frame_idx) or ()
        if plates:
            if result is frame:
                result = frame.copy()
            for i, (x, y, w, h) in enumerate(plates, start=1):
                cv2.rectangle(result, (x, y), (x + w, y + h), PLATE_BOX_COLOR, BOX_THICKNESS)
                cv2.putText(result, "Plate %d" % i, (x, max(y - 10, 15)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, PLATE_BOX_COLOR, 2,
                            cv2.LINE_AA)
        return result

    def _draw_mosaic_rects(self, out, raw, frame_idx):
        """若马赛克框开关开启，在已检测帧上画预处理记下的橙色框。"""
        if self.show_mosaic:
            rects = ()
            if self._frame_detected(frame_idx):
                rects = self.mosaic_rects_by_frame.get(frame_idx) or ()
            if rects:
                # out 可能仍是原帧本身，先复制再画，避免污染 _last_raw
                if out is raw:
                    out = raw.copy()
                for i, (x, y, w, h) in enumerate(rects, start=1):
                    cv2.rectangle(out, (x, y), (x + w, y + h), MOSAIC_BOX_COLOR, BOX_THICKNESS)
                    cv2.putText(out, f"Mosaic {i}", (x, min(y + h + 16, out.shape[0] - 4)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, MOSAIC_BOX_COLOR, 2,
                                cv2.LINE_AA)
        return out

    def play(self):
        if self.cap is None:
            return
        self._play_gen += 1
        gen = self._play_gen
        self.playing = True
        self._stop.clear()
        self.btn_play.config(text="暂停", bg=ACCENT_RED, fg="#ffffff")
        threading.Thread(target=self._play_loop, args=(gen,), daemon=True).start()

    def pause(self):
        self.playing = False
        self._stop.set()
        self.btn_play.config(text="播放", bg=BG_HOVER, fg=FG)

    def show_frame(self, frame_idx):
        """暂停并显示已检测的第 frame_idx 帧。画面先显示「加载中」。"""
        shown = False
        target = None
        if self.cap is not None and frame_idx is not None and int(frame_idx) >= 0:
            target = self._clamp_play_target(int(frame_idx))
        # 未检测的帧不跳
        if target is not None:
            self.pause()
            gen = self._begin_seek(exact=True)
            self._frame_idx = target
            self._update_progress(target)
            self._update_time(target)
            self._clear_display_q()
            self._show_loading()
            threading.Thread(
                target=self._seek_worker, args=(gen, target),
                daemon=True).start()
            shown = True
        return shown

    def cancel_show_frame(self):
        """停掉尚未完成的精确跳转，不再改画面。"""
        with self._exact_lock:
            self._seek_gen += 1
            self._exact_loading = False
        self._clear_display_q()
        self._hide_loading()
        return

    def _show_loading(self):
        """清掉当前画面，中间写「加载中」。"""
        self._last_frame = None
        self._paint_canvas_bg()
        self._set_drop_hint_visible(False)
        self.lbl_loading.place(relx=0.5, rely=0.5, anchor="center")
        self.lbl_loading.lift()
        return

    def _hide_loading(self):
        if getattr(self, "lbl_loading", None) is not None:
            self.lbl_loading.place_forget()
        return

    def _clear_display_q(self):
        try:
            while True:
                self._display_q.get_nowait()
        except queue.Empty:
            pass
        return

    def _play_reached_end(self):
        """整段都已检测完，可以循环回第 0 帧。"""
        result = (self.analysis_done
                  and self.total_frames > 0
                  and self.detected_frames >= self.total_frames)
        return result

    def _read_detected_frame(self, target):
        """持锁调用。只读已检测帧，走 decode_seek。返回 (ok, 帧副本)。"""
        result_ok = False
        result_frame = None
        clamped = self._clamp_play_target(target)
        if clamped is not None and self.cap is not None:
            # 已经停在目标帧：直接用缓存画面
            if clamped == self._decode_idx and self._last_raw is not None:
                result_ok = True
                result_frame = self._last_raw.copy()
            else:
                self.cap, self._decode_idx, ok, frame = decode_seek(
                    self.cap, self.video_path, self._decode_idx,
                    clamped, self._linear_seek)
                if ok and frame is not None:
                    result_ok = True
                    result_frame = frame.copy()
                    self._last_raw = result_frame
            if result_ok:
                self._frame_idx = clamped
                self._cap_pos = clamped
        return result_ok, result_frame

    def keep_decoded_frame(self, frame_idx, frame):
        """检测完成后按帧号留下原帧。顺播从这里取，分析未结束时不再读文件。"""
        if frame is None:
            return
        frame_idx = int(frame_idx)
        with self._ready_lock:
            self._ready_frames[frame_idx] = frame
            # 没在播放时播放位置不前进，只留刚完成的这一帧
            if self.playing:
                floor = self._decode_idx
            else:
                floor = frame_idx
            for old in list(self._ready_frames):
                if old < floor:
                    del self._ready_frames[old]
            extra = len(self._ready_frames) - _READY_KEEP
            # 超限时丢掉离播放位置最远的，下一帧仍留在缓存里
            if extra > 0 and self.playing:
                ahead = sorted(i for i in self._ready_frames if i > floor)
                for old in ahead[-extra:]:
                    del self._ready_frames[old]
        return

    def take_decoded_frame(self, frame_idx):
        """取出检测时留下的这一帧。没有时返回 None。"""
        frame = None
        frame_idx = int(frame_idx)
        with self._ready_lock:
            frame = self._ready_frames.pop(frame_idx, None)
            if frame is not None:
                for old in list(self._ready_frames):
                    if old < frame_idx:
                        del self._ready_frames[old]
        return frame

    def _begin_seek(self, exact=False):
        """作废上一次跳转，返回新代次。exact 时显示「加载中」。"""
        with self._exact_lock:
            self._seek_gen += 1
            gen = self._seek_gen
            self._exact_loading = bool(exact)
            self._seek_pending = None
        return gen

    def _seek_worker(self, gen, target):
        """后台顺序跳到目标帧，结果进显示队列。"""
        if gen != self._seek_gen or self.cap is None:
            return
        with self._cap_lock:
            if gen != self._seek_gen or self.cap is None:
                return
            ok, frame = self._read_detected_frame(target)
            if ok and gen == self._seek_gen:
                drawn = self._draw_boxes(frame, self._frame_idx)
                self._queued_exact_gen = gen
                self._push_display(self._fit_for_display(drawn), self._frame_idx)
                self._seek_pending = None
        return

    def _play_loop(self, gen):
        """只播已检测帧。跳转与前进共用顺序解码；拖动目标与播放位置分开。"""
        delay = 1.0 / self.fps if self.fps > 0 else 0.04
        while self.playing and not self._stop.is_set() and gen == self._play_gen:
            if self.cap is None:
                break
            # 按住进度条：停解码，避免盖掉拖动目标
            if self._scrubbing:
                self._stop.wait(0.02)
                continue
            t0 = time.time()
            action = "stop"
            frame = None
            next_idx = None
            with self._cap_lock:
                pending = self._seek_pending
                self._seek_pending = None
                # 分支：松手跳转，走解码器
                if pending is not None:
                    ok, frame = self._read_detected_frame(pending)
                    action = "frame" if ok else "wait"
                else:
                    next_idx = 0 if self._decode_idx < 0 else self._decode_idx + 1
                    # 分支：下一帧已检测。分析未结束时只用预处理留下的帧
                    if next_idx < self.detected_frames:
                        action = "next"
                    # 分支：整段检测完，循环回开头
                    elif self._play_reached_end():
                        ok, frame = self._read_detected_frame(0)
                        action = "frame" if ok else "stop"
                    # 分支：检测还在跑，等下一帧
                    elif not self.analysis_done:
                        action = "wait"
                    else:
                        action = "stop"
            if action == "next":
                cached = self.take_decoded_frame(next_idx)
                # 分析还在跑且这一帧是预处理留下的：不读文件
                if cached is not None:
                    frame = cached
                    with self._cap_lock:
                        self._decode_idx = next_idx
                        self._frame_idx = next_idx
                        self._last_raw = frame
                    action = "frame"
                else:
                    with self._cap_lock:
                        if self.cap is None:
                            action = "stop"
                        elif self._cap_pos == next_idx - 1 or (
                                next_idx == 0 and self._cap_pos < 0):
                            ok, raw = (self.cap.read()
                                       if self.cap is not None else (False, None))
                            if ok and raw is not None:
                                self._cap_pos = next_idx
                                self._decode_idx = next_idx
                                self._frame_idx = next_idx
                                frame = raw.copy()
                                self._last_raw = frame
                                action = "frame"
                            else:
                                action = "stop"
                        else:
                            # 播放位置和文件位置已经岔开，跳回这一帧再继续
                            ok, frame = self._read_detected_frame(next_idx)
                            action = "frame" if ok else "stop"
            # 还没检出下一帧：停在当前画面等
            if action == "wait":
                self._stop.wait(0.05)
                continue
            if action != "frame" or frame is None:
                if gen == self._play_gen:
                    self.pause()
                break
            if gen != self._play_gen:
                break
            drawn = self._draw_boxes(frame, self._frame_idx)
            # 缩放送进队列之前做完，界面线程只贴图
            self._push_display(self._fit_for_display(drawn), self._frame_idx)
            remain = delay - (time.time() - t0)
            if remain > 0:
                self._stop.wait(remain)

    def _push_display(self, frame, pos):
        """把帧丢进显示队列，满则丢旧帧。"""
        self._display_pos = max(pos, 0)
        try:
            self._display_q.put_nowait(frame)
        except queue.Full:
            try:
                self._display_q.get_nowait()
            except queue.Empty:
                pass
            try:
                self._display_q.put_nowait(frame)
            except queue.Full:
                pass
        return

    def _on_scrub_press(self, event=None):
        self._scrubbing = True
        # 加载中改拖进度条：这次列表跳转作废
        if self._exact_loading:
            with self._exact_lock:
                self._seek_gen += 1
                self._exact_loading = False
            self._clear_display_q()
            self._hide_loading()
        if not self._scrub_bound:
            self.frame.bind_all("<ButtonRelease-1>", self._on_scrub_release)
            self._scrub_bound = True
        return

    def _on_scrub(self, val):
        if self.cap is None:
            return
        if self._updating_progress:
            return
        # 裸码流没有可靠总帧数，拖进度条无法换算目标帧
        if self.total_frames <= 1:
            return
        ratio = float(val) / 1000.0
        asked = int(ratio * max(self.total_frames - 1, 0))
        target = self._clamp_play_target(asked)
        # 不能拖过已检测的最后一帧
        if target is None:
            self._set_progress_value(0)
            return
        if target < asked:
            self._set_progress_value(target)
        # 拖动中只改时钟；目标帧单独记，播放线程不能覆盖
        self._scrub_frame = target
        self._frame_idx = target
        self._update_time(target)
        # 没有鼠标 Press 的调节（如键盘）：立刻跳转
        if not self._scrubbing:
            self._request_seek(target)
        return

    def _on_scrub_release(self, event=None):
        if not self._scrubbing:
            return
        if self._scrub_bound:
            try:
                self.frame.unbind_all("<ButtonRelease-1>")
            except tk.TclError:
                pass
            self._scrub_bound = False
        self._scrubbing = False
        if self.cap is None or self.total_frames <= 1:
            return
        self._request_seek(int(self._scrub_frame))
        return

    def _request_seek(self, target):
        """按拖动目标跳转：播放中交给播放线程，暂停时后台解码。"""
        clamped = self._clamp_play_target(target)
        if clamped is None:
            return
        self._seek_pending = clamped
        if not self.playing:
            gen = self._begin_seek(exact=False)
            threading.Thread(
                target=self._seek_worker, args=(gen, clamped),
                daemon=True).start()
        return

    def _alloc_size(self):
        """返回视频面板当前被分配的宽高，不用 Label 请求尺寸（图片会把它撑大）。"""
        w = int(self.video_panel.winfo_width())
        h = int(self.video_panel.winfo_height())
        if w < 10 or h < 10:
            w, h = 420, 260
        return w, h

    def _fit_for_display(self, frame):
        """缩到当前窗口大小。预览用线性插值，不占界面线程做整帧 INTER_AREA。"""
        cw = self._last_cw
        ch = self._last_ch
        if cw < 10 or ch < 10:
            cw, ch = 420, 260
        height, width = frame.shape[:2]
        scale = min(cw / float(width), ch / float(height))
        fitted = frame
        # 已经不比窗口大，不用再缩
        if scale < 0.99 and width > 0 and height > 0:
            nw = max(int(width * scale), 1)
            nh = max(int(height * scale), 1)
            fitted = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
        return fitted

    def _show(self, frame_bgr):
        self._last_frame = frame_bgr          # 缓存原始帧，供窗口缩放时重绘
        cw, ch = self._alloc_size()
        self._last_cw, self._last_ch = cw, ch  # 记录上次渲染尺寸
        resized = self._fit_for_display(frame_bgr)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        import PIL.Image
        import PIL.ImageTk
        img = PIL.Image.fromarray(rgb)
        self._tk_image = PIL.ImageTk.PhotoImage(img)
        self.canvas.config(image=self._tk_image, width=cw, height=ch)
        self._set_drop_hint_visible(False)

    def _on_video_resize(self, event=None):
        cw, ch = self._alloc_size()
        # 尺寸没变则不必重绘，避免 Configure 循环
        if cw == self._last_cw and ch == self._last_ch:
            return
        # 精确跳转未完成：保持「加载中」，不要把旧帧缩回来
        if self._exact_loading:
            self._show_loading()
            return
        # 有画面则按新尺寸缩放；无画面则铺实心底。用未画框原图，避免把已经缩小的画面再放大
        source = self._last_raw if self._last_raw is not None else self._last_frame
        if source is None:
            self._paint_canvas_bg()
        else:
            self._show(source)
        return

    def _paint_canvas_bg(self):
        """用实心位图铺满视频区，DWM 玻璃下 Label 背景色本身不够。"""
        import PIL.Image
        import PIL.ImageTk
        self._last_frame = None
        w, h = self._alloc_size()
        self._last_cw, self._last_ch = w, h
        img = PIL.Image.new("RGB", (w, h), (0x05, 0x07, 0x0b))
        self._tk_image = PIL.ImageTk.PhotoImage(img)
        self.canvas.config(image=self._tk_image, width=w, height=h)
        self._set_drop_hint_visible(True)
        return

    def _set_drop_hint_visible(self, visible):
        """空画面显示拖入提示；已有视频则隐藏。"""
        if not hasattr(self, "lbl_drop_hint"):
            pass
        elif visible:
            self.lbl_drop_hint.place(relx=0.5, rely=0.5, anchor="center")
            self.lbl_drop_hint.lift()
        else:
            self.lbl_drop_hint.place_forget()
        return

    def _enable_file_drop(self):
        """让画面区接受资源管理器拖入的视频文件。"""
        if sys.platform != "win32":
            return
        widgets = [self.video_panel, self.canvas]
        if getattr(self, "lbl_drop_hint", None) is not None:
            widgets.append(self.lbl_drop_hint)
        for w in widgets:
            try:
                self._hook_file_drop(w)
            except Exception:
                continue  # 单个控件挂钩失败不影响其它
        return

    def _hook_file_drop(self, widget):
        """对单个控件 HWND 启用 WM_DROPFILES，并替换窗口过程以收取路径。"""
        import ctypes
        from ctypes import wintypes
        hwnd = 0
        try:
            hwnd = int(widget.winfo_id())
        except (tk.TclError, ValueError, TypeError):
            hwnd = 0
        if not hwnd:
            return
        for item in self._drop_hooks:
            if item[0] == hwnd:
                return  # 已挂钩，避免重复替换 WndProc
        user32 = ctypes.windll.user32
        shell32 = ctypes.windll.shell32
        WM_DROPFILES = 0x0233
        GWL_WNDPROC = -4
        LRESULT = ctypes.c_ssize_t
        WNDPROC = ctypes.WINFUNCTYPE(
            LRESULT, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)
        # 64 位必须用 *PtrW，并把第三参当成指针，否则会 OverflowError
        get_long = user32.GetWindowLongPtrW
        set_long = user32.SetWindowLongPtrW
        get_long.argtypes = [wintypes.HWND, ctypes.c_int]
        get_long.restype = ctypes.c_void_p
        set_long.argtypes = [wintypes.HWND, ctypes.c_int, ctypes.c_void_p]
        set_long.restype = ctypes.c_void_p
        user32.CallWindowProcW.argtypes = [
            ctypes.c_void_p, wintypes.HWND, wintypes.UINT,
            wintypes.WPARAM, wintypes.LPARAM]
        user32.CallWindowProcW.restype = LRESULT
        old_proc = get_long(hwnd, GWL_WNDPROC)

        def _wndproc(h, msg, wp, lp):
            result = 0
            # 禁止在 WndProc 里调 Tk（after/弹窗会把 GIL 弄乱），只记下路径
            if msg == WM_DROPFILES:
                try:
                    paths = _hdrop_paths(wp)
                    chosen = pick_dropped_video(paths)
                    if chosen:
                        self._pending_drop_path = chosen
                        self._pending_drop_bad = False
                    else:
                        self._pending_drop_bad = True
                except Exception:
                    self._pending_drop_bad = True
                result = 0
            else:
                result = user32.CallWindowProcW(old_proc, h, msg, wp, lp)
            return result

        cb = WNDPROC(_wndproc)
        set_long(hwnd, GWL_WNDPROC, ctypes.cast(cb, ctypes.c_void_p))
        shell32.DragAcceptFiles(wintypes.HWND(hwnd), True)
        self._drop_hooks.append((hwnd, old_proc, cb))
        return

    def _set_progress_value(self, pos):
        """把进度条拨到 pos 帧。不走播放位置回写。"""
        if self.total_frames > 1:
            self._updating_progress = True
            try:
                self.progress.set(pos / (self.total_frames - 1) * 1000.0)
            finally:
                self._updating_progress = False
        return

    def _update_progress(self, pos):
        if getattr(self, "_scrubbing", False):
            return  # 用户正拖进度条，不要把滑块拽回播放位置
        self._set_progress_value(pos)
        return

    def playback_frames_text(self):
        """当前画面帧号和总帧数。还没导入时只留总帧数。"""
        total = format_frame_count(self.total_frames)
        text = "总帧数：%s" % total
        # 已导入才带上当前播放帧；空窗口仍是原来的总帧数
        if self.video_path:
            text = "当前帧：%d / %s" % (self._shown_pos, text)
        return text

    def _update_time(self, pos):
        self._shown_pos = max(0, int(pos))
        cur_sec = duration_seconds(pos, self.fps)
        # 未知总帧：只显示当前时间
        if self.total_frames > 0:
            total_txt = self._fmt(duration_seconds(self.total_frames, self.fps))
        else:
            total_txt = "--:--"
        self.lbl_time.config(text=f"{self._fmt(cur_sec)} / {total_txt}")

    @staticmethod
    def _fmt(seconds):
        seconds = max(0, int(seconds))
        m, s = divmod(seconds, 60)
        return f"{m:02d}:{s:02d}"

    @staticmethod
    def _bind_press_feedback(btn, press_color, normal_color):
        """给按钮绑定按下变暗/松开还原的交互反馈。"""
        btn.bind("<ButtonPress-1>", lambda e: btn.config(bg=press_color))
        btn.bind("<ButtonRelease-1>", lambda e: btn.config(bg=normal_color))

    def _reset_play_chrome(self):
        """播放按钮和进度条回到未播放。重新导入和清空视频都走这里。"""
        self.btn_play.config(
            text="播放", bg=BG_HOVER, fg=FG,
            activebackground=BTN_NORMAL_HOVER, activeforeground="#ffffff")
        self._updating_progress = True
        try:
            self.progress.set(0)
        finally:
            self._updating_progress = False
        self.lbl_time.config(text="00:00 / --:--")
        return

    def _release(self):
        # 先停止播放，避免播放线程在释放后继续读 cap
        self._play_gen += 1
        self.playing = False
        self._stop.set()
        self._clear_display_q()
        self._display_pos = 0
        self._shown_pos = 0
        self._reset_play_chrome()
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self._last_raw = None
        self._cap_pos = -1
        with self._ready_lock:
            self._ready_frames = {}
        self.detected_frames = 0
        self.analysis_done = False
        self._overlay_detected = -1
        self._frame_idx = 0
        self._decode_idx = -1
        self._seek_pending = None
        self._scrub_frame = 0
        with self._exact_lock:
            self._seek_gen += 1
            self._exact_loading = False
        self._hide_loading()
        self._scrubbing = False
        if self._scrub_bound:
            try:
                self.frame.unbind_all("<ButtonRelease-1>")
            except tk.TclError:
                pass
            self._scrub_bound = False
        return

