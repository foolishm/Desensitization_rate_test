# -*- coding: utf-8 -*-
"""获取车牌训练数据。

画框、确认和抽帧都在这里。每次确认同时写两份结果：
本目录「标注结果」里的 json，以及 dataset 下的图片和 13 列标签。
右侧勾选的宽度会再写入 plate_score_net/train_data，只缩小不放大。
框一律记为单层牌。没有框的帧是负样本，图片仍保存，标签文件为空。
"""

import json
import os
import sys

import cv2
import numpy as np


_ROOT = os.path.dirname(os.path.abspath(__file__))
_OUT_DIR = os.path.join(_ROOT, "标注结果")
_DATASET = os.path.join(_ROOT, "dataset")
_TRAIN = os.path.join(os.path.dirname(_ROOT), "plate_score_net", "train_data")
_WIDTH_FILE = os.path.join(_ROOT, "分辨率.json")
# 训练用的宽度。2K、4K 不采集：检测时更宽的档不会把 720P 放大，train_data 里也没有这两档
SCALE_WIDTHS = (640, 854, 1280, 1920)
_MAX_W = 1600
_MAX_H = 900
_MIN_BOX = 4
_STEP = 10


def _quad(edge, cursor):
    """由一条边和光标得到平行四边形。对边平行，角不必是直角。"""
    ax, ay = edge[0]
    bx, by = edge[1]
    dx = float(bx - ax)
    dy = float(by - ay)
    length = (dx * dx + dy * dy) ** 0.5
    quad = None
    # 第一条边太短，方向不稳定，不生成框
    if length >= _MIN_BOX:
        px = -dy / length
        py = dx / length
        vx = float(cursor[0] - ax)
        vy = float(cursor[1] - ay)
        dist = vx * px + vy * py
        # 两条对边贴在一起，没有面积
        if abs(dist) >= _MIN_BOX:
            quad = (
                (int(round(ax)), int(round(ay))),
                (int(round(bx)), int(round(by))),
                (int(round(bx + vx)), int(round(by + vy))),
                (int(round(ax + vx)), int(round(ay + vy))),
            )
    return quad


def _center(quad):
    """四个角的中心。"""
    sx = 0.0
    sy = 0.0
    for x, y in quad:
        sx += x
        sy += y
    count = float(len(quad))
    return (sx / count, sy / count)


def _near(a, b, limit):
    """两点是否近到可以抓住把手。"""
    dx = a[0] - b[0]
    dy = a[1] - b[1]
    return dx * dx + dy * dy <= limit * limit


def _set_corner(quad, index, x, y):
    """移动一个角，并让对边保持平行。"""
    pts = [[float(px), float(py)] for px, py in quad]
    # 第 2 个角由另外三个角算出，拖它等于拖第 3 个角
    if index == 2:
        pts[3][0] += x - pts[2][0]
        pts[3][1] += y - pts[2][1]
    else:
        pts[index][0] = float(x)
        pts[index][1] = float(y)
    p0, p1, p3 = pts[0], pts[1], pts[3]
    pts[2] = [p1[0] + p3[0] - p0[0], p1[1] + p3[1] - p0[1]]
    corners = []
    for px, py in pts:
        corners.append((int(round(px)), int(round(py))))
    return tuple(corners)


def _translate(quad, dx, dy):
    """整体平移。"""
    moved = []
    for x, y in quad:
        moved.append((int(round(x + dx)), int(round(y + dy))))
    return tuple(moved)


def _rotate(quad, center, delta):
    """绕中心旋转。delta 为弧度。"""
    import math
    cosine = math.cos(delta)
    sine = math.sin(delta)
    rotated = []
    for x, y in quad:
        dx = x - center[0]
        dy = y - center[1]
        rotated.append((
            int(round(cosine * dx - sine * dy + center[0])),
            int(round(sine * dx + cosine * dy + center[1])),
        ))
    return tuple(rotated)


def _rotate_handle(quad, scale):
    """角度把手：在第一条边中点的外侧。scale 为显示缩放。"""
    ax, ay = quad[0]
    bx, by = quad[1]
    dx = float(bx - ax)
    dy = float(by - ay)
    length = (dx * dx + dy * dy) ** 0.5
    point = None
    # 边长为 0 时没有外侧方向
    if length > 0 and scale > 0:
        px = -dy / length
        py = dx / length
        cx, cy = _center(quad)
        mx = (ax + bx) / 2.0
        my = (ay + by) / 2.0
        # 把手放到远离中心的一侧，避免盖住车牌
        if (cx - mx) * px + (cy - my) * py > 0:
            px = -px
            py = -py
        dist = 28.0 / scale
        point = (mx + px * dist, my + py * dist)
    return point


def _inside_quad(quad, x, y):
    """点是否在凸四边形内。边上的点算在里面。"""
    inside = True
    sign = 0
    count = len(quad)
    index = 0
    while index < count and inside:
        x1, y1 = quad[index]
        x2, y2 = quad[(index + 1) % count]
        cross = (x2 - x1) * (y - y1) - (y2 - y1) * (x - x1)
        # 叉积为 0 表示点在这条边上
        if cross != 0:
            this = 1 if cross > 0 else -1
            if sign == 0:
                sign = this
            elif this != sign:
                inside = False
        index += 1
    return inside


def _parse_box(raw):
    """旧文件是 [x, y, w, h]，新文件是四个角点。"""
    box = None
    # 四个数字是正矩形，转成四个角再统一处理
    if len(raw) == 4 and not isinstance(raw[0], (list, tuple)):
        x, y, w, h = int(raw[0]), int(raw[1]), int(raw[2]), int(raw[3])
        box = ((x, y), (x + w, y), (x + w, y + h), (x, y + h))
    elif len(raw) == 4:
        pts = []
        for pt in raw:
            pts.append((int(pt[0]), int(pt[1])))
        box = tuple(pts)
    return box


def _hit_box(boxes, x, y):
    """返回包含 (x, y) 的最后一个框下标。没有则返回 -1。"""
    found = -1
    index = len(boxes) - 1
    while index >= 0 and found < 0:
        # 从后往前，后画的框优先删
        if _inside_quad(boxes[index], x, y):
            found = index
        index -= 1
    return found


def _sample_index(index, total):
    """帧号收到 0、10、20……且不超过最后一帧。"""
    result = 0
    # 空视频没有可抽取的帧
    if total > 0:
        last = ((total - 1) // _STEP) * _STEP
        snapped = (int(index) // _STEP) * _STEP
        if snapped < 0:
            snapped = 0
        if snapped > last:
            snapped = last
        result = snapped
    return result


def _view_scale(width, height):
    """显示缩放比。画面比窗口上限大时缩小，否则按 1。"""
    scale = min(_MAX_W / float(width), _MAX_H / float(height))
    # 比窗口小的视频不放大，避免像素被拉糊
    if scale > 1.0:
        scale = 1.0
    return scale


def result_path(video_path):
    """标注文件路径。同名文件属于另一段视频时另起一个文件。"""
    stem = os.path.splitext(os.path.basename(video_path))[0]
    path = os.path.join(_OUT_DIR, stem + "_plates.json")
    # 同名文件属于另一段视频时，不覆盖原来的标注
    if os.path.isfile(path):
        with open(path, "r", encoding="utf-8") as handle:
            stored = json.load(handle).get("video", "")
        if stored and os.path.abspath(stored) != os.path.abspath(video_path):
            path = os.path.join(_OUT_DIR, stem + "_2_plates.json")
    return path


def load_frames(path):
    """读出已标注帧。键是帧号，值是框列表。文件不存在时为空。"""
    frames = {}
    # 第一次打开这段视频，还没有结果文件
    if os.path.isfile(path):
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        for item in data.get("frames") or []:
            boxes = []
            for raw in item.get("boxes") or []:
                box = _parse_box(raw)
                # 读不懂的项跳过，避免坏数据把窗口弄崩
                if box is not None:
                    boxes.append(box)
            frames[int(item["index"])] = boxes
    return frames


def save_frames(path, video_path, width, height, frames):
    """把已确认的帧写成 json。空框列表表示这一帧是负样本。"""
    items = []
    for index in sorted(frames):
        boxes = []
        for quad in frames[index]:
            corners = []
            for x, y in quad:
                corners.append([int(x), int(y)])
            boxes.append(corners)
        items.append({"index": int(index), "boxes": boxes})
    payload = {
        "video": os.path.abspath(video_path),
        "width": int(width),
        "height": int(height),
        "frames": items,
    }
    os.makedirs(os.path.dirname(path), exist_ok=True)
    temp = path + ".tmp"
    with open(temp, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    os.replace(temp, path)
    return path


def _draw_poly(view, corners, scale, origin_x, origin_y, color):
    """把四个角按显示缩放和平移画成闭合多边形。"""
    pts = []
    for x, y in corners:
        pts.append([
            int(round(origin_x + x * scale)),
            int(round(origin_y + y * scale)),
        ])
    cv2.polylines(view, [np.asarray(pts, np.int32)], True, color, 2)
    return


def _draw_handles(view, quad, scale, origin_x, origin_y):
    """选中框的四个角和角度把手。"""
    for x, y in quad:
        cx = int(round(origin_x + x * scale))
        cy = int(round(origin_y + y * scale))
        cv2.rectangle(view, (cx - 4, cy - 4), (cx + 4, cy + 4), (0, 255, 255), -1)
    handle = _rotate_handle(quad, scale)
    # 没有稳定的边时不画角度把手
    if handle is not None:
        hx = int(round(origin_x + handle[0] * scale))
        hy = int(round(origin_y + handle[1] * scale))
        mx = int(round(origin_x + (quad[0][0] + quad[1][0]) * 0.5 * scale))
        my = int(round(origin_y + (quad[0][1] + quad[1][1]) * 0.5 * scale))
        cv2.line(view, (mx, my), (hx, hy), (0, 180, 255), 1)
        cv2.circle(view, (hx, hy), 6, (0, 180, 255), -1)
    return


def _blit_frame(canvas, frame, scale, origin_x, origin_y):
    """只把窗口里看得到的那一块画面贴上去。"""
    area_h, area_w = canvas.shape[:2]
    frame_h, frame_w = frame.shape[:2]
    x0 = int((0 - origin_x) / scale)
    y0 = int((0 - origin_y) / scale)
    x1 = int((area_w - origin_x) / scale) + 1
    y1 = int((area_h - origin_y) / scale) + 1
    # 裁到画面范围内
    if x0 < 0:
        x0 = 0
    if y0 < 0:
        y0 = 0
    if x1 > frame_w:
        x1 = frame_w
    if y1 > frame_h:
        y1 = frame_h
    # 窗口里没有这块画面
    if x1 > x0 and y1 > y0:
        crop = frame[y0:y1, x0:x1]
        dw = max(1, int(round((x1 - x0) * scale)))
        dh = max(1, int(round((y1 - y0) * scale)))
        # 缩小用面积插值，放大用线性，避免放大后发糊成色块
        if scale < 1.0:
            resized = cv2.resize(crop, (dw, dh), interpolation=cv2.INTER_AREA)
        else:
            resized = cv2.resize(crop, (dw, dh), interpolation=cv2.INTER_LINEAR)
        dx = int(round(origin_x + x0 * scale))
        dy = int(round(origin_y + y0 * scale))
        sx0 = 0
        sy0 = 0
        # 贴到窗口左边或上边之外的部分丢掉
        if dx < 0:
            sx0 = -dx
            dx = 0
        if dy < 0:
            sy0 = -dy
            dy = 0
        dx1 = min(area_w, dx + resized.shape[1] - sx0)
        dy1 = min(area_h, dy + resized.shape[0] - sy0)
        if dx1 > dx and dy1 > dy:
            canvas[dy:dy1, dx:dx1] = resized[sy0:sy0 + (dy1 - dy), sx0:sx0 + (dx1 - dx)]
    return


def _paint(frame, boxes, drag, edge, cursor, scale, origin_x, origin_y, area_w, area_h, selected):
    """在窗口大小的画布上画可见画面和框。提示不画在画面上。"""
    view = np.zeros((max(1, int(area_h)), max(1, int(area_w)), 3), np.uint8)
    _blit_frame(view, frame, scale, origin_x, origin_y)
    index = 0
    while index < len(boxes):
        quad = boxes[index]
        color = (0, 165, 255) if index == selected else (0, 255, 0)
        _draw_poly(view, quad, scale, origin_x, origin_y, color)
        # 只有选中的框显示角点和角度把手
        if index == selected:
            _draw_handles(view, quad, scale, origin_x, origin_y)
        index += 1
    # 第一条边还按着鼠标时，先画这条边
    if drag is not None:
        a = (
            int(round(origin_x + drag[0][0] * scale)),
            int(round(origin_y + drag[0][1] * scale)),
        )
        b = (
            int(round(origin_x + drag[1][0] * scale)),
            int(round(origin_y + drag[1][1] * scale)),
        )
        cv2.line(view, a, b, (0, 255, 255), 2)
    # 边已松开，黄框跟着邻角变成平行四边形
    if edge is not None and cursor is not None:
        quad = _quad(edge, cursor)
        if quad is not None:
            _draw_poly(view, quad, scale, origin_x, origin_y, (0, 255, 255))
    return view


def _to_original(x, y, scale, width, height):
    """显示坐标换回解码帧像素，并限制在画面内。"""
    ox = int(round(x / scale))
    oy = int(round(y / scale))
    ox = min(max(ox, 0), width - 1)
    oy = min(max(oy, 0), height - 1)
    return ox, oy


class PlateAnnotator(object):
    """一个视频窗口。按 N 确认当前帧，没有框就记成负样本。"""

    def __init__(self, video_path):
        self.video_path = os.path.abspath(video_path)
        self.out_path = result_path(self.video_path)
        self.frames = load_frames(self.out_path)
        self.cap = cv2.VideoCapture(self.video_path)
        self.total = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.scale = _view_scale(self.width, self.height)
        self.step = _STEP
        self.view_scale = self.scale
        self.origin_x = 0.0
        self.origin_y = 0.0
        self.panning = False
        self.pan_last = None
        self.img_dw = 1
        self.img_dh = 1
        self.area_w = max(1, int(round(self.width * self.scale)))
        self.area_h = max(1, int(round(self.height * self.scale)))
        self.panel_w = 320
        self.fullscreen = False
        self.index = 0
        # 已有记录时从最后一帧之后的下一个抽帧点接着标
        if self.frames:
            self.index = _sample_index(max(self.frames) + _STEP, self.total)
        self.boxes = list(self.frames.get(self.index, []))
        self.dirty = False
        self.drag = None
        self.edge = None
        self.cursor = None
        self.selected = None
        self.edit = None
        self.edit_index = 0
        self.grab = None
        self.origin = None
        self.frame = None
        self.root = None
        self.video_box = None
        self.video_label = None
        self.skip_var = None
        self.skip_entry = None
        self.help_var = None
        self.help_label = None
        self.full_btn = None
        self.photo = None

    def close(self):
        """释放视频。重复调用无副作用。"""
        cap = self.cap
        # 已经放过的捕获不再 release
        if cap is not None:
            cap.release()
            self.cap = None
        return

    def _skip_count(self):
        """读取右侧跳过帧数。小于 1 或不是整数时保持上一次的有效值。"""
        count = self.step
        text = ""
        # 界面还没建好时用默认步长
        if self.skip_var is not None:
            text = self.skip_var.get().strip()
        parsed = 0
        # 空着或写了字母时不当成新的步长
        if text.isdigit():
            parsed = int(text)
        if parsed >= 1:
            count = parsed
            self.step = parsed
        elif self.skip_var is not None:
            self.skip_var.set(str(self.step))
        return count

    def _confirm_skip(self):
        """采用输入的跳过帧数，并把键盘焦点交回画面。"""
        self._skip_count()
        self._refresh_help()
        # 焦点留在输入框时，N、P 这些键会变成输入，快捷键不再响应
        if self.video_label is not None:
            self.video_label.focus_set()
        return

    def _fit_scale(self):
        """整幅画面刚好铺进当前窗口的缩放比。"""
        scale = self.scale
        # 窗口区域还没出来时用打开时的比例
        if self.area_w > 1 and self.area_h > 1 and self.width > 0 and self.height > 0:
            scale = min(self.area_w / float(self.width), self.area_h / float(self.height))
        if scale <= 0:
            scale = self.scale
        return scale

    def _clamp_origin(self):
        """放大时不把画面拖出窗口留出多余黑边；缩到铺满时居中。"""
        disp_w = self.width * self.view_scale
        disp_h = self.height * self.view_scale
        # 画面比窗口窄时只能居中，不能再平移出缝
        if disp_w <= self.area_w:
            self.origin_x = (self.area_w - disp_w) / 2.0
        else:
            low = self.area_w - disp_w
            if self.origin_x > 0:
                self.origin_x = 0.0
            if self.origin_x < low:
                self.origin_x = low
        if disp_h <= self.area_h:
            self.origin_y = (self.area_h - disp_h) / 2.0
        else:
            low = self.area_h - disp_h
            if self.origin_y > 0:
                self.origin_y = 0.0
            if self.origin_y < low:
                self.origin_y = low
        return

    def _reset_view(self):
        """窗口尺寸变化后恢复成整幅铺满。"""
        self.view_scale = self._fit_scale()
        self._clamp_origin()
        return

    def _zoom_at(self, x, y, factor):
        """以窗口坐标 (x, y) 为中心缩放。不能小于整幅铺满。"""
        fit = self._fit_scale()
        old = self.view_scale
        # 缩放前指针下的画面位置，缩放后仍留在指针下
        if old > 0:
            fx = (x - self.origin_x) / old
            fy = (y - self.origin_y) / old
        else:
            fx = 0.0
            fy = 0.0
        new_scale = old * factor
        # 最小是铺满窗口，最大大约 16 倍
        if new_scale < fit:
            new_scale = fit
        if new_scale > fit * 16.0:
            new_scale = fit * 16.0
        self.view_scale = new_scale
        self.origin_x = x - fx * new_scale
        self.origin_y = y - fy * new_scale
        self._clamp_origin()
        return

    def _event_to_frame(self, x, y):
        """窗口坐标换回解码帧。点在画面外的黑边上时返回 None。"""
        point = None
        # 还没有有效缩放时不换算
        if self.view_scale > 0:
            fx = (x - self.origin_x) / self.view_scale
            fy = (y - self.origin_y) / self.view_scale
            if 0 <= fx < self.width and 0 <= fy < self.height:
                ox = min(self.width - 1, max(0, int(round(fx))))
                oy = min(self.height - 1, max(0, int(round(fy))))
                point = (ox, oy)
        return point

    def on_mouse(self, kind, x, y):
        """先拖一条边，再把光标移到邻角，单击确认平行四边形。右键删框。"""
        point = self._event_to_frame(x, y)
        # 点在画面外面时不开始画框
        if point is not None:
            ox, oy = point
            self.cursor = (ox, oy)
            self._on_mouse_point(kind, ox, oy)
        return

    def _handle_limit(self):
        """把手在解码帧上的命中半径，大约 10 个显示像素。"""
        limit = 8.0
        # 画面放大后，同样的屏幕距离对应更少的原图像素
        if self.view_scale > 0:
            limit = 10.0 / self.view_scale
        return limit

    def _pick_edit(self, ox, oy):
        """选中框上的操作。先角度把手，再角点，最后是框内部。"""
        mode = None
        corner = -1
        box = None
        if self.selected is not None and 0 <= self.selected < len(self.boxes):
            box = self.boxes[self.selected]
        if box is not None:
            limit = self._handle_limit()
            handle = _rotate_handle(box, self.view_scale)
            # 点在角度把手上
            if handle is not None and _near((ox, oy), handle, limit):
                mode = "rotate"
            else:
                index = 0
                while index < 4 and mode is None:
                    # 点在某个角上，用来改大小
                    if _near((ox, oy), box[index], limit):
                        mode = "corner"
                        corner = index
                    index += 1
                # 点在框内，用来拖动位置
                if mode is None and _inside_quad(box, ox, oy):
                    mode = "move"
        return mode, corner

    def _begin_edit(self, mode, corner, ox, oy):
        """记住拖动开始时的框，后续移动都相对这一份计算。"""
        import math
        self.edit = mode
        self.edit_index = corner
        self.grab = (ox, oy)
        self.origin = self.boxes[self.selected]
        self.angle0 = 0.0
        # 旋转用按下时的角度做基准
        if mode == "rotate":
            cx, cy = _center(self.origin)
            self.angle0 = math.atan2(oy - cy, ox - cx)
        return

    def _on_mouse_point(self, kind, ox, oy):
        """光标已经换算到解码帧上的鼠标动作。"""
        # 边已经定了，这一下是确认新框
        if kind == "down" and self.edge is not None:
            quad = _quad(self.edge, (ox, oy))
            self.edge = None
            if quad is not None:
                self.boxes.append(quad)
                self.selected = len(self.boxes) - 1
                self.dirty = True
        elif kind == "down":
            mode, corner = self._pick_edit(ox, oy)
            # 点在已选框的把手或内部，开始改这个框
            if mode is not None:
                self._begin_edit(mode, corner, ox, oy)
            else:
                hit = _hit_box(self.boxes, ox, oy)
                # 点在别的框上就改选中它，并可以马上拖动
                if hit >= 0:
                    self.selected = hit
                    self._begin_edit("move", -1, ox, oy)
                else:
                    self.selected = None
                    self.drag = ((ox, oy), (ox, oy))
        elif kind == "move" and self.edit == "move" and self.origin is not None:
            self.boxes[self.selected] = _translate(
                self.origin, ox - self.grab[0], oy - self.grab[1])
            self.dirty = True
        elif kind == "move" and self.edit == "corner" and self.origin is not None:
            self.boxes[self.selected] = _set_corner(self.origin, self.edit_index, ox, oy)
            self.dirty = True
        elif kind == "move" and self.edit == "rotate" and self.origin is not None:
            import math
            cx, cy = _center(self.origin)
            delta = math.atan2(oy - cy, ox - cx) - self.angle0
            self.boxes[self.selected] = _rotate(self.origin, (cx, cy), delta)
            self.dirty = True
        elif kind == "move" and self.drag is not None:
            self.drag = (self.drag[0], (ox, oy))
        elif kind == "up" and self.edit is not None:
            self.edit = None
            self.origin = None
        elif kind == "up" and self.drag is not None:
            start, end = self.drag
            self.drag = None
            dx = end[0] - start[0]
            dy = end[1] - start[1]
            # 边够长才进入定邻角
            if (dx * dx + dy * dy) ** 0.5 >= _MIN_BOX:
                self.edge = (start, end)
        elif kind == "right":
            # 正在定邻角时取消，否则删掉光标下的框
            if self.edge is not None:
                self.edge = None
            else:
                hit = _hit_box(self.boxes, ox, oy)
                if hit >= 0:
                    del self.boxes[hit]
                    self.dirty = True
                    # 删掉的就是选中框，或选中框的下标因此前移
                    if self.selected == hit:
                        self.selected = None
                    elif self.selected is not None and self.selected > hit:
                        self.selected -= 1
        return

    def _read(self):
        """读当前帧号。失败时 frame 为 None。"""
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, self.index)
        ok, frame = self.cap.read()
        self.frame = frame if ok else None
        return ok

    def _remember(self):
        """把当前帧写进结果。没有框时记成负样本。"""
        self.frames[self.index] = list(self.boxes)
        self.dirty = False
        save_frames(self.out_path, self.video_path, self.width, self.height, self.frames)
        return

    def _goto(self, index):
        """换到某一帧，并带上已经标过的框。缩放恢复成铺满当前窗口。"""
        self.index = index
        self.boxes = list(self.frames.get(self.index, []))
        self.dirty = False
        self.drag = None
        self.edge = None
        self.cursor = None
        self.selected = None
        self.edit = None
        self.origin = None
        # 切帧不保留上一帧的放大和平移
        self._reset_view()
        self._read()
        return

    def _lines(self):
        """右侧提示。不叠在视频画面上。"""
        kind = "负样本" if len(self.boxes) == 0 else "%d 个框" % len(self.boxes)
        recorded = "已记录" if self.index in self.frames and not self.dirty else "未记录"
        step = self._skip_count()
        lines = [
            "帧 %d / %d" % (self.index, max(self.total - 1, 0)),
            "本帧 %s" % kind,
            recorded,
            "",
            "空白处拖一条边，再移到邻角单击，画出平行四边形",
            "点中框后：拖内部移动，拖角改大小，拖圆点改角度",
            "右键删除",
            "N 记下并前进 %d 帧（无框=负样本）" % step,
            "P 后退 %d 帧" % step,
            "U 撤销   C 清空",
            "J 向后跳 %d 帧且不记录" % (step * 3),
            "滚轮以指针为中心缩放   中键拖动平移",
            "F11 全屏   Q 保存退出",
        ]
        return lines

    def _refresh_help(self):
        """把提示写到右侧。界面还没建好时不做。"""
        # 窗口创建前没有标签可更新
        if self.help_var is not None:
            self.help_var.set("\n".join(self._lines()))
        return

    def _show(self):
        """按画面区域的大小缩放当前帧。没有读到帧时不画。"""
        alive = self.root is not None
        # 已经关掉的窗口不再刷新
        if alive:
            try:
                alive = bool(self.root.winfo_exists())
            except Exception:
                alive = False
        # 解码失败或界面未建好就保持上一幅
        if alive and self.frame is not None and self.video_label is not None:
            view = _paint(
                self.frame, self.boxes, self.drag, self.edge, self.cursor,
                self.view_scale, self.origin_x, self.origin_y,
                self.area_w, self.area_h, self.selected)
            from PIL import Image, ImageTk
            rgb = cv2.cvtColor(view, cv2.COLOR_BGR2RGB)
            self.photo = ImageTk.PhotoImage(Image.fromarray(rgb))
            self.video_label.configure(image=self.photo)
            self.img_dw = view.shape[1]
            self.img_dh = view.shape[0]
            self._refresh_help()
        return

    def _on_next(self):
        """确认当前帧并按设置的帧数前进。已经到结尾时只保存。"""
        step = self._skip_count()
        self._remember()
        nxt = self.index + step
        # 后面还有帧才前进，中间的帧不写入
        if nxt < self.total:
            self._goto(nxt)
        return

    def _on_prev(self):
        """按设置的帧数后退。当前帧改过但还没按 N，先记下再离开。"""
        step = self._skip_count()
        # 改过的框不能因为按了上一帧就丢掉
        if self.dirty:
            self._remember()
        nxt = self.index - step
        if nxt >= 0:
            self._goto(nxt)
        return

    def _on_jump(self):
        """向后跳过三倍步长，跳过的帧不写入结果。"""
        step = self._skip_count()
        # 当前帧如果已经画了框，跳走之前先记下
        if self.dirty:
            self._remember()
        nxt = self.index + step * 3
        # 不超过最后一帧
        if nxt >= self.total:
            nxt = self.total - 1
        if nxt != self.index:
            self._goto(nxt)
        return

    def _on_undo(self):
        """还没确认的边先取消，否则撤销最后一个框。"""
        if self.edge is not None:
            self.edge = None
        elif self.boxes:
            self.boxes.pop()
            self.selected = None
            self.dirty = True
        return

    def _on_clear(self):
        """清空本帧的框。还要再按 N 才会记成负样本。"""
        self.boxes = []
        self.edge = None
        self.selected = None
        self.edit = None
        self.dirty = True
        return

    def _toggle_fullscreen(self):
        """全屏时左侧画面区变大，画面跟着放大。窗口仍然不能拖边缩放。"""
        self.fullscreen = not self.fullscreen
        self.root.attributes("-fullscreen", self.fullscreen)
        # 退出全屏回到打开时的固定尺寸
        if self.fullscreen:
            self.full_btn.configure(text="退出全屏")
        else:
            self.full_btn.configure(text="全屏")
            self.root.resizable(False, False)
            self.root.geometry("%dx%d" % (self.base_w, self.base_h))
        self.root.after(80, self._sync_area)
        return

    def _sync_area(self):
        """读取左侧区域的实际宽高，再按这个尺寸重画画面。"""
        width = self.video_box.winfo_width()
        height = self.video_box.winfo_height()
        # 窗口还没映射出来时宽高是 1，先不改
        if width > 1 and height > 1:
            self.area_w = width
            self.area_h = height
            # 窗口大小变了，缩放和平移清掉，整幅重新铺满
            self._reset_view()
            self._show()
        return

    def _on_box_configure(self, event):
        """全屏或退出全屏后，画面区域变了就重画。"""
        # 尺寸没变时不重画，避免和 _show 来回触发
        if event.width > 1 and event.height > 1 and (event.width != self.area_w or event.height != self.area_h):
            self.area_w = event.width
            self.area_h = event.height
            # 全屏或退出全屏会改区域大小，这时重置缩放
            self._reset_view()
            self._show()
        return

    def _on_key(self, event):
        """按键。正在输入跳过帧数时，字母留给输入框。"""
        focused = self.root.focus_get()
        typing = focused == self.skip_entry and event.keysym not in ("Return", "Escape", "F11")
        handled = False
        # 输入框里打数字时不触发 N、P 这些快捷键
        if not typing:
            key = event.keysym.lower()
            if key in ("n", "space"):
                self._on_next()
                handled = True
            elif key == "p":
                self._on_prev()
                handled = True
            elif key == "u":
                self._on_undo()
                handled = True
            elif key == "c":
                self._on_clear()
                handled = True
            elif key == "j":
                self._on_jump()
                handled = True
            elif key == "q":
                self._on_quit()
                handled = True
            elif key == "f11":
                self._toggle_fullscreen()
                handled = True
            elif key == "return" and focused == self.skip_entry:
                self._confirm_skip()
                handled = True
            elif key == "escape":
                # 全屏时 Esc 只退出全屏，不关闭标注
                if self.fullscreen:
                    self._toggle_fullscreen()
                else:
                    self._on_quit()
                handled = True
            if handled:
                self._show()
        result = "break" if handled else None
        return result

    def _on_quit(self):
        """记下当前帧并关掉窗口。"""
        self._remember()
        self.close()
        self.root.destroy()
        return

    def _build(self):
        """左侧画面，右侧跳过帧数和提示。普通窗口不能拖边改变大小。"""
        import tkinter as tk
        root = tk.Tk()
        self.root = root
        root.title("车牌标注")
        root.resizable(False, False)
        root.configure(bg="#1e1e1e")
        self.base_w = self.area_w + self.panel_w
        self.base_h = self.area_h
        root.geometry("%dx%d" % (self.base_w, self.base_h))
        ui_font = ("Microsoft YaHei", 12)
        self.video_box = tk.Frame(root, width=self.area_w, height=self.area_h, bg="black")
        self.video_box.grid(row=0, column=0, sticky="nsew")
        self.video_box.grid_propagate(False)
        self.video_label = tk.Label(self.video_box, bg="black", bd=0)
        self.video_label.place(x=0, y=0)
        side = tk.Frame(root, width=self.panel_w, bg="#2b2b2b")
        side.grid(row=0, column=1, sticky="ns")
        side.grid_propagate(False)
        root.grid_rowconfigure(0, weight=1)
        root.grid_columnconfigure(0, weight=1)
        tk.Label(side, text="跳过帧数", fg="white", bg="#2b2b2b", font=ui_font).pack(
            anchor="w", padx=16, pady=(20, 6))
        self.skip_var = tk.StringVar(value=str(self.step))
        self.skip_entry = tk.Entry(side, textvariable=self.skip_var, font=ui_font, width=10)
        self.skip_entry.pack(anchor="w", padx=16)
        tk.Button(
            side, text="确认", command=self._confirm_skip, font=ui_font,
        ).pack(anchor="w", padx=16, pady=(8, 0))
        self.help_var = tk.StringVar()
        self.help_label = tk.Label(
            side, textvariable=self.help_var, justify="left", anchor="nw",
            fg="#f0f0f0", bg="#2b2b2b", font=ui_font, wraplength=self.panel_w - 32,
        )
        self.help_label.pack(anchor="nw", fill="both", expand=True, padx=16, pady=16)
        self.full_btn = tk.Button(
            side, text="全屏", command=self._toggle_fullscreen, font=ui_font)
        self.full_btn.pack(anchor="w", padx=16, pady=(0, 20))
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
        root.bind_all("<Key>", self._on_key)
        self.video_label.configure(takefocus=1)
        self.video_box.focus_set()
        root.protocol("WM_DELETE_WINDOW", self._on_quit)
        return

    def _on_wheel(self, event):
        """滚轮向上放大，向下缩小，指针下的画面位置保持不动。"""
        factor = 1.2
        # Windows 上 delta 为负表示向下滚
        if event.delta < 0:
            factor = 1.0 / 1.2
        self._zoom_at(event.x, event.y, factor)
        self._show()
        return "break"

    def _on_pan_down(self, event):
        """中键按下，开始平移。"""
        self.panning = True
        self.pan_last = (event.x, event.y)
        return

    def _on_pan_move(self, event):
        """中键拖动时移动画面。"""
        # 没按下中键的移动不平移
        if self.panning and self.pan_last is not None:
            self.origin_x += event.x - self.pan_last[0]
            self.origin_y += event.y - self.pan_last[1]
            self.pan_last = (event.x, event.y)
            self._clamp_origin()
            self._show()
        return

    def _on_pan_up(self, event):
        """松开中键，结束平移。"""
        self.panning = False
        self.pan_last = None
        return

    def _mouse(self, kind, event):
        """标签上的鼠标事件。画完刷新画面。"""
        self.on_mouse(kind, event.x, event.y)
        self._show()
        return

    def run(self):
        """打开窗口，直到退出或视频打不开。返回写出的 json 路径。"""
        path = self.out_path
        # 视频打不开就直接结束，不建空结果
        if not self.cap.isOpened() or not self._read():
            self.close()
            path = ""
        else:
            os.makedirs(_OUT_DIR, exist_ok=True)
            self._build()
            self._show()
            self.root.mainloop()
        return path


def _clip01(value):
    """归一化坐标限制在 0 到 1。"""
    result = value
    if result < 0.0:
        result = 0.0
    if result > 1.0:
        result = 1.0
    return result


def order_corners(quad):
    """把四个角排成左上、右上、右下、左下。按图像坐标，不按拖动顺序。"""
    points = [(float(x), float(y)) for x, y in quad]
    by_y = sorted(points, key=lambda point: (point[1], point[0]))
    top = sorted(by_y[:2], key=lambda point: point[0])
    bottom = sorted(by_y[2:], key=lambda point: point[0])
    ordered = (top[0], top[1], bottom[1], bottom[0])
    return ordered


def label_lines(width, height, boxes):
    """一帧的标签文本。每行 13 列，类别固定为单层牌 0。没有框时返回空列表。"""
    lines = []
    # 宽高无效时无法归一化
    if width > 0 and height > 0:
        for quad in boxes:
            xs = [point[0] for point in quad]
            ys = [point[1] for point in quad]
            x1 = min(xs)
            x2 = max(xs)
            y1 = min(ys)
            y2 = max(ys)
            box_w = (x2 - x1) / float(width)
            box_h = (y2 - y1) / float(height)
            # 没有面积的框不写入
            if box_w > 0.0 and box_h > 0.0:
                numbers = [
                    _clip01(((x1 + x2) / 2.0) / float(width)),
                    _clip01(((y1 + y2) / 2.0) / float(height)),
                    _clip01(box_w),
                    _clip01(box_h),
                ]
                for px, py in order_corners(quad):
                    numbers.append(_clip01(px / float(width)))
                    numbers.append(_clip01(py / float(height)))
                parts = ["0"]
                for number in numbers:
                    parts.append("%.6f" % number)
                lines.append(" ".join(parts))
    return lines


def load_scale_widths(path=None):
    """读出要生成的宽度。文件没有或损坏时默认全部生成。"""
    chosen = list(SCALE_WIDTHS)
    file_path = _WIDTH_FILE if path is None else path
    if os.path.isfile(file_path):
        try:
            with open(file_path, "r", encoding="utf-8") as handle:
                raw = json.load(handle).get("widths", [])
            picked = []
            for item in raw:
                width = int(item)
                if width in SCALE_WIDTHS and width not in picked:
                    picked.append(width)
            chosen = picked
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            chosen = list(SCALE_WIDTHS)
    return chosen


def save_scale_widths(widths, path=None):
    """记下当前勾选的宽度，下次打开采集窗口仍用这份。"""
    file_path = _WIDTH_FILE if path is None else path
    picked = []
    for width in SCALE_WIDTHS:
        if int(width) in set(int(item) for item in widths):
            picked.append(int(width))
    with open(file_path, "w", encoding="utf-8", newline="\n") as handle:
        json.dump({"widths": picked}, handle, ensure_ascii=False)
    return picked


def resize_to_width(image, target_w):
    """缩到指定宽度，高度按整数截断。不放大。原图不比目标宽时返回 None。"""
    resized = None
    height, width = image.shape[:2]
    if width > target_w and width > 0:
        target_h = max(1, int(height * target_w / float(width)))
        resized = cv2.resize(image, (target_w, target_h), interpolation=cv2.INTER_AREA)
    return resized


def _variant_stems(file_stem):
    """原图文件名，以及每一档缩小图的文件名。"""
    stems = [file_stem]
    for width in SCALE_WIDTHS:
        stems.append("%s_w%d" % (file_stem, width))
    return stems


def _remove_named(root, split, file_stem):
    """删掉某个数据集里这一帧的原图和全部缩小图。文件不存在时跳过。"""
    for stem in _variant_stems(file_stem):
        image_path = os.path.join(root, "images", split, stem + ".jpg")
        label_path = os.path.join(root, "labels", split, stem + ".txt")
        if os.path.isfile(image_path):
            os.remove(image_path)
        if os.path.isfile(label_path):
            os.remove(label_path)
    return


def _remove_split_files(split, file_stem, dataset_root=None):
    """删掉某一划分里这一帧的图片和标签。文件不存在时跳过。"""
    root = _DATASET if dataset_root is None else dataset_root
    _remove_named(root, split, file_stem)
    return


def _write_jpg(path, image):
    """写出 jpg。中文路径不用 cv2.imwrite。"""
    ok, encoded = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    if ok:
        encoded.tofile(path)
    return ok


def _write_text(path, text):
    """写出标签。空字符串表示这一帧没有牌。"""
    with open(path, "w", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
    return


def _sync_training(split, file_stem, frame, text, widths, train_root=None):
    """把原图和勾选过的缩小图写进训练目录。没勾的宽度删掉。"""
    root = _TRAIN if train_root is None else train_root
    other = "val" if split == "train" else "train"
    _remove_named(root, other, file_stem)
    image_dir = os.path.join(root, "images", split)
    label_dir = os.path.join(root, "labels", split)
    os.makedirs(image_dir, exist_ok=True)
    os.makedirs(label_dir, exist_ok=True)
    _write_jpg(os.path.join(image_dir, file_stem + ".jpg"), frame)
    _write_text(os.path.join(label_dir, file_stem + ".txt"), text)
    selected = set(int(item) for item in widths)
    for width in SCALE_WIDTHS:
        stem = "%s_w%d" % (file_stem, width)
        image_path = os.path.join(image_dir, stem + ".jpg")
        label_path = os.path.join(label_dir, stem + ".txt")
        resized = None
        if width in selected:
            resized = resize_to_width(frame, width)
        if resized is None:
            if os.path.isfile(image_path):
                os.remove(image_path)
            if os.path.isfile(label_path):
                os.remove(label_path)
        else:
            _write_jpg(image_path, resized)
            _write_text(label_path, text)
    return


def export_frame(split, file_stem, frame, boxes, widths=None, dataset_root=None, train_root=None):
    """写出 jpg 和 txt，并按勾选宽度写入训练目录。另一划分里的同名文件删掉。"""
    written = ""
    # 没有画面或划分名不对时不落盘
    if frame is not None and split in ("train", "val") and file_stem:
        dataset = _DATASET if dataset_root is None else dataset_root
        other = "val" if split == "train" else "train"
        _remove_split_files(other, file_stem, dataset)
        image_dir = os.path.join(dataset, "images", split)
        label_dir = os.path.join(dataset, "labels", split)
        os.makedirs(image_dir, exist_ok=True)
        os.makedirs(label_dir, exist_ok=True)
        image_path = os.path.join(image_dir, file_stem + ".jpg")
        label_path = os.path.join(label_dir, file_stem + ".txt")
        ok, encoded = cv2.imencode(".jpg", frame)
        # 中文路径下 imwrite 会失败，改用内存编码再写文件
        if ok:
            encoded.tofile(image_path)
            height, width = frame.shape[:2]
            text = "\n".join(label_lines(width, height, boxes))
            if text:
                text += "\n"
            _write_text(label_path, text)
            chosen = load_scale_widths() if widths is None else list(widths)
            _sync_training(split, file_stem, frame, text, chosen, train_root)
            written = image_path
    return written


class DatasetAnnotator(PlateAnnotator):
    """在标注窗口上增加训练集 / 验证集，并在确认时导出图片和标签。"""

    def __init__(self, video_path):
        PlateAnnotator.__init__(self, video_path)
        self.out_path = result_path(self.video_path)
        self.frames = load_frames(self.out_path)
        self.index = 0
        # 已有记录时从最后一帧之后的下一个抽帧点接着标
        if self.frames and self.total > 0:
            step = self.step
            last = ((self.total - 1) // step) * step
            nxt = ((max(self.frames) + step) // step) * step
            if nxt < 0:
                nxt = 0
            if nxt > last:
                nxt = last
            self.index = nxt
        self.boxes = list(self.frames.get(self.index, []))
        self.split = "train"
        self.split = self._saved_split(self.index)
        self.split_var = None
        self.scale_widths = set(load_scale_widths())
        self.width_btns = {}
        self._read()

    def _file_stem(self, index):
        """json 文件名加帧号，避免两段同名视频写到同一个图片。"""
        base = os.path.splitext(os.path.basename(self.out_path))[0]
        return "%s_%06d" % (base, int(index))

    def _saved_split(self, index):
        """这一帧已经导出过时，沿用它所在的划分。都没有时保持当前选择。"""
        stem = self._file_stem(index)
        split = self.split
        val_path = os.path.join(_DATASET, "images", "val", stem + ".jpg")
        train_path = os.path.join(_DATASET, "images", "train", stem + ".jpg")
        if os.path.isfile(val_path):
            split = "val"
        elif os.path.isfile(train_path):
            split = "train"
        return split

    def _current_split(self):
        """读取右侧选择。界面还没建好时用上次的划分。"""
        split = self.split
        if self.split_var is not None and self.split_var.get() in ("train", "val"):
            split = self.split_var.get()
            self.split = split
        return split

    def _remember(self):
        """先写 json，再按当前划分导出这一帧。"""
        PlateAnnotator._remember(self)
        export_frame(
            self._current_split(), self._file_stem(self.index), self.frame, self.boxes,
            self.scale_widths)
        return

    def _goto(self, index):
        """换帧后，已导出的帧回到它原来的划分。"""
        PlateAnnotator._goto(self, index)
        self.split = self._saved_split(self.index)
        if self.split_var is not None:
            self.split_var.set(self.split)
        self._paint_split()
        return

    def _choose_split(self, value):
        """点训练集或验证集。当前这一帧还没按 N 时，选择会保持到确认。"""
        self.split = value
        if self.split_var is not None:
            self.split_var.set(value)
        self._paint_split()
        if self.video_label is not None:
            self.video_label.focus_set()
        return

    def _paint_split(self):
        """高亮当前划分。按钮还没建好时跳过。"""
        chosen = self.split
        if self.split_var is not None and self.split_var.get() in ("train", "val"):
            chosen = self.split_var.get()
        buttons = (
            ("train", getattr(self, "btn_split_train", None)),
            ("val", getattr(self, "btn_split_val", None)),
        )
        for value, button in buttons:
            if button is None:
                continue
            # 选中的用蓝色，另一个保持深灰，避免系统单选框在深色底上分不清
            if value == chosen:
                button.configure(
                    bg="#2f6fed", fg="#ffffff",
                    activebackground="#2f6fed", activeforeground="#ffffff")
            else:
                button.configure(
                    bg="#3a3a3a", fg="#dddddd",
                    activebackground="#4a4a4a", activeforeground="#ffffff")
        return

    def _lines(self):
        """提示后面补上类别和保存位置。"""
        lines = PlateAnnotator._lines(self)
        lines.append("车牌都记为单层。保存位置见右侧")
        lines.append("分辨率可多选。确认时另存缩小图，不放大")
        return lines

    def _build(self):
        """在全屏按钮上方加入训练集 / 验证集。"""
        import tkinter as tk
        PlateAnnotator._build(self)
        self.root.title("车牌数据获取")
        parent = self.full_btn.master
        ui_font = ("Microsoft YaHei", 12)
        self.split_var = tk.StringVar(value=self.split)
        # 插到说明文字前面。说明会占满剩余高度，贴在最底下时点不到
        before = self.help_label
        tk.Label(parent, text="保存到", fg="white", bg="#2b2b2b", font=ui_font).pack(
            anchor="w", padx=16, pady=(16, 6), before=before)
        self.btn_split_train = tk.Button(
            parent, text="训练集", command=lambda: self._choose_split("train"),
            font=ui_font, relief="flat", bd=0, padx=12, pady=4)
        self.btn_split_train.pack(anchor="w", padx=16, before=before)
        self.btn_split_val = tk.Button(
            parent, text="验证集", command=lambda: self._choose_split("val"),
            font=ui_font, relief="flat", bd=0, padx=12, pady=4)
        self.btn_split_val.pack(anchor="w", padx=16, pady=(6, 0), before=before)
        self._paint_split()
        self._pack_scale_choices(parent, before)
        return

    def _pack_scale_choices(self, parent, before=None):
        """在父控件上放分辨率开关。before 给出时插到该控件前面。"""
        import tkinter as tk
        ui_font = ("Microsoft YaHei", 12)
        pack = {"anchor": "w", "padx": 16}
        if before is not None:
            pack["before"] = before
        tk.Label(parent, text="分辨率", fg="white", bg="#2b2b2b", font=ui_font).pack(
            pady=(16, 6), **pack)
        box = tk.Frame(parent, bg="#2b2b2b")
        box.pack(pady=(0, 0), **pack)
        self.width_btns = {}
        for index, width in enumerate(SCALE_WIDTHS):
            button = tk.Button(
                box, text=str(width), command=lambda value=width: self._toggle_width(value),
                font=ui_font, relief="flat", bd=0, padx=8, pady=2, width=5)
            button.grid(row=index // 3, column=index % 3, padx=4, pady=4, sticky="w")
            self.width_btns[width] = button
        self._paint_widths()
        return

    def _toggle_width(self, width):
        """点某一档宽度。可以同时打开多档。"""
        if width in self.scale_widths:
            self.scale_widths.discard(width)
        else:
            self.scale_widths.add(width)
        save_scale_widths(self.scale_widths)
        self._paint_widths()
        if self.video_label is not None:
            self.video_label.focus_set()
        return

    def _paint_widths(self):
        """高亮当前勾选的宽度。按钮还没建好时跳过。"""
        for width, button in self.width_btns.items():
            if width in self.scale_widths:
                button.configure(
                    bg="#2f6fed", fg="#ffffff",
                    activebackground="#2f6fed", activeforeground="#ffffff")
            else:
                button.configure(
                    bg="#3a3a3a", fg="#dddddd",
                    activebackground="#4a4a4a", activeforeground="#ffffff")
        return

    def run(self):
        """打开窗口。视频打不开时不建空结果。"""
        path = self.out_path
        if not self.cap.isOpened() or not self._read():
            self.close()
            path = ""
        else:
            os.makedirs(_OUT_DIR, exist_ok=True)
            self._build()
            self._show()
            self.root.mainloop()
        return path


def _val_indexes(frames, val_every):
    """正样本和负样本各自按顺序每 val_every 帧抽一帧进验证集。"""
    positive = []
    negative = []
    for index in sorted(frames):
        if frames[index]:
            positive.append(index)
        else:
            negative.append(index)
    chosen = set()
    step = val_every if val_every > 1 else 1
    for group in (positive, negative):
        for index in group[::step]:
            chosen.add(index)
    return chosen


def convert_annotations(json_path, val_every=10):
    """把已有标注 json 按视频帧号导出成图片和 13 列标签。"""
    counts = {"train": 0, "val": 0, "pos_train": 0, "pos_val": 0, "miss": 0}
    with open(json_path, "r", encoding="utf-8") as handle:
        video_path = json.load(handle).get("video", "")
    frames = load_frames(json_path)
    # 视频不在或没有帧时无法抽出画面
    if frames and os.path.isfile(video_path):
        base = os.path.splitext(os.path.basename(json_path))[0]
        holdout = _val_indexes(frames, val_every)
        cap = cv2.VideoCapture(video_path)
        cursor = 0
        for index in sorted(frames):
            frame = None
            # 中间没标注的帧只解码跳过，不写文件
            while cursor < index:
                ok, _skipped = cap.read()
                if not ok:
                    break
                cursor += 1
            if cursor == index:
                ok, frame = cap.read()
                if ok:
                    cursor += 1
            split = "val" if index in holdout else "train"
            written = export_frame(split, "%s_%06d" % (base, index), frame, frames[index])
            # 这一帧读不到就不计入训练样本
            if written:
                counts[split] += 1
                if frames[index]:
                    counts["pos_" + split] += 1
            else:
                counts["miss"] += 1
        cap.release()
    else:
        counts["miss"] = len(frames)
    return counts


def _pick_video(argv):
    """命令行给了路径就用它，否则弹出文件选择。取消时返回空字符串。"""
    path = ""
    if len(argv) > 1:
        path = argv[1]
    else:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        path = filedialog.askopenfilename(
            title="选择要标注的视频",
            filetypes=[("视频", "*.mp4 *.avi *.mkv *.mov"), ("全部", "*.*")])
        root.destroy()
    return path


def main():
    """选择视频并开始获取数据。--convert 把已有 json 转成训练集。"""
    if len(sys.argv) > 2 and sys.argv[1] == "--convert":
        counts = convert_annotations(sys.argv[2])
        print(
            "训练 %d 帧（有牌 %d），验证 %d 帧（有牌 %d），未写出 %d" % (
                counts["train"], counts["pos_train"],
                counts["val"], counts["pos_val"], counts["miss"]))
    else:
        path = _pick_video(sys.argv)
        written = ""
        if path and os.path.isfile(path):
            written = DatasetAnnotator(path).run()
        if written:
            print(written)
    return


if __name__ == "__main__":
    main()
