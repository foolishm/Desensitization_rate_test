# -*- coding: utf-8 -*-
"""获取车牌训练数据。

画框、确认和抽帧都在这里。每次确认同时写两份结果：
本目录「标注结果」里的 json，以及 dataset 下的图片和 13 列标签。
右侧勾选的分辨率会写入 plate_score_net/train_data，只缩小不放大，原图不写入训练目录。
新确认的帧用 own 编号，和训练集里自己采集的图片同一套名字。同一帧再次确认不另起编号。
框一律记为单层牌。没有框的帧是负样本，图片仍保存，标签文件为空。
启动后有采集、数据集、训练和检测四个页。数据集页可以改框、换划分、删除。
训练页和检测页调用本目录里的 plate_score_net。检测会覆盖已有标签。
"""

import json
import os
import subprocess
import sys
import threading

import cv2
import numpy as np


_ROOT = os.path.dirname(os.path.abspath(__file__))
_OUT_DIR = os.path.join(_ROOT, "标注结果")
_DATASET = os.path.join(_ROOT, "dataset")
_TRAIN = os.path.join(_ROOT, "plate_score_net", "train_data")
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
    """只移动被拖的那个角，其余三个角保持原位。"""
    corners = []
    point_index = 0
    for px, py in quad:
        # 被拖的角跟到光标
        if point_index == index:
            corners.append((int(round(x)), int(round(y))))
        else:
            corners.append((int(round(px)), int(round(py))))
        point_index += 1
    return tuple(corners)


def _nearest_edge(quad, x, y, limit):
    """光标靠近哪一条边。返回起点角的下标，都不近时为 -1。"""
    found = -1
    best = limit * limit
    count = len(quad)
    index = 0
    while index < count:
        x1, y1 = quad[index]
        x2, y2 = quad[(index + 1) % count]
        dx = float(x2 - x1)
        dy = float(y2 - y1)
        length2 = dx * dx + dy * dy
        # 边缩成一个点时，距离就是到这个点
        if length2 <= 0.0:
            px = float(x1)
            py = float(y1)
        else:
            t = ((x - x1) * dx + (y - y1) * dy) / length2
            # 投影落到线段外时收到端点，避免抓到延长线
            if t < 0.0:
                t = 0.0
            elif t > 1.0:
                t = 1.0
            px = x1 + t * dx
            py = y1 + t * dy
        ex = x - px
        ey = y - py
        dist2 = ex * ex + ey * ey
        # 多条边都够近时取更近的一条
        if dist2 <= best:
            best = dist2
            found = index
        index += 1
    return found


def _move_edge(quad, index, dx, dy):
    """平移一条边。这条边的两个角一起动，另外两个角不动。"""
    first = index % 4
    second = (index + 1) % 4
    corners = []
    point_index = 0
    for px, py in quad:
        # 被拖的边跟着手移动
        if point_index == first or point_index == second:
            corners.append((int(round(px + dx)), int(round(py + dy))))
        else:
            corners.append((int(round(px)), int(round(py))))
        point_index += 1
    return tuple(corners)


def _drag_cursor(mode, quad, index):
    """角点用斜向箭头，边用横竖箭头。没有拖动目标时是普通箭头。"""
    cursor = "arrow"
    # 角可以朝任意方向拉，用两条对角箭头
    if mode == "corner":
        cursor = "size_nw_se"
        if quad is not None and 0 <= index < len(quad):
            cx, cy = _center(quad)
            dx = quad[index][0] - cx
            dy = quad[index][1] - cy
            if dx * dy < 0.0:
                cursor = "size_ne_sw"
    elif mode == "edge":
        cursor = "size_ns"
        # 边更平就上下拖，更陡就左右拖
        if quad is not None and 0 <= index < len(quad):
            x1, y1 = quad[index]
            x2, y2 = quad[(index + 1) % len(quad)]
            if abs(x2 - x1) < abs(y2 - y1):
                cursor = "size_we"
    elif mode == "move":
        cursor = "fleur"
    elif mode == "rotate":
        cursor = "exchange"
    return cursor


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


def load_stems(path):
    """读出每一帧已经分配的图片名。旧结果没有 name 时为空。"""
    stems = {}
    if os.path.isfile(path):
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        for item in data.get("frames") or []:
            name = item.get("name") or ""
            # 没有 name 的是改名之前的结果，不在这里补编号
            if name:
                stems[int(item["index"])] = str(name)
    return stems


def _own_number(stem):
    """own00001 或 own00001_w640 里的编号。不是这套名字时是 0。"""
    number = 0
    mark = stem.rfind("_w")
    if mark >= 0 and stem[mark + 2:].isdigit():
        stem = stem[:mark]
    if stem.startswith("own") and stem[3:].isdigit():
        number = int(stem[3:])
    return number


def _next_own_stem(reserved):
    """下一个自己采集的编号。已有图片和本次还没落盘的编号都躲开。"""
    highest = 0
    for root in (_DATASET, _TRAIN):
        for split in ("train", "val"):
            folder = os.path.join(root, "images", split)
            if not os.path.isdir(folder):
                continue
            for name in os.listdir(folder):
                highest = max(highest, _own_number(os.path.splitext(name)[0]))
    for stem in reserved:
        highest = max(highest, _own_number(stem))
    number = highest + 1
    width = 5
    # 超过五位时继续加长，避免和 own99999 挤在一起
    if number > 99999:
        width = len(str(number))
    return "own%0*d" % (width, number)


def save_frames(path, video_path, width, height, frames, stems=None):
    """把已确认的帧写成 json。空框列表表示这一帧是负样本。"""
    items = []
    for index in sorted(frames):
        boxes = []
        for quad in frames[index]:
            corners = []
            for x, y in quad:
                corners.append([int(x), int(y)])
            boxes.append(corners)
        item = {"index": int(index), "boxes": boxes}
        # 记下 own 编号，下次打开同一帧仍写这张图
        if stems and stems.get(int(index)):
            item["name"] = stems[int(index)]
        items.append(item)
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
        self._pointer = None
        self.skip_var = None
        self.skip_entry = None
        self.help_var = None
        self.help_label = None
        self.full_btn = None
        self.photo = None
        self.side_panel = None
        self._embedded = False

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

    def _set_pointer(self, cursor):
        """只在样式变化时改鼠标，避免每次移动都重设。"""
        label = self.video_label
        if label is not None and self._pointer != cursor:
            label.configure(cursor=cursor)
            self._pointer = cursor
        return

    def _show_pointer(self, ox, oy):
        """按光标下面的把手切换鼠标。拖动过程中保持按下时的样式。"""
        mode = self.edit
        index = self.edit_index
        box = None
        if self.selected is not None and 0 <= self.selected < len(self.boxes):
            box = self.boxes[self.selected]
        # 没按住时看当前落在角、边、内部还是旋转点
        if mode is None and box is not None:
            mode, index = self._pick_edit(ox, oy)
        self._set_pointer(_drag_cursor(mode, box, index))
        return

    def on_mouse(self, kind, x, y):
        """先拖一条边，再把光标移到邻角，单击确认平行四边形。右键删框。"""
        point = self._event_to_frame(x, y)
        # 点在画面外面时不开始画框
        if point is not None:
            ox, oy = point
            self.cursor = (ox, oy)
            self._on_mouse_point(kind, ox, oy)
            self._show_pointer(ox, oy)
        else:
            self._set_pointer("arrow")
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
                    # 点在某个角上，用来改这一个角
                    if _near((ox, oy), box[index], limit):
                        mode = "corner"
                        corner = index
                    index += 1
                # 没点在角上时，靠近边就拖这条边
                if mode is None:
                    edge = _nearest_edge(box, ox, oy, limit)
                    if edge >= 0:
                        mode = "edge"
                        corner = edge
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
        elif kind == "move" and self.edit == "edge" and self.origin is not None:
            self.boxes[self.selected] = _move_edge(
                self.origin, self.edit_index, ox - self.grab[0], oy - self.grab[1])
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
        save_frames(
            self.out_path, self.video_path, self.width, self.height, self.frames,
            getattr(self, "stems", None))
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
            "点中框后：拖内部移动，拖一个角只动该角，拖一条边移动该边，拖圆点改角度",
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
        """记下当前帧。独立窗口再关掉，嵌在页里时不拆主窗口。"""
        self._remember()
        # 采集页嵌进来时，Q 只保存，不把整个工具关掉
        if not self._embedded:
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
        self._populate(root)
        root.bind_all("<Key>", self._on_key)
        root.protocol("WM_DELETE_WINDOW", self._on_quit)
        return

    def _populate(self, host):
        """把画面和右侧操作放进 host。不新建 Tk，也不绑全局按键。"""
        import tkinter as tk
        ui_font = ("Microsoft YaHei", 12)
        host.grid_rowconfigure(0, weight=1)
        host.grid_columnconfigure(0, weight=1)
        self.video_box = tk.Frame(host, bg="black")
        self.video_box.grid(row=0, column=0, sticky="nsew")
        self.video_label = tk.Label(self.video_box, bg="black", bd=0)
        self.video_label.place(x=0, y=0)
        side = tk.Frame(host, width=self.panel_w, bg="#2b2b2b")
        side.grid(row=0, column=1, sticky="ns")
        side.grid_propagate(False)
        self.side_panel = side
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
        self.video_label.configure(takefocus=1)
        self.video_box.focus_set()
        return

    def release_mount(self):
        """关掉视频，并拆掉嵌进来的控件。"""
        self.close()
        box = self.video_box
        side = self.side_panel
        # 还没嵌进页面时没有控件
        if box is not None:
            box.destroy()
            self.video_box = None
            self.video_label = None
        if side is not None:
            side.destroy()
            self.side_panel = None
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


def _label_text(width, height, boxes):
    """13 列标签文本。没有框时是空字符串。"""
    text = "\n".join(label_lines(width, height, boxes))
    if text:
        text += "\n"
    return text


def quads_from_label(path, width, height):
    """从 13 列标签读回像素角点。文件没有或宽高无效时为空。"""
    quads = []
    # 宽高无效时归一化坐标无法还原
    if os.path.isfile(path) and width > 0 and height > 0:
        with open(path, "r", encoding="utf-8") as handle:
            for line in handle:
                parts = line.split()
                # 类别 + 矩形 4 个数 + 8 个角点坐标
                if len(parts) < 13:
                    continue
                values = [float(item) for item in parts]
                corners = []
                index = 0
                while index < 4:
                    px = int(round(values[5 + index * 2] * width))
                    py = int(round(values[6 + index * 2] * height))
                    corners.append((px, py))
                    index += 1
                quads.append(tuple(corners))
    return quads


def _read_bgr(path):
    """读成 BGR。中文路径不用 cv2.imread。读失败时返回 None。"""
    data = np.fromfile(path, dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    return image


def _base_stem(stem):
    """去掉采集时加的 _w宽度。不是这几档宽度的名字保持原样。"""
    base = stem
    mark = stem.rfind("_w")
    # 只去掉 SCALE_WIDTHS 里的后缀，避免把普通文件名截断
    if mark >= 0 and stem[mark + 2:].isdigit():
        width = int(stem[mark + 2:])
        if width in SCALE_WIDTHS:
            base = stem[:mark]
    return base


def _sync_root_for(root):
    """打开的是采集数据集时，改动要同步到训练目录。别的目录返回 None。"""
    other = None
    opened = os.path.normcase(os.path.abspath(root))
    default = os.path.normcase(os.path.abspath(_DATASET))
    # 只有默认的采集数据集才同步到 train_data
    if opened == default:
        other = _TRAIN
    return other


def _list_images(root, split):
    """一个划分里的图片文件名。目录不存在时为空。"""
    folder = os.path.join(root, "images", split)
    names = []
    if os.path.isdir(folder):
        for name in sorted(os.listdir(folder)):
            ext = os.path.splitext(name)[1].lower()
            if ext in (".jpg", ".jpeg", ".png"):
                names.append(name)
    return names


def _related_names(filename, sync):
    """要一起改的文件名。同步时带上原图和每一档缩小图。"""
    names = [filename]
    # 别的目录只动当前这一张
    if sync:
        stem = os.path.splitext(filename)[0]
        base = _base_stem(stem)
        names = []
        for item in _variant_stems(base):
            names.append(item + ".jpg")
        if filename not in names:
            names.append(filename)
    return names


def _write_existing_labels(root, names, text):
    """给已经存在的图写同名标签。图不在的档位不新建。"""
    for split in ("train", "val"):
        for name in names:
            image = os.path.join(root, "images", split, name)
            # 这一档图不在这个划分里
            if not os.path.isfile(image):
                continue
            stem = os.path.splitext(name)[0]
            label_dir = os.path.join(root, "labels", split)
            os.makedirs(label_dir, exist_ok=True)
            _write_text(os.path.join(label_dir, stem + ".txt"), text)
    return


def _move_named(root, filename, src_split, dst_split, dst_root=None):
    """把一张图和它的标签从 src_split 移到 dst_split。不存在的跳过。"""
    target = root if dst_root is None else dst_root
    stem = os.path.splitext(filename)[0]
    pairs = (
        (os.path.join(root, "images", src_split, filename),
         os.path.join(target, "images", dst_split, filename)),
        (os.path.join(root, "labels", src_split, stem + ".txt"),
         os.path.join(target, "labels", dst_split, stem + ".txt")),
    )
    for src, dst in pairs:
        # 这一份不在源划分里
        if not os.path.isfile(src):
            continue
        # 源和目标是同一个文件时不用搬
        if os.path.normcase(os.path.abspath(src)) == os.path.normcase(os.path.abspath(dst)):
            continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        # 目标里已有同名时先去掉，避免替换失败
        if os.path.isfile(dst):
            os.remove(dst)
        os.replace(src, dst)
    return


def _delete_named(root, filename):
    """删掉两个划分里的这张图和标签。"""
    stem = os.path.splitext(filename)[0]
    for split in ("train", "val"):
        image = os.path.join(root, "images", split, filename)
        label = os.path.join(root, "labels", split, stem + ".txt")
        if os.path.isfile(image):
            os.remove(image)
        if os.path.isfile(label):
            os.remove(label)
    return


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


def scale_height(width):
    """16:9 下这一档宽度对应的高度。按钮显示高度，缩放和文件名仍按宽度。"""
    return max(1, int(int(width) * 9 / 16))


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
    """只把勾选过的缩小图写进训练目录。原图不写，没勾的宽度删掉。"""
    root = _TRAIN if train_root is None else train_root
    other = "val" if split == "train" else "train"
    _remove_named(root, other, file_stem)
    image_dir = os.path.join(root, "images", split)
    label_dir = os.path.join(root, "labels", split)
    os.makedirs(image_dir, exist_ok=True)
    os.makedirs(label_dir, exist_ok=True)
    original_image = os.path.join(image_dir, file_stem + ".jpg")
    original_label = os.path.join(label_dir, file_stem + ".txt")
    # 训练目录不留原图；以前确认时写过的也删掉
    if os.path.isfile(original_image):
        os.remove(original_image)
    if os.path.isfile(original_label):
        os.remove(original_label)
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
        self.stems = load_stems(self.out_path)
        self.split = self._saved_split(self.index)
        self.split_var = None
        self.scale_widths = set(load_scale_widths())
        self.width_btns = {}
        self._read()

    def _file_stem(self, index):
        """这一帧已经分配的 own 编号。还没确认过时为空。"""
        return self.stems.get(int(index), "")

    def _saved_split(self, index):
        """这一帧已经导出过时，沿用它所在的划分。都没有时保持当前选择。"""
        split = self.split
        stem = self._file_stem(index)
        # 还没确认过的帧没有图片，不按旧的视频名去找
        if stem:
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
        # 同一帧再次确认时沿用编号，不另起一张图
        if int(self.index) not in self.stems:
            self.stems[int(self.index)] = _next_own_stem(self.stems.values())
        PlateAnnotator._remember(self)
        export_frame(
            self._current_split(), self.stems[int(self.index)], self.frame, self.boxes,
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
        PlateAnnotator._build(self)
        self.root.title("车牌数据获取")
        self._install_dataset_controls()
        return

    def mount(self, host, root):
        """嵌进采集页。不另开窗口。"""
        self._embedded = True
        self.root = root
        self.base_w = 1280
        self.base_h = 760
        self._populate(host)
        self._install_dataset_controls()
        self._show()
        host.after_idle(self._sync_area)
        return

    def _install_dataset_controls(self):
        """在说明文字前面放保存位置和分辨率。"""
        import tkinter as tk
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
                box, text=str(scale_height(width)),
                command=lambda value=width: self._toggle_width(value),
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
    stems = load_stems(json_path)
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
            stem = stems.get(index, "")
            # 采集时已经写入 own 编号的，按那个名字覆盖。旧 json 仍用原来的文件名
            if not stem:
                stem = "%s_%06d" % (base, index)
            written = export_frame(split, stem, frame, frames[index])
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


class FrameEditor(PlateAnnotator):
    """看一张已经导出的图。不打开视频。"""

    def __init__(self):
        self.video_path = ""
        self.out_path = ""
        self.frames = {}
        self.cap = None
        self.total = 1
        self.width = 1
        self.height = 1
        self.scale = 1.0
        self.step = _STEP
        self.view_scale = 1.0
        self.origin_x = 0.0
        self.origin_y = 0.0
        self.panning = False
        self.pan_last = None
        self.img_dw = 1
        self.img_dh = 1
        self.area_w = 960
        self.area_h = 540
        self.panel_w = 300
        self.fullscreen = False
        self.index = 0
        self.boxes = []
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
        self._pointer = None
        self.skip_var = None
        self.skip_entry = None
        self.help_var = None
        self.help_label = None
        self.full_btn = None
        self.photo = None
        self.side_panel = None
        self._embedded = True
        self.image_name = ""
        self._on_saved = None
        self._on_step = None
        self._on_adopt = None

    def attach(self, host, root):
        """只放画面。列表在宿主页面的左侧。"""
        import tkinter as tk
        self.root = root
        host.grid_rowconfigure(0, weight=1)
        host.grid_columnconfigure(0, weight=1)
        self.video_box = tk.Frame(host, bg="black")
        self.video_box.grid(row=0, column=0, sticky="nsew")
        self.video_label = tk.Label(self.video_box, bg="black", bd=0)
        self.video_label.place(x=0, y=0)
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

    def open_image(self, bgr, boxes, name):
        """换成另一张图和它的框。缩放恢复成铺满。"""
        self.frame = bgr
        self.height = int(bgr.shape[0])
        self.width = int(bgr.shape[1])
        self.image_name = name
        self.boxes = list(boxes)
        self.dirty = False
        self.drag = None
        self.edge = None
        self.cursor = None
        self.selected = None
        self.edit = None
        self.origin = None
        self._reset_view()
        self._show()
        return

    def clear_image(self):
        """没有选中图时清掉画面。"""
        self.frame = None
        self.boxes = []
        self.image_name = ""
        self.dirty = False
        # 标签还在时去掉上一张
        if self.video_label is not None:
            self.video_label.configure(image="")
            self.photo = None
        self._refresh_help()
        return

    def _remember(self):
        """把当前框交给数据集页落盘。"""
        if self._on_saved is not None and self.frame is not None:
            self._on_saved(list(self.boxes))
        self.dirty = False
        self._refresh_help()
        return

    def _on_next(self):
        """保存并切到下一张。"""
        self._remember()
        if self._on_step is not None:
            self._on_step(1)
        return

    def _on_prev(self):
        """改过的框先保存，再切到上一张。"""
        if self.dirty:
            self._remember()
        if self._on_step is not None:
            self._on_step(-1)
        return

    def _on_jump(self):
        """向后跳三张。改过的框先保存。"""
        if self.dirty:
            self._remember()
        if self._on_step is not None:
            self._on_step(3)
        return

    def _on_key(self, event):
        """B 回到上一张。T 把当前图送进训练集。其余按键仍走原来的标注快捷键。"""
        result = None
        key = event.keysym.lower()
        # 数据集里上一张用 B，和检测工具采集页一致
        if key == "b":
            self._on_prev()
            self._show()
            result = "break"
        elif key == "t" and self._on_adopt is not None:
            self._on_adopt()
            self._show()
            result = "break"
        else:
            result = PlateAnnotator._on_key(self, event)
        return result

    def _on_quit(self):
        """只保存当前图，不关闭工具。"""
        self._remember()
        return

    def _toggle_fullscreen(self):
        """全屏整个工具窗口。"""
        self.fullscreen = not self.fullscreen
        self.root.attributes("-fullscreen", self.fullscreen)
        # 退出全屏回到数据集页打开时的大小
        if not self.fullscreen:
            self.root.geometry("1280x760")
        self.root.after(80, self._sync_area)
        return

    def _lines(self):
        """数据集页的操作说明。有图时带上这一张的状态。"""
        lines = []
        # 还没打开图时不写「负样本 / 已保存」
        if self.image_name:
            kind = "负样本" if len(self.boxes) == 0 else "%d 个框" % len(self.boxes)
            state = "未保存" if self.dirty else "已保存"
            lines.extend([self.image_name, "本张 %s" % kind, state, ""])
        lines.extend([
            "空白处拖一条边，再移到邻角单击",
            "点中框后：拖内部移动，拖一个角只动该角，拖一条边移动该边，拖圆点改角度",
            "右键删除框",
            "滚轮缩放   中键平移",
            "",
            "快捷键",
            "N 或空格  保存并下一张",
            "B 或 P  上一张",
            "J  向后跳 3 张",
            "T  当前图和标定移入训练集",
            "U 撤销   C 清空   Q 保存",
            "F11 全屏   Esc 退出全屏或保存",
        ])
        return lines


def _train_progress(line):
    """训练脚本的进度行。形如 epoch 1  trained 4/100 或 epoch 1  val 4/100。"""
    found = None
    parts = line.strip().split()
    # 汇总行字段更多，不能当成这一轮的进度
    if (
        len(parts) == 4
        and parts[0] == "epoch"
        and parts[1].isdigit()
        and parts[2] in ("trained", "val")
        and "/" in parts[3]
    ):
        seen_text, total_text = parts[3].split("/", 1)
        if seen_text.isdigit() and total_text.isdigit() and int(total_text) > 0:
            kind = "train" if parts[2] == "trained" else "val"
            found = (kind, int(parts[1]), int(seen_text), int(total_text))
    return found


def _detect_progress(line):
    """检测脚本的进度行。形如 detect train 4/100。"""
    found = None
    parts = line.strip().split()
    if (
        len(parts) == 3
        and parts[0] == "detect"
        and parts[1] in ("train", "val")
        and "/" in parts[2]
    ):
        seen_text, total_text = parts[2].split("/", 1)
        if seen_text.isdigit() and total_text.isdigit() and int(total_text) > 0:
            found = (parts[1], int(seen_text), int(total_text))
    return found


def _replace_marked_line(widget, line):
    """改写日志里还没换行的那一行。"""
    widget.delete("logline", "end-1c")
    if line:
        widget.insert("end-1c", line)
    return


def _commit_log_line(widget, line, on_line):
    """每轮结果盖住当前进度，然后另起一行。日志里只留这一行结果。"""
    _replace_marked_line(widget, line)
    if on_line is not None:
        on_line(line)
    widget.insert("end-1c", "\n")
    widget.mark_set("logline", "end-1c")
    return


def _show_progress_line(widget, line, on_line):
    """训练进度和验证进度都盖在当前这一行上。"""
    _replace_marked_line(widget, line)
    if on_line is not None:
        on_line(line)
    return


def _feed_marked_log(widget, holding, text, on_line, overwrite=False):
    """回车只改当前行，换行才另起一行。返回半行和末尾是否停在回车上。"""
    pending = overwrite
    events = []
    for char in text:
        # \r\n 里的回车属于换行。单独的回车才表示这一行进度写完
        if char == "\r":
            pending = True
        elif char == "\n":
            if holding:
                events.append(("line", holding))
            holding = ""
            pending = False
        else:
            if pending:
                # 这一行已经写完。先按出现顺序记下，不能只留最后一行
                if holding:
                    events.append(("progress", holding))
                holding = ""
                pending = False
            holding += char
    # 这一截停在回车上，进度已经写完，后面不是换行
    if pending and holding:
        events.append(("progress", holding))
        holding = ""
    index = 0
    while index < len(events):
        kind, line = events[index]
        # 结果行盖住上面的进度。进度行之间互相覆盖
        if kind == "line":
            _commit_log_line(widget, line, on_line)
        else:
            _show_progress_line(widget, line, on_line)
        index += 1
    if events:
        widget.see("logline")
    return holding, pending


class DataTool(object):
    """采集页、数据集页和训练页。采集沿用视频标注，数据集页左边两张列表。"""

    def __init__(self):
        import tkinter as tk
        from tkinter import ttk
        self.root = tk.Tk()
        self.root.title("车牌数据")
        self.root.geometry("1280x760")
        self.root.configure(bg="#1e1e1e")
        self.root.minsize(960, 640)
        self.page = "collect"
        self._ann = None
        self._filling = False
        self._current = None
        self.data_root = _DATASET
        self._names = {"train": [], "val": []}
        self._train_proc = None
        self._train_stopped = False
        self.confirmed_epochs = 20
        self._train_line = ""
        self._train_cr = False
        self._train_chunks = []
        self._train_lock = threading.Lock()
        self._train_exit = None
        self._detect_proc = None
        self._detect_line = ""
        self._detect_cr = False
        self._detect_chunks = []
        self._detect_lock = threading.Lock()
        self._detect_exit = None
        bar = tk.Frame(self.root, bg="#2b2b2b")
        bar.pack(fill=tk.X)
        ui_font = ("Microsoft YaHei", 12)
        self.btn_collect = tk.Button(
            bar, text="采集", command=lambda: self._show_page("collect"),
            font=ui_font, relief="flat", bd=0, padx=16, pady=6)
        self.btn_collect.pack(side=tk.LEFT, padx=(12, 0), pady=8)
        self.btn_data = tk.Button(
            bar, text="数据集", command=lambda: self._show_page("data"),
            font=ui_font, relief="flat", bd=0, padx=16, pady=6)
        self.btn_data.pack(side=tk.LEFT, padx=(8, 0), pady=8)
        self.btn_train = tk.Button(
            bar, text="训练", command=lambda: self._show_page("train"),
            font=ui_font, relief="flat", bd=0, padx=16, pady=6)
        self.btn_train.pack(side=tk.LEFT, padx=(8, 0), pady=8)
        self.btn_detect = tk.Button(
            bar, text="检测", command=lambda: self._show_page("detect"),
            font=ui_font, relief="flat", bd=0, padx=16, pady=6)
        self.btn_detect.pack(side=tk.LEFT, padx=(8, 0), pady=8)
        self.page_collect = tk.Frame(self.root, bg="#1e1e1e")
        self.page_data = tk.Frame(self.root, bg="#1e1e1e")
        self.page_train = tk.Frame(self.root, bg="#1e1e1e")
        self.page_detect = tk.Frame(self.root, bg="#1e1e1e")
        self._build_collect(ui_font)
        self._build_data(ui_font, ttk)
        self._build_train(ui_font, ttk)
        self._build_detect(ui_font, ttk)
        self.editor = FrameEditor()
        self.editor.help_var = self.data_help
        self.editor._on_saved = self._save_boxes
        self.editor._on_step = self._step
        self.editor._on_adopt = self._adopt_current
        self.editor.attach(self.data_host, self.root)
        self.editor._refresh_help()
        self._reload()
        self._show_page("collect")
        self.root.bind_all("<Key>", self._on_key)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _build_collect(self, ui_font):
        """采集页先只放选择视频。选中后再嵌标注画面。"""
        import tkinter as tk
        self.collect_host = tk.Frame(self.page_collect, bg="#1e1e1e")
        self.collect_host.pack(fill=tk.BOTH, expand=True)
        self.collect_cover = tk.Frame(self.collect_host, bg="#1e1e1e")
        self.collect_cover.place(relx=0, rely=0, relwidth=1, relheight=1)
        self.collect_wait = tk.Label(
            self.collect_cover, text="选择要标注的视频", bg="#1e1e1e", fg="#f0f0f0",
            font=ui_font)
        self.collect_wait.place(relx=0.5, rely=0.42, anchor="center")
        tk.Button(
            self.collect_cover, text="选择视频", command=self._pick_collect, font=ui_font,
        ).place(relx=0.5, rely=0.52, anchor="center")
        return

    def _build_data(self, ui_font, ttk):
        """左边训练集和验证集，右边留给画面。"""
        import tkinter as tk
        left = tk.Frame(self.page_data, width=300, bg="#2b2b2b")
        left.pack(side=tk.LEFT, fill=tk.Y)
        left.pack_propagate(False)
        self.data_path = tk.StringVar(value=self.data_root)
        tk.Label(
            left, textvariable=self.data_path, bg="#2b2b2b", fg="#f0f0f0",
            font=("Microsoft YaHei", 9), wraplength=276, justify="left", anchor="w",
        ).pack(fill=tk.X, padx=12, pady=(12, 6))
        tk.Button(
            left, text="选择目录", command=self._pick_data_root, font=ui_font,
        ).pack(anchor="w", padx=12, pady=(0, 8))
        self.train_list = self._add_list(left, "训练集", "train", ui_font, ttk)
        self.val_list = self._add_list(left, "验证集", "val", ui_font, ttk)
        actions = tk.Frame(left, bg="#2b2b2b")
        actions.pack(fill=tk.X, padx=12, pady=(4, 4))
        tk.Button(
            actions, text="删除", command=self._delete_current, font=ui_font,
        ).pack(side=tk.LEFT)
        self.btn_move = tk.Button(
            actions, text="移到验证集", command=self._move_current, font=ui_font)
        self.btn_move.pack(side=tk.LEFT, padx=(8, 0))
        self.data_help = tk.StringVar()
        tk.Label(
            left, textvariable=self.data_help, bg="#2b2b2b", fg="#f0f0f0",
            font=("Microsoft YaHei", 10), justify="left", anchor="nw", wraplength=276,
        ).pack(fill=tk.X, padx=12, pady=(4, 12))
        self.data_host = tk.Frame(self.page_data, bg="#1e1e1e")
        self.data_host.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        return

    def _add_list(self, parent, title, split, ui_font, ttk):
        """一张可滚动的文件名列表。"""
        import tkinter as tk
        tk.Label(
            parent, text=title, bg="#2b2b2b", fg="#ffffff",
            font=("Microsoft YaHei", 12, "bold"), anchor="w",
        ).pack(fill=tk.X, padx=12, pady=(4, 4))
        box = tk.Frame(parent, bg="#1e1e1e")
        box.pack(fill=tk.BOTH, expand=True, padx=8, pady=(0, 4))
        scroll = ttk.Scrollbar(box, orient=tk.VERTICAL)
        listing = tk.Listbox(
            box, bg="#1e1e1e", fg="#f0f0f0", selectbackground="#2f6fed",
            selectforeground="#ffffff", activestyle="none",
            relief=tk.FLAT, highlightthickness=0, font=("Microsoft YaHei", 9),
            yscrollcommand=scroll.set)
        scroll.config(command=listing.yview)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)
        listing.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        listing.bind("<<ListboxSelect>>", lambda event, chosen=split: self._on_pick(chosen))
        return listing

    def _build_train(self, ui_font, ttk):
        """训练页：开始训练、当前轮的两条进度，以及训练脚本的全部打印。"""
        import tkinter as tk
        top = tk.Frame(self.page_train, bg="#1e1e1e")
        top.pack(fill=tk.X, padx=16, pady=(12, 8))
        self.train_data_path = tk.StringVar(value=_TRAIN)
        tk.Label(
            top, textvariable=self.train_data_path, bg="#1e1e1e", fg="#f0f0f0",
            font=("Microsoft YaHei", 9), anchor="w",
        ).pack(fill=tk.X, pady=(0, 6))
        row = tk.Frame(top, bg="#1e1e1e")
        row.pack(fill=tk.X)
        self.btn_run_train = tk.Button(
            row, text="训练", command=self._start_train, font=ui_font)
        self.btn_run_train.pack(side=tk.LEFT)
        self.btn_stop_train = tk.Button(
            row, text="停止", command=self._stop_train, font=ui_font, state="disabled")
        self.btn_stop_train.pack(side=tk.LEFT, padx=(8, 0))
        tk.Button(
            row, text="选择目录", command=self._pick_train_root, font=ui_font,
        ).pack(side=tk.LEFT, padx=(8, 0))
        tk.Label(
            row, text="轮次", bg="#1e1e1e", fg="#f0f0f0", font=ui_font,
        ).pack(side=tk.LEFT, padx=(16, 6))
        self.train_epochs = tk.StringVar(value=str(self.confirmed_epochs))
        tk.Entry(
            row, textvariable=self.train_epochs, font=ui_font, width=6,
        ).pack(side=tk.LEFT)
        tk.Button(
            row, text="确认", command=self._confirm_epochs, font=ui_font,
        ).pack(side=tk.LEFT, padx=(8, 0))
        self.train_epoch = tk.StringVar(value="训练")
        self.val_epoch = tk.StringVar(value="验证")
        bars = tk.Frame(self.page_train, bg="#1e1e1e")
        bars.pack(fill=tk.X, padx=16, pady=(0, 8))
        tk.Label(
            bars, textvariable=self.train_epoch, bg="#1e1e1e", fg="#f0f0f0",
            font=ui_font, anchor="w", width=28,
        ).grid(row=0, column=0, sticky="w", pady=4)
        self.train_bar = ttk.Progressbar(bars, mode="determinate", maximum=1)
        self.train_bar.grid(row=0, column=1, sticky="ew", padx=(8, 0), pady=4)
        tk.Label(
            bars, textvariable=self.val_epoch, bg="#1e1e1e", fg="#f0f0f0",
            font=ui_font, anchor="w", width=28,
        ).grid(row=1, column=0, sticky="w", pady=4)
        self.val_bar = ttk.Progressbar(bars, mode="determinate", maximum=1)
        self.val_bar.grid(row=1, column=1, sticky="ew", padx=(8, 0), pady=4)
        bars.grid_columnconfigure(1, weight=1)
        log_box = tk.Frame(self.page_train, bg="#1e1e1e")
        log_box.pack(fill=tk.BOTH, expand=True, padx=16, pady=(0, 12))
        scroll = ttk.Scrollbar(log_box, orient=tk.VERTICAL)
        self.train_log = tk.Text(
            log_box, bg="#1e1e1e", fg="#d0d0d0", insertbackground="#d0d0d0",
            relief=tk.FLAT, font=("Consolas", 11), wrap="none",
            yscrollcommand=scroll.set)
        scroll.config(command=self.train_log.yview)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.train_log.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.train_log.mark_set("logline", "end-1c")
        self.train_log.mark_gravity("logline", "left")
        return

    def _show_page(self, name):
        """只显示一个页。离开数据集前先把没保存的框写下去。"""
        # 切走数据集时，当前图上的改动不能丢
        if self.page == "data" and name != "data" and self.editor.dirty:
            self._save_boxes(self.editor.boxes)
        self.page = name
        pages = {
            "collect": self.page_collect,
            "data": self.page_data,
            "train": self.page_train,
            "detect": self.page_detect,
        }
        buttons = {
            "collect": self.btn_collect,
            "data": self.btn_data,
            "train": self.btn_train,
            "detect": self.btn_detect,
        }
        for page in pages.values():
            page.pack_forget()
        pages[name].pack(fill="both", expand=True)
        # 当前页用蓝色，其余保持深灰
        for key, button in buttons.items():
            if key == name:
                button.configure(
                    bg="#2f6fed", fg="#ffffff",
                    activebackground="#2f6fed", activeforeground="#ffffff")
            else:
                button.configure(
                    bg="#3a3a3a", fg="#dddddd",
                    activebackground="#4a4a4a", activeforeground="#ffffff")
        if name == "data":
            self.page_data.after_idle(self.editor._sync_area)
        return

    def _pick_train_root(self):
        """训练使用的数据集目录。结构仍是 images/train 和 images/val。"""
        from tkinter import filedialog
        path = filedialog.askdirectory(
            parent=self.root, title="选择训练数据目录", initialdir=self.train_data_path.get())
        if path:
            self.train_data_path.set(path)
        return

    def _open_net_process(self, script, args):
        """用带 PyTorch 的环境启动脚本。环境或脚本不在时返回 None。"""
        python = os.path.join(_ROOT, "plate_score_net", ".venv", "Scripts", "python.exe")
        proc = None
        if os.path.isfile(python) and os.path.isfile(script):
            env = os.environ.copy()
            env["PYTHONUNBUFFERED"] = "1"
            env["PYTHONIOENCODING"] = "utf-8"
            flags = 0
            if sys.platform == "win32":
                flags = subprocess.CREATE_NO_WINDOW
            proc = subprocess.Popen(
                [python, "-u", script] + list(args),
                cwd=os.path.dirname(script),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                env=env,
                creationflags=flags,
                # 默认缓冲会攒满 4096 字节才返回。进度行很短，不缓冲才能读到刚刷新的一行
                bufsize=0,
            )
        return proc

    def _build_detect(self, ui_font, ttk):
        """检测页：选目录、按检测结果写标签，再去数据集页改框。"""
        import tkinter as tk
        top = tk.Frame(self.page_detect, bg="#1e1e1e")
        top.pack(fill=tk.X, padx=16, pady=(12, 8))
        self.detect_path = tk.StringVar(value="")
        tk.Label(
            top, textvariable=self.detect_path, bg="#1e1e1e", fg="#f0f0f0",
            font=("Microsoft YaHei", 9), anchor="w",
        ).pack(fill=tk.X, pady=(0, 6))
        row = tk.Frame(top, bg="#1e1e1e")
        row.pack(fill=tk.X)
        tk.Button(
            row, text="选择目录", command=self._pick_detect_root, font=ui_font,
        ).pack(side=tk.LEFT)
        self.btn_run_detect = tk.Button(
            row, text="检测", command=self._start_detect, font=ui_font)
        self.btn_run_detect.pack(side=tk.LEFT, padx=(8, 0))
        tk.Button(
            row, text="预览调整", command=self._preview_detect, font=ui_font,
        ).pack(side=tk.LEFT, padx=(8, 0))
        tk.Label(
            top,
            text="目录含 images/train 和 images/val。检测结果会覆盖已有标签。预览后按 T，把当前图和标定移入训练集。",
            bg="#1e1e1e", fg="#f0f0f0", font=("Microsoft YaHei", 10), anchor="w",
        ).pack(fill=tk.X, pady=(8, 0))
        self.detect_train_text = tk.StringVar(value="训练集")
        self.detect_val_text = tk.StringVar(value="验证集")
        bars = tk.Frame(self.page_detect, bg="#1e1e1e")
        bars.pack(fill=tk.X, padx=16, pady=(0, 8))
        tk.Label(
            bars, textvariable=self.detect_train_text, bg="#1e1e1e", fg="#f0f0f0",
            font=ui_font, anchor="w", width=28,
        ).grid(row=0, column=0, sticky="w", pady=4)
        self.detect_train_bar = ttk.Progressbar(bars, mode="determinate", maximum=1)
        self.detect_train_bar.grid(row=0, column=1, sticky="ew", padx=(8, 0), pady=4)
        tk.Label(
            bars, textvariable=self.detect_val_text, bg="#1e1e1e", fg="#f0f0f0",
            font=ui_font, anchor="w", width=28,
        ).grid(row=1, column=0, sticky="w", pady=4)
        self.detect_val_bar = ttk.Progressbar(bars, mode="determinate", maximum=1)
        self.detect_val_bar.grid(row=1, column=1, sticky="ew", padx=(8, 0), pady=4)
        bars.grid_columnconfigure(1, weight=1)
        log_box = tk.Frame(self.page_detect, bg="#1e1e1e")
        log_box.pack(fill=tk.BOTH, expand=True, padx=16, pady=(0, 12))
        scroll = ttk.Scrollbar(log_box, orient=tk.VERTICAL)
        self.detect_log = tk.Text(
            log_box, bg="#1e1e1e", fg="#d0d0d0", insertbackground="#d0d0d0",
            relief=tk.FLAT, font=("Consolas", 11), wrap="none",
            yscrollcommand=scroll.set)
        scroll.config(command=self.detect_log.yview)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.detect_log.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.detect_log.mark_set("logline", "end-1c")
        self.detect_log.mark_gravity("logline", "left")
        return

    def _pick_detect_root(self):
        """要检测的数据集目录。"""
        from tkinter import filedialog
        initial = self.detect_path.get() or _DATASET
        path = filedialog.askdirectory(parent=self.root, title="选择检测目录", initialdir=initial)
        if path:
            self.detect_path.set(path)
        return

    def _preview_detect(self):
        """用数据集页打开这个目录，预览并调整框。"""
        path = self.detect_path.get().strip()
        if path and os.path.isdir(path):
            self._save_if_dirty()
            self.data_root = path
            self.data_path.set(path)
            self._current = None
            self.editor.clear_image()
            self._reload()
            self._show_page("data")
        return

    def _start_detect(self):
        """检测所选目录里的图，已有标签一并覆盖。已经在检测时不重复开。"""
        running = self._detect_proc is not None and self._detect_proc.poll() is None
        if not running:
            script = os.path.join(_ROOT, "plate_score_net", "detect_dir.py")
            root = self.detect_path.get().strip()
            # 没选目录时不启动
            if not root or not os.path.isdir(root):
                self._feed_detect_text("missing dataset\n")
            else:
                self.btn_run_detect.configure(state="disabled")
                self.detect_train_bar.configure(maximum=1, value=0)
                self.detect_val_bar.configure(maximum=1, value=0)
                self.detect_train_text.set("训练集")
                self.detect_val_text.set("验证集")
                self._detect_line = ""
                self._detect_cr = False
                with self._detect_lock:
                    del self._detect_chunks[:]
                    self._detect_exit = None
                self._detect_proc = self._open_net_process(script, [root])
                if self._detect_proc is None:
                    self.btn_run_detect.configure(state="normal")
                    self._feed_detect_text("missing detector\n")
                else:
                    threading.Thread(target=self._read_detect, daemon=True).start()
                    self.root.after(100, lambda: self._poll_net_log("detect"))
        return

    def _read_detect(self):
        """后台读检测进程的输出，先放进缓冲。"""
        proc = self._detect_proc
        while True:
            chunk = proc.stdout.read(4096)
            # 进程结束，管道关闭
            if not chunk:
                break
            text = chunk.decode("utf-8", "replace")
            with self._detect_lock:
                self._detect_chunks.append(text)
        code = proc.wait()
        with self._detect_lock:
            self._detect_exit = code
        return

    def _feed_detect_text(self, text):
        """检测日志和训练日志同一套回车、换行。"""
        self._detect_line, self._detect_cr = _feed_marked_log(
            self.detect_log, self._detect_line, text, self._apply_detect_progress,
            self._detect_cr)
        return

    def _apply_detect_progress(self, line):
        """进度行驱动训练集和验证集两条进度。"""
        found = _detect_progress(line)
        if found is not None:
            split, seen, total = found
            if split == "train":
                self.detect_train_text.set("训练集  %d/%d" % (seen, total))
                self.detect_train_bar.configure(maximum=total, value=seen)
            else:
                self.detect_val_text.set("验证集  %d/%d" % (seen, total))
                self.detect_val_bar.configure(maximum=total, value=seen)
        return

    def _detect_done(self, code):
        """检测进程退出后恢复按钮。"""
        if self._detect_line:
            self._feed_detect_text("\n")
        self._feed_detect_text("exit %d\n" % code)
        self._detect_proc = None
        self.btn_run_detect.configure(state="normal")
        return

    def _confirm_epochs(self):
        """采用输入的训练轮次。不是正整数时恢复上一次确认的值。"""
        text = self.train_epochs.get().strip()
        parsed = 0
        # 空着、0 或带小数时不改已确认的轮次
        if text.isdigit():
            parsed = int(text)
        if parsed >= 1:
            self.confirmed_epochs = parsed
        self.train_epochs.set(str(self.confirmed_epochs))
        return

    def _start_train(self):
        """用训练环境启动 train.py。已经在训时不重复开。"""
        running = self._train_proc is not None and self._train_proc.poll() is None
        epochs = self.confirmed_epochs
        # 上一轮进程已经结束才启动，用的是确认过的轮次
        if not running:
            python = os.path.join(_ROOT, "plate_score_net", ".venv", "Scripts", "python.exe")
            script = os.path.join(_ROOT, "plate_score_net", "train.py")
            # 训练环境或脚本不在时只把原因写进日志
            if not os.path.isfile(python) or not os.path.isfile(script):
                self._feed_train_text("missing trainer\n")
            else:
                self.btn_run_train.configure(state="disabled")
                self.train_bar.configure(maximum=1, value=0)
                self.val_bar.configure(maximum=1, value=0)
                self.train_epoch.set("训练")
                self.val_epoch.set("验证")
                self._train_line = ""
                self._train_cr = False
                self._train_stopped = False
                with self._train_lock:
                    del self._train_chunks[:]
                    self._train_exit = None
                dataset = self.train_data_path.get().strip()
                args = [dataset, str(epochs)]
                self._train_proc = self._open_net_process(script, args)
                # 环境或脚本缺失时 _open_net_process 不启动
                if self._train_proc is None:
                    self.btn_run_train.configure(state="normal")
                    self._feed_train_text("missing trainer\n")
                else:
                    self.btn_stop_train.configure(state="normal")
                    threading.Thread(target=self._read_train, daemon=True).start()
                    self.root.after(100, lambda: self._poll_net_log("train"))
        return

    def _stop_train(self):
        """停掉正在跑的训练。已经结束时不再发信号。"""
        proc = self._train_proc
        # 进程还在才结束。退出后的按钮恢复仍由 _train_done 做
        if proc is not None and proc.poll() is None:
            self._train_stopped = True
            self.btn_stop_train.configure(state="disabled")
            proc.terminate()
        return

    def _read_train(self):
        """后台读训练进程的输出，先放进缓冲。"""
        proc = self._train_proc
        while True:
            chunk = proc.stdout.read(4096)
            # 进程结束，管道关闭
            if not chunk:
                break
            text = chunk.decode("utf-8", "replace")
            with self._train_lock:
                self._train_chunks.append(text)
        code = proc.wait()
        with self._train_lock:
            self._train_exit = code
        return

    def _poll_net_log(self, kind):
        """每 100 毫秒画一次，一秒 10 次。只画缓冲里已经结束的行。"""
        alive = False
        try:
            alive = bool(self.root.winfo_exists())
        except Exception:
            alive = False
        if alive:
            # 训练和检测各用自己的缓冲，避免两路输出画到同一块日志
            if kind == "train":
                lock = self._train_lock
                chunks = self._train_chunks
            else:
                lock = self._detect_lock
                chunks = self._detect_chunks
            with lock:
                text = "".join(chunks)
                del chunks[:]
                if kind == "train":
                    code = self._train_exit
                    self._train_exit = None
                else:
                    code = self._detect_exit
                    self._detect_exit = None
            if text:
                if kind == "train":
                    self._feed_train_text(text)
                else:
                    self._feed_detect_text(text)
            # 退出码和这段输出一起取走，画完再收尾
            if code is not None:
                if kind == "train":
                    self._train_done(code)
                else:
                    self._detect_done(code)
            else:
                self.root.after(100, lambda: self._poll_net_log(kind))
        return

    def _feed_train_text(self, text):
        """按训练脚本的回车和换行更新日志。回车覆盖当前行。"""
        self._train_line, self._train_cr = _feed_marked_log(
            self.train_log, self._train_line, text, self._apply_train_progress,
            self._train_cr)
        return

    def _apply_train_progress(self, line):
        """进度行驱动当前轮的训练条和验证条。"""
        found = _train_progress(line)
        if found is not None:
            kind, epoch, seen, total = found
            # 训练和验证各用自己的条，数字和脚本打印一致
            if kind == "train":
                self.train_epoch.set("第 %d 轮训练  %d/%d" % (epoch, seen, total))
                self.train_bar.configure(maximum=total, value=seen)
            else:
                self.val_epoch.set("第 %d 轮验证  %d/%d" % (epoch, seen, total))
                self.val_bar.configure(maximum=total, value=seen)
        return

    def _train_done(self, code):
        """进程退出后恢复按钮。"""
        if self._train_line:
            self._feed_train_text("\n")
        # 手动停止时不把系统退出码当成训练失败
        if self._train_stopped:
            self._feed_train_text("stopped\n")
            self._train_stopped = False
        else:
            self._feed_train_text("exit %d\n" % code)
        self._train_proc = None
        self.btn_run_train.configure(state="normal")
        self.btn_stop_train.configure(state="disabled")
        return

    def _on_key(self, event):
        """按键交给当前页。采集页没打开视频时不处理。"""
        result = None
        if self.page == "collect" and self._ann is not None:
            result = self._ann._on_key(event)
        elif self.page == "data":
            result = self.editor._on_key(event)
        return result

    def _pick_collect(self):
        """选一段视频，嵌进采集页。"""
        from tkinter import filedialog
        path = filedialog.askopenfilename(
            parent=self.root, title="选择要标注的视频",
            filetypes=[("视频", "*.mp4 *.avi *.mkv *.mov"), ("全部", "*.*")])
        # 取消选择时留在当前视频
        if not path or not os.path.isfile(path):
            return
        self._close_collect()
        self.collect_cover.place(relx=0, rely=0, relwidth=1, relheight=1)
        ann = DatasetAnnotator(path)
        # 视频打不开就不嵌空画面
        if ann.frame is None:
            ann.close()
            self.collect_wait.configure(text="视频打不开")
            return
        self.collect_cover.place_forget()
        ann.mount(self.collect_host, self.root)
        self._ann = ann
        return

    def _close_collect(self):
        """拆掉当前采集视频。没有打开过时直接返回。"""
        ann = self._ann
        if ann is not None:
            if ann.dirty:
                ann._remember()
            ann.release_mount()
            self._ann = None
        return

    def _pick_data_root(self):
        """另选一个含 images/train 和 images/val 的目录。"""
        from tkinter import filedialog
        path = filedialog.askdirectory(parent=self.root, title="选择数据集目录", initialdir=self.data_root)
        # 取消时仍看原来的目录
        if path:
            self._save_if_dirty()
            self.data_root = path
            self.data_path.set(path)
            self._current = None
            self.editor.clear_image()
            self._reload()
        return

    def _reload(self):
        """按磁盘重填两张列表。只在打开或更换目录时用。"""
        self._filling = True
        self._names["train"] = _list_images(self.data_root, "train")
        self._names["val"] = _list_images(self.data_root, "val")
        self._fill_list(self.train_list, self._names["train"])
        self._fill_list(self.val_list, self._names["val"])
        self._filling = False
        return

    def _fill_list(self, listing, names):
        """清空并写入文件名。"""
        listing.delete(0, "end")
        for name in names:
            listing.insert("end", name)
        return

    def _listing(self, split):
        """这个划分对应的列表控件。"""
        listing = self.train_list if split == "train" else self.val_list
        return listing

    def _select_name(self, split, name):
        """选中列表里已有的一张并打开。不重读目录。"""
        names = self._names[split]
        row = names.index(name) if name in names else -1
        # 列表里没有这张时不改当前选中
        if row >= 0:
            other = "val" if split == "train" else "train"
            self._filling = True
            self._listing(other).selection_clear(0, "end")
            listing = self._listing(split)
            listing.selection_clear(0, "end")
            listing.selection_set(row)
            listing.see(row)
            self._filling = False
            # 还是这一张时不重新读图
            if self._current != (split, name):
                self._open_name(split, name)
        return

    def _drop_name(self, split, name):
        """从内存列表和界面列表去掉一个文件名。不在这个划分里就跳过。"""
        names = self._names[split]
        row = names.index(name) if name in names else -1
        # 这个划分里没有这张图
        if row >= 0:
            del names[row]
            self._filling = True
            self._listing(split).delete(row)
            self._filling = False
        return

    def _insert_name(self, split, name):
        """按文件名顺序插入一条。已经在列表里则不动。"""
        names = self._names[split]
        # 目标划分里已有同名时不插第二份
        if name not in names:
            row = 0
            while row < len(names) and names[row] < name:
                row += 1
            names.insert(row, name)
            self._filling = True
            self._listing(split).insert(row, name)
            self._filling = False
        return

    def _on_pick(self, split):
        """点列表中的一张图。刷新列表时触发的选择忽略。"""
        # 程序自己重填列表时也会发出选择事件
        if self._filling:
            return
        listing = self.train_list if split == "train" else self.val_list
        other = self.val_list if split == "train" else self.train_list
        picked = listing.curselection()
        if not picked:
            return
        other.selection_clear(0, "end")
        name = self._names[split][picked[0]]
        # 还是这一张时不重新读图
        if self._current == (split, name):
            return
        self._save_if_dirty()
        self._open_name(split, name)
        return

    def _open_name(self, split, name):
        """读出这一张和它的标签。"""
        path = os.path.join(self.data_root, "images", split, name)
        image = _read_bgr(path)
        # 文件坏了就空着画面
        if image is None:
            self._current = None
            self.editor.clear_image()
            return
        height, width = image.shape[:2]
        stem = os.path.splitext(name)[0]
        label = os.path.join(self.data_root, "labels", split, stem + ".txt")
        boxes = quads_from_label(label, width, height)
        self._current = (split, name)
        self.editor.open_image(image, boxes, name)
        move = "移到验证集" if split == "train" else "移到训练集"
        self.btn_move.configure(text=move)
        return

    def _save_if_dirty(self):
        """当前图改过框时先写盘。"""
        if self.editor.dirty and self._current is not None:
            self._save_boxes(self.editor.boxes)
        return

    def _save_boxes(self, boxes):
        """把框写成标签。打开 dataset 时训练目录里的同名图一起改。"""
        if self._current is None or self.editor.frame is None:
            return
        split, name = self._current
        text = _label_text(self.editor.width, self.editor.height, boxes)
        sync = _sync_root_for(self.data_root)
        names = _related_names(name, sync is not None)
        _write_existing_labels(self.data_root, names, text)
        # 只有默认数据集才写到 train_data
        if sync is not None:
            _write_existing_labels(sync, names, text)
        self.editor.dirty = False
        return

    def _step(self, delta):
        """在当前列表里前进或后退若干张。"""
        if self._current is None:
            return
        split, name = self._current
        names = self._names[split]
        if name not in names:
            return
        index = names.index(name) + delta
        # 到头就停在第一张或最后一张
        if index < 0:
            index = 0
        if index >= len(names):
            index = len(names) - 1
        self._select_name(split, names[index])
        return

    def _adopt_current(self):
        """把当前图和标签移进 train_data 的训练集，并从当前列表去掉。"""
        if self._current is None:
            return
        self._save_if_dirty()
        split, name = self._current
        names = self._names[split]
        follow = None
        # 优先打开后面一张，没有就停在前一张
        if name in names:
            index = names.index(name)
            if index + 1 < len(names):
                follow = names[index + 1]
            elif index > 0:
                follow = names[index - 1]
        same_place = (
            os.path.normcase(os.path.abspath(self.data_root))
            == os.path.normcase(os.path.abspath(_TRAIN))
            and split == "train")
        # 已经在训练集里时只保留刚保存的标定
        if not same_place:
            _move_named(self.data_root, name, split, "train", _TRAIN)
            self._drop_name(split, name)
            self._current = None
            if follow is None:
                self.editor.clear_image()
            else:
                self._select_name(split, follow)
        return

    def _move_current(self):
        """把当前这一张换到另一个划分。"""
        if self._current is None:
            return
        self._save_if_dirty()
        split, name = self._current
        dest = "val" if split == "train" else "train"
        sync = _sync_root_for(self.data_root)
        names = _related_names(name, sync is not None)
        for item in names:
            _move_named(self.data_root, item, split, dest)
            # 训练目录里同一帧的各档图跟着移动
            if sync is not None:
                _move_named(sync, item, split, dest)
            # 源列表里有这张才挪到目标列表，不整表重填
            if item in self._names[split]:
                self._drop_name(split, item)
                self._insert_name(dest, item)
        self._select_name(dest, name)
        return

    def _delete_current(self):
        """删掉当前这一张。打开 dataset 时训练目录里的同名图一起删。"""
        if self._current is None:
            return
        split, name = self._current
        names_in_split = self._names[split]
        sync = _sync_root_for(self.data_root)
        removing = set(_related_names(name, sync is not None))
        follow = None
        if name in names_in_split:
            index = names_in_split.index(name)
            cursor = index + 1
            # 优先停在后面第一张还在的图
            while cursor < len(names_in_split) and names_in_split[cursor] in removing:
                cursor += 1
            if cursor < len(names_in_split):
                follow = (split, names_in_split[cursor])
            else:
                cursor = index - 1
                while cursor >= 0 and names_in_split[cursor] in removing:
                    cursor -= 1
                if cursor >= 0:
                    follow = (split, names_in_split[cursor])
        for item in removing:
            _delete_named(self.data_root, item)
            if sync is not None:
                _delete_named(sync, item)
            # 文件可能在两个划分里，列表里有的都去掉
            self._drop_name("train", item)
            self._drop_name("val", item)
        self._current = None
        # 后面还有图就打开它，这一划分空了就清画面
        if follow is None:
            self.editor.clear_image()
        else:
            self._select_name(follow[0], follow[1])
        return

    def _on_close(self):
        """关掉窗口前保存还没写入的框，并停掉还在跑的训练。"""
        self._save_if_dirty()
        # 训练进程还在时关掉窗口不能把它留在后台
        if self._train_proc is not None and self._train_proc.poll() is None:
            self._train_proc.terminate()
        if self._detect_proc is not None and self._detect_proc.poll() is None:
            self._detect_proc.terminate()
        if self._ann is not None:
            if self._ann.dirty:
                self._ann._remember()
            self._ann.release_mount()
            self._ann = None
        self.root.destroy()
        return

    def run(self):
        """打开工具窗口。"""
        self.root.mainloop()
        return


def main():
    """没有参数时打开采集和数据集两个页。--convert 仍把 json 导出成训练集。"""
    if len(sys.argv) > 2 and sys.argv[1] == "--convert":
        counts = convert_annotations(sys.argv[2])
        print(
            "训练 %d 帧（有牌 %d），验证 %d 帧（有牌 %d），未写出 %d" % (
                counts["train"], counts["pos_train"],
                counts["val"], counts["pos_val"], counts["miss"]))
    elif len(sys.argv) > 1 and os.path.isfile(sys.argv[1]):
        # 命令行直接给了视频，仍打开原来的采集窗口
        written = DatasetAnnotator(sys.argv[1]).run()
        if written:
            print(written)
    else:
        DataTool().run()
    return


if __name__ == "__main__":
    main()
