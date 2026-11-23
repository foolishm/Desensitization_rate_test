# -*- coding: utf-8 -*-
"""车牌定位。可选现有检测网络或自建分数图，再用文字识别丢掉误检。"""

import os

import cv2
import numpy as np

from app import settings as cfg
from app.detect.score_plate import boxes_from_logits, prepare_score


def _letterbox(image, size):
    """缩进正方形并补黑边，返回图像、缩放比和左上补边。"""
    height, width = image.shape[:2]
    ratio = min(size / float(height), size / float(width))
    new_h = int(height * ratio)
    new_w = int(width * ratio)
    top = int((size - new_h) / 2)
    left = int((size - new_w) / 2)
    bottom = size - new_h - top
    right = size - new_w - left
    resized = cv2.resize(image, (new_w, new_h))
    boxed = cv2.copyMakeBorder(
        resized, top, bottom, left, right,
        borderType=cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return boxed, ratio, left, top


def _xywh_to_xyxy(boxes):
    """中心点宽高改成左上、右下。"""
    out = boxes.copy()
    out[:, 0] = boxes[:, 0] - boxes[:, 2] / 2.0
    out[:, 1] = boxes[:, 1] - boxes[:, 3] / 2.0
    out[:, 2] = boxes[:, 0] + boxes[:, 2] / 2.0
    out[:, 3] = boxes[:, 1] + boxes[:, 3] / 2.0
    return out


def _nms(boxes, iou_thresh):
    """按分数留下不重叠的框，返回保留下标。"""
    order = np.argsort(boxes[:, 4])[::-1]
    keep = []
    while order.size > 0:
        current = int(order[0])
        keep.append(current)
        rest = order[1:]
        # 没有剩余候选就结束
        if rest.size == 0:
            break
        x1 = np.maximum(boxes[current, 0], boxes[rest, 0])
        y1 = np.maximum(boxes[current, 1], boxes[rest, 1])
        x2 = np.minimum(boxes[current, 2], boxes[rest, 2])
        y2 = np.minimum(boxes[current, 3], boxes[rest, 3])
        inter = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
        area_i = (boxes[current, 2] - boxes[current, 0]) * (boxes[current, 3] - boxes[current, 1])
        area_o = ((boxes[rest, 2] - boxes[rest, 0]) * (boxes[rest, 3] - boxes[rest, 1]))
        iou = inter / (area_i + area_o - inter + 1e-6)
        order = rest[np.where(iou <= iou_thresh)[0]]
    return keep


def _has_ascii_alnum(text):
    """是否含英文字母或数字。车牌号一定有；标牌中文通常没有。"""
    result = any(ch.isascii() and ch.isalnum() for ch in text)
    return result


def _is_false_plate_text(text):
    """读出内容明显不是车牌时丢掉该框。读不出字时不判。"""
    folded = text.lower().replace(" ", "")
    result = False
    # 速度水印
    if "km/h" in folded or "kmh" in folded:
        result = True
    # 有字但没有字母数字：消防控制室等标牌
    elif text and not _has_ascii_alnum(text):
        result = True
    return result


def _read_crop(reader, crop):
    """只跑文字识别，返回读出的字符串。框太小或没读出来时是空串。"""
    text = ""
    # 高度或宽度不足时识别网络没有有效输入
    if crop is not None and crop.size and min(crop.shape[:2]) >= 2:
        pairs, _elapse = reader([crop])
        if pairs and pairs[0][0]:
            text = pairs[0][0]
    return text


def _open_text_reader():
    """只加载识别模型，检测和方向分类不加载。每个调用线程各一个，线程数固定为 1。"""
    reader = None
    try:
        import rapidocr_onnxruntime
        from rapidocr_onnxruntime.ch_ppocr_rec import TextRecognizer
        from rapidocr_onnxruntime.utils import read_yaml, update_model_path
    except ImportError:
        # 没装文字模型时仍出车牌框
        reader = None
    else:
        root = os.path.dirname(rapidocr_onnxruntime.__file__)
        config = update_model_path(read_yaml(os.path.join(root, "config.yaml")))
        rec = config["Rec"]
        rec["intra_op_num_threads"] = 1
        rec["inter_op_num_threads"] = 1
        reader = TextRecognizer(rec)
    return reader


def _filter_plate_boxes(frame, boxes, reader):
    """丢掉读出内容不是车牌的框。没有文字模型时原样返回。"""
    kept = []
    # 识别模型没装上，车牌框全部保留
    if reader is None:
        kept = list(boxes)
    else:
        for x, y, width, height in boxes:
            text = _read_crop(reader, frame[y:y + height, x:x + width])
            # 速度水印、消防标牌等读得出来又不是牌号
            if not _is_false_plate_text(text):
                kept.append((x, y, width, height))
    return kept


def _resized_view(frame_bgr):
    """按参数页的目标宽度缩小。不放大。返回画面和相对原图的宽、高比例。"""
    height, width = frame_bgr.shape[:2]
    view = frame_bgr
    sx = 1.0
    sy = 1.0
    target_w = int(cfg.PREPROCESS_RESIZE_WIDTH)
    if cfg.PREPROCESS_RESIZE_ENABLED and width > target_w and target_w > 0:
        target_h = max(1, int(height * target_w / width))
        view = cv2.resize(frame_bgr, (target_w, target_h), interpolation=cv2.INTER_AREA)
        sx = target_w / float(width)
        sy = target_h / float(height)
    return view, sx, sy


def _map_box(box, sx, sy, width, height):
    """把缩放画面上的框映回原图。落到画面外时返回 None。"""
    x, y, w, h = box
    x1 = int(round(x / sx))
    y1 = int(round(y / sy))
    x2 = int(round((x + w) / sx))
    y2 = int(round((y + h) / sy))
    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(width, x2)
    y2 = min(height, y2)
    mapped = None
    if x2 > x1 and y2 > y1:
        mapped = (x1, y1, x2 - x1, y2 - y1)
    return mapped


def _decode_boxes(raw, ratio, left, top, conf_thresh):
    """网络输出还原成原图像素的左上右下框。没有过阈值的候选时返回空数组。"""
    picked = raw[raw[:, 4] > conf_thresh]
    result = np.zeros((0, 5), np.float32)
    # 这一帧没有达到分数的车牌
    if picked.size:
        layer_score = np.max(picked[:, 13:15] * picked[:, 4:5], axis=1, keepdims=True)
        boxes = _xywh_to_xyxy(picked[:, :4])
        packed = np.concatenate((boxes, layer_score), axis=1)
        packed = packed[_nms(packed, 0.5)]
        packed[:, [0, 2]] = (packed[:, [0, 2]] - left) / ratio
        packed[:, [1, 3]] = (packed[:, [1, 3]] - top) / ratio
        result = packed
    return result


def _ort_session(path):
    """打开一个单线程会话。文件不存在时返回 None。"""
    session = None
    if os.path.isfile(path):
        import onnxruntime as ort
        options = ort.SessionOptions()
        # 算在调用方那条工作线程上，不再按核数另开一池
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        session = ort.InferenceSession(
            path, sess_options=options, providers=["CPUExecutionProvider"])
    return session


class PlateDetector(object):
    """车牌检测。0 是现有检测网络，1 是自建分数图。每个线程单独建会话。"""

    def __init__(self):
        self._session = None
        self._reader = None
        self._input_name = ""
        self._input_size = 640
        self.backend = int(cfg.PLATE_BACKEND)
        path = cfg.PLATE_SCORE_MODEL if self.backend == 1 else cfg.PLATE_MODEL
        session = _ort_session(path)
        # 模型不在时不打断人脸预处理，这一帧车牌按没有处理
        if session is not None:
            self._session = session
            self._input_name = session.get_inputs()[0].name
            shape = session.get_inputs()[0].shape
            # 现有网络的输入边长以模型为准
            if self.backend != 1 and len(shape) >= 3 and isinstance(shape[2], int):
                self._input_size = int(shape[2])
            self._reader = _open_text_reader()

    def _boxes_on_view(self, view):
        """在已经缩放过的画面上出框。坐标属于这张画面。"""
        boxes = []
        session = self._session
        if self.backend == 1:
            blob, scale, content_w, content_h = prepare_score(view)
            logits = session.run(None, {self._input_name: blob})[0]
            boxes = boxes_from_logits(
                logits, float(cfg.PLATE_SCORE_THRESHOLD), scale, content_w, content_h)
        else:
            height, width = view.shape[:2]
            size = self._input_size
            canvas, ratio, left, top = _letterbox(view, size)
            blob = canvas[:, :, ::-1].transpose(2, 0, 1).astype(np.float32) / 255.0
            blob = blob.reshape(1, 3, size, size)
            raw = session.run(None, {self._input_name: blob})[0]
            decoded = _decode_boxes(raw[0], ratio, left, top, float(cfg.PLATE_SCORE_THRESHOLD))
            for row in decoded:
                x1 = max(0, int(round(row[0])))
                y1 = max(0, int(round(row[1])))
                x2 = min(width, int(round(row[2])))
                y2 = min(height, int(round(row[3])))
                if x2 > x1 and y2 > y1:
                    boxes.append((x1, y1, x2 - x1, y2 - y1))
        return boxes

    def detect(self, frame_bgr):
        """返回原图上的车牌框 [(x, y, w, h), ...]。速度水印和标牌误检不返回。"""
        boxes = []
        session = self._session
        if session is not None and frame_bgr is not None and frame_bgr.size:
            height, width = frame_bgr.shape[:2]
            view, sx, sy = _resized_view(frame_bgr)
            found = []
            for box in self._boxes_on_view(view):
                mapped = _map_box(box, sx, sy, width, height)
                # 自建分数图在原图上丢掉短边不足 12 像素的碎点
                if mapped is None:
                    continue
                if self.backend == 1 and min(mapped[2], mapped[3]) < 12:
                    continue
                found.append(mapped)
            boxes = _filter_plate_boxes(frame_bgr, found, self._reader)
        return boxes

    def close(self):
        """丢掉会话。重复调用无副作用。"""
        self._session = None
        self._reader = None
        return
