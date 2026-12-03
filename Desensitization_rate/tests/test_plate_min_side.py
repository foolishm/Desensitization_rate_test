# -*- coding: utf-8 -*-
"""最小车牌短边可在参数页设置。宽和高都不比它大的框丢掉，有一边更大就保留。

用法：python tests/test_plate_min_side.py
"""

import sys

import _bootstrap  # noqa: F401
import numpy as np

import face_video_detector as f
from app import settings as cfg
from app.detect.score_plate import boxes_from_logits


def _one_cell_logits():
    """一个格子为高分，其余为低分。解码后是 4×4 的框。"""
    logits = np.full((1, 1, 8, 8), -20.0, np.float32)
    logits[0, 0, 2, 3] = 20.0
    return logits


def _wide_logits():
    """同一行两个格子为高分。解码后是 8×4 的框。"""
    logits = np.full((1, 1, 8, 8), -20.0, np.float32)
    logits[0, 0, 2, 3] = 20.0
    logits[0, 0, 2, 4] = 20.0
    return logits


def _edge_logits():
    """同一行两格都过 0.8，其中一格只有大约 0.9。整格外接矩形是 8×4。"""
    logits = np.full((1, 1, 8, 8), -20.0, np.float32)
    logits[0, 0, 2, 3] = 2.2
    logits[0, 0, 2, 4] = 20.0
    return logits


def main():
    ok = True
    f.load_params()
    keys = [item["key"] for item in f.PARAM_DEFS]
    ok = ok and "PLATE_MIN_SHORT_SIDE" in keys
    square = _one_cell_logits()
    wide = _wide_logits()
    # 4×4 的两边都不比 4 大，丢掉
    f.apply_params({"PLATE_MIN_SHORT_SIDE": 4})
    ok = ok and cfg.PLATE_MIN_SHORT_SIDE == 4
    dropped = boxes_from_logits(square, 0.8, 1.0, 32, 32, cfg.PLATE_MIN_SHORT_SIDE)
    print("square min_side=4", dropped)
    ok = ok and dropped == []
    # 8×4 的宽比 5 大，留下
    f.apply_params({"PLATE_MIN_SHORT_SIDE": 5})
    ok = ok and cfg.PLATE_MIN_SHORT_SIDE == 5
    kept = boxes_from_logits(wide, 0.8, 1.0, 32, 32, cfg.PLATE_MIN_SHORT_SIDE)
    print("wide min_side=5", kept)
    ok = ok and kept == [(12, 8, 8, 4)]
    # 8×4 的两边都不比 8 大，丢掉
    f.apply_params({"PLATE_MIN_SHORT_SIDE": 8})
    dropped = boxes_from_logits(wide, 0.8, 1.0, 32, 32, cfg.PLATE_MIN_SHORT_SIDE)
    print("wide min_side=8", dropped)
    ok = ok and dropped == []
    f.apply_params({"PLATE_MIN_SHORT_SIDE": 4})
    # 过阈值但不到 0.99 的格子留在连通域里，框是两格的整格外接矩形
    edge = boxes_from_logits(_edge_logits(), 0.8, 1.0, 32, 32, cfg.PLATE_MIN_SHORT_SIDE)
    print("edge", edge)
    ok = ok and edge == [(12, 8, 8, 4)]
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
