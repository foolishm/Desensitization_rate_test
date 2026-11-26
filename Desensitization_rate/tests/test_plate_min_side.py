# -*- coding: utf-8 -*-
"""最小车牌短边可在参数页设置，并在分数图解码时丢掉更小的框。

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


def main():
    ok = True
    f.load_params()
    keys = [item["key"] for item in f.PARAM_DEFS]
    ok = ok and "PLATE_MIN_SHORT_SIDE" in keys
    logits = _one_cell_logits()
    # 默认 4：4×4 的框留下
    f.apply_params({"PLATE_MIN_SHORT_SIDE": 4})
    ok = ok and cfg.PLATE_MIN_SHORT_SIDE == 4
    kept = boxes_from_logits(logits, 0.8, 1.0, 32, 32, cfg.PLATE_MIN_SHORT_SIDE)
    print("min_side=4", kept)
    ok = ok and kept == [(12, 8, 4, 4)]
    # 调到 5：同一块被丢掉
    f.apply_params({"PLATE_MIN_SHORT_SIDE": 5})
    ok = ok and cfg.PLATE_MIN_SHORT_SIDE == 5
    dropped = boxes_from_logits(logits, 0.8, 1.0, 32, 32, cfg.PLATE_MIN_SHORT_SIDE)
    print("min_side=5", dropped)
    ok = ok and dropped == []
    f.apply_params({"PLATE_MIN_SHORT_SIDE": 4})
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
