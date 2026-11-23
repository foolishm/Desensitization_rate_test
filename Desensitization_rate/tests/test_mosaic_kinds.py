# -*- coding: utf-8 -*-
"""马赛克类型可多选。小方块只认 2 像素，大方块只认 6 像素。

用法：python tests/test_mosaic_kinds.py
"""

import sys

import _bootstrap  # noqa: F401
import numpy as np

import face_video_detector as f
from app import settings as cfg
from app.detect.mosaic import checker_mosaic_masks_kind


def _checker(cell):
    """灰底中央贴一块深浅交替的棋盘格。"""
    size = cell * 8
    frame = np.full((140, 140, 3), 90, np.uint8)
    y0, x0 = 40, 40
    for y in range(size):
        for x in range(size):
            # 相邻格子颜色不同，避免被当成一整片纯色
            level = 40 if ((x // cell) + (y // cell)) % 2 == 0 else 200
            frame[y0 + y, x0 + x] = level
    return frame, (x0, y0, size, size)


def _cover(frame, box):
    x, y, size, _size = box
    paint, _tight, kind = checker_mosaic_masks_kind(frame)
    cover = float((paint[y:y + size, x:x + size] > 0).mean())
    return cover, kind


def main():
    ok = True
    f.load_params()
    labels = dict(cfg.MOSAIC_KIND_OPTIONS)
    ok = ok and labels.get("fine") == "小方块" and labels.get("coarse") == "大方块"
    f.apply_params({"MOSAIC_KINDS": ["fine", "coarse"]})
    ok = ok and cfg.enabled_mosaic_kinds() == ("fine", "coarse")
    # 旧配置里的 block 仍表示大方块
    ok = ok and cfg.enabled_mosaic_kinds(["block"]) == ("coarse",)

    frame2, box2 = _checker(2)
    frame6, box6 = _checker(6)
    # 只选小方块：2 像素要盖住，6 像素不应记成小方块
    f.apply_params({"MOSAIC_KINDS": ["fine"]})
    cover2, kind2 = _cover(frame2, box2)
    _cover6, kind6 = _cover(frame6, box6)
    ok = ok and kind2 == "fine" and cover2 >= 0.3 and kind6 != "fine"
    # 只选大方块：6 像素要盖住，2 像素不应记成大方块
    f.apply_params({"MOSAIC_KINDS": ["coarse"]})
    cover6, kind6 = _cover(frame6, box6)
    _cover2, kind2_as_coarse = _cover(frame2, box2)
    ok = ok and kind6 == "coarse" and cover6 >= 0.3 and kind2_as_coarse != "coarse"
    # 纯灰没有格子交界，不该报马赛克
    flat = np.full((80, 80, 3), 120, np.uint8)
    flat_paint, _tight, _kind = checker_mosaic_masks_kind(flat)
    ok = ok and not flat_paint.any()

    print("PASS" if ok else "FAIL", "px2", round(cover2, 2), "px6", round(cover6, 2))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
