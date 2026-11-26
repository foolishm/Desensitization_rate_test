# -*- coding: utf-8 -*-
"""车牌在连续漏检时按轨迹丢失容忍帧数沿用上一框。

用法：python tests/test_plate_lost_frames.py
"""

import sys

import _bootstrap  # noqa: F401

import face_video_detector as f
from app.detect.track import LostFrameHold


def main():
    ok = True
    f.load_params()
    box = (10, 20, 40, 16)
    f.apply_params({"LOST_FRAMES": 3})
    hold = LostFrameHold()
    first = hold.step([box])
    # 检出的这一帧立刻留下
    ok = ok and first == [box]
    missed = hold.step([])
    ok = ok and missed == [box]
    missed = hold.step([])
    ok = ok and missed == [box]
    # 第 3 次连续漏检达到容忍帧数，不再保留
    gone = hold.step([])
    ok = ok and gone == []
    # 容忍 1 帧时，漏检的下一帧就去掉
    f.apply_params({"LOST_FRAMES": 1})
    brief = LostFrameHold()
    ok = ok and brief.step([box]) == [box]
    ok = ok and brief.step([]) == []
    f.apply_params({"LOST_FRAMES": 5, "TRACK_IOU_THRESHOLD": 0.3})
    nested = LostFrameHold()
    outer = (628, 196, 56, 40)
    inner = (644, 212, 32, 16)
    ok = ok and nested.step([outer]) == [outer]
    # 小框落在上一帧的大框里，只留这一帧检出的框
    ok = ok and nested.step([inner]) == [inner]
    print("PASS" if ok else "FAIL", "lost", f.LOST_FRAMES)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
