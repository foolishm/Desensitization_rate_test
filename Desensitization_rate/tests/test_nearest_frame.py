# -*- coding: utf-8 -*-
"""按时间戳取最近的脱敏帧，而不是用平均帧率把整段拉长。"""

import _bootstrap  # noqa: F401
import desensitization_checker as dc


def main():
    ok = True
    # 脱敏视频恒定 0.04 秒一帧。原视频第 6610 帧的真实时间是 274.24 秒，
    # 平均帧率会把它算成第 6894 帧，最近时间戳应落在第 6856 帧。
    dst_times = [i * 0.04 for i in range(7000)]
    src_times = [0.0] * 6611
    src_times[6610] = 274.24
    # 让整段时间戳可用
    src_times[0] = 0.0
    src_times[1] = 0.04
    got = dc.align_dest_frame(6610, 23.9685, 25.0, 16234, src_times, dst_times, 0)
    ok = ok and got == 6856
    fps_mapped = int(round(6610 / 23.9685 * 25.0))
    ok = ok and fps_mapped == 6894
    ok = ok and got != fps_mapped

    # 距离相同取更早的一帧：2.02 到 2.00 和 2.04 一样近
    tie = [i * 0.04 for i in range(60)]
    ok = ok and dc.nearest_frame(tie, 2.02) == 50

    # 超出末尾一帧间隔则没有对应画面
    ok = ok and dc.nearest_frame(tie, 10.0) is None
    print("PASS" if ok else "FAIL", "nearest", got, "fps", fps_mapped)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
