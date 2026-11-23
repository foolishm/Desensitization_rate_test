# -*- coding: utf-8 -*-
"""人脸、车牌、总脱敏率按对象数分开统计。

用法：python tests/test_plate_rates.py
"""

import sys

import _bootstrap  # noqa: F401

import desensitization_checker as dc
import face_video_detector as f
from app.detect.plate import _is_false_plate_text


def main():
    ok = True
    rows = [
        {"dst_frame": 1, "src_faces": 2, "dst_faces": 1, "src_plates": 1, "dst_plates": 0},
        {"dst_frame": 2, "src_faces": 0, "dst_faces": 0, "src_plates": 2, "dst_plates": 2},
    ]
    faces = dc.tally_aligned_faces(rows)
    plates = dc.tally_aligned_plates(rows)
    total = dc.combine_object_rates(faces, plates)
    # 人脸 2-1=1，车牌 1-0 + 不够减的 0 = 1，合计 2/5
    ok = ok and faces["faces_should"] == 2 and faces["faces_done"] == 1
    ok = ok and plates["should"] == 3 and plates["done"] == 1
    ok = ok and total["should"] == 5 and total["done"] == 2
    ok = ok and abs(total["rate"] - 40.0) < 0.01
    # 没有车牌时车牌率不适用，总率等于人脸率
    only_faces = [{"dst_frame": 1, "src_faces": 2, "dst_faces": 0, "src_plates": 0, "dst_plates": 0}]
    faces = dc.tally_aligned_faces(only_faces)
    plates = dc.tally_aligned_plates(only_faces)
    total = dc.combine_object_rates(faces, plates)
    ok = ok and plates["rate"] is None and total["should"] == 2 and total["done"] == 2

    ok = ok and _is_false_plate_text("0km/hh") and _is_false_plate_text("0 kmh")
    ok = ok and _is_false_plate_text("消防控制室")
    ok = ok and not _is_false_plate_text("A6577") and not _is_false_plate_text("粤A12345")
    ok = ok and not _is_false_plate_text("")

    f.load_params()
    det = f.PlateDetector()
    import numpy as np
    blank = np.zeros((180, 320, 3), np.uint8)
    boxes = det.detect(blank)
    again = det.detect(blank)
    options = det._session.get_session_options()
    det.close()
    ok = ok and boxes == [] and again == []
    ok = ok and options.intra_op_num_threads == 1 and options.inter_op_num_threads == 1
    src_pool = f.FrameAnalyzerPool(with_mosaic=False)
    dst_pool = f.FrameAnalyzerPool(with_mosaic=True)
    ok = ok and src_pool._pool is dst_pool._pool
    dst_pool._style = "coarse"
    # 脱敏视频锁定码型不能写到原视频上
    ok = ok and src_pool._style != "coarse"
    src_pool.close()
    still = dst_pool._pool.submit(lambda: 1)
    ok = ok and still.result() == 1 and dst_pool._pool is src_pool._pool
    dst_pool.close()
    print("PASS" if ok else "FAIL", "blank_plates", len(boxes),
          "threads", options.intra_op_num_threads, options.inter_op_num_threads)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
