# -*- coding: utf-8 -*-
"""车牌分数图。独立于 face_video_detector，不接入现有检测流程。"""

from plate_score_net.decode import decode_plates
from plate_score_net.input_frame import prepare_input, scale_boxes
from plate_score_net.loss import plate_loss
from plate_score_net.model import PlateScoreNet
from plate_score_net.target import boxes_to_target

__all__ = [
    "PlateScoreNet",
    "prepare_input",
    "scale_boxes",
    "boxes_to_target",
    "plate_loss",
    "decode_plates",
]
