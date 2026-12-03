# -*- coding: utf-8 -*-
"""把一次冻结的脱敏率结果写成 Word 报告。不引用 tkinter。"""

import os
import time
from datetime import datetime

from docx import Document
from docx.oxml.ns import qn
from docx.shared import Pt

from app import settings as cfg


def capture_param_snapshot():
    """读当前检测参数，供报告方法节使用。必须在检测结束时调用，不能拖到导出时。"""
    snapshot = {
        "YUNET_SCORE_THRESHOLD": cfg.YUNET_SCORE_THRESHOLD,
        "MIN_FACE_SIZE": cfg.MIN_FACE_SIZE,
        "SKIN_FILTER_ENABLED": cfg.SKIN_FILTER_ENABLED,
        "PREPROCESS_RESIZE_ENABLED": cfg.PREPROCESS_RESIZE_ENABLED,
        "PREPROCESS_RESIZE_WIDTH": cfg.PREPROCESS_RESIZE_WIDTH,
        "MOSAIC_MASK_ENABLED": cfg.MOSAIC_MASK_ENABLED,
        "FACE_DETECT_ENABLED": cfg.FACE_DETECT_ENABLED,
        "PLATE_DETECT_ENABLED": cfg.PLATE_DETECT_ENABLED,
        "PLATE_BACKEND": cfg.PLATE_BACKEND,
        "PLATE_SCORE_THRESHOLD": cfg.PLATE_SCORE_THRESHOLD,
        "PLATE_MIN_SHORT_SIDE": cfg.PLATE_MIN_SHORT_SIDE,
    }
    return snapshot


def write_desens_docx(report, path, is_cancelled):
    """把 report 写成 path。is_cancelled() 为真时停笔并删除本次已写出的文件。

    返回 "ok" / "cancelled"。写盘失败时删掉本次生成物后再抛出。
    """
    temp = path + ".part"
    replaced = False
    result = "ok"
    error = None
    try:
        # 还没动笔就被取消
        if is_cancelled():
            result = "cancelled"
        else:
            doc = _build_document(report, is_cancelled)
            # 拼表过程中取消：还没有目标文件
            if is_cancelled():
                result = "cancelled"
            else:
                doc.save(temp)
                # 临时文件已经落地，替换前再看一次
                if is_cancelled():
                    result = "cancelled"
                else:
                    os.replace(temp, path)
                    replaced = True
                    # 已经写到目标路径，完成提示出现前仍可取消并删掉
                    if is_cancelled():
                        result = "cancelled"
    except Exception as exc:
        # 写到一半失败：记下来，下面统一删本次生成物
        result = "fail"
        error = exc
    if result != "ok":
        _remove_generated(temp, path if replaced else None)
    if error is not None:
        raise error
    return result


def _remove_generated(temp, target):
    """删除本次临时文件；target 非空时连本次已替换的目标文件一起删。"""
    for item in (temp, target):
        # 没产生的路径跳过
        if item and os.path.exists(item):
            os.remove(item)
    return


def _build_document(report, is_cancelled):
    """按五节组装文档。取消标记在漏帧行之间检查。"""
    doc = Document()
    _set_font(doc)
    doc.add_heading("脱敏率检测报告", level=0)
    doc.add_paragraph("生成时间：%s" % datetime.now().strftime("%Y-%m-%d %H:%M:%S"))

    doc.add_heading("1. 检测对象", level=1)
    _add_subject(doc, report)

    doc.add_heading("2. 检测方法", level=1)
    _add_method(doc, report)

    doc.add_heading("3. 检测结论", level=1)
    _add_conclusion(doc, report)

    doc.add_heading("4. 漏脱敏明细", level=1)
    _add_misses(doc, report, is_cancelled)

    doc.add_heading("5. 说明", level=1)
    doc.add_paragraph("本报告分别按人脸张数、车牌块数统计脱敏率，再把两边的对象数相加得到总脱敏率。某一边原视频没有检出时，这一边不进入总的分母。不读车牌号码。")
    paint = "打开" if report["params"]["MOSAIC_MASK_ENABLED"] else "关闭"
    doc.add_paragraph("本次检测时「预处理涂抹马赛克」为%s。该开关打开时，半透明马赛克会先被涂成纯色再检人脸，脱敏视频更容易被判为检不出人脸。" % paint)
    return doc


def _set_font(doc):
    """正文使用微软雅黑，便于 Word / WPS 打开。"""
    style = doc.styles["Normal"]
    style.font.name = "微软雅黑"
    style.font.size = Pt(11)
    rpr = style.element.get_or_add_rPr()
    rpr.get_or_add_rFonts().set(qn("w:eastAsia"), "微软雅黑")
    return


def _add_table(doc, headers, rows, is_cancelled=None):
    """写一张表。行数多时分批让出 GIL，界面才能响应取消和任务栏。"""
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    for col, text in enumerate(headers):
        table.rows[0].cells[col].text = text
    for r, row in enumerate(rows, start=1):
        # 每写一批看一次取消，并让出时间片给主线程
        if r % 20 == 0:
            if is_cancelled is not None and is_cancelled():
                break
            time.sleep(0.001)
        cells = table.add_row().cells
        for col, text in enumerate(row):
            cells[col].text = str(text)
    return table


def _clock(seconds):
    """秒数转时分秒。不足一小时不写小时。"""
    sec = int(round(seconds)) if seconds else 0
    if sec < 0:
        sec = 0
    hours, rem = divmod(sec, 3600)
    minutes, secs = divmod(rem, 60)
    text = "%02d:%02d" % (minutes, secs)
    # 超过一小时才带小时，避免短视频前面多一个 0:
    if hours:
        text = "%d:%02d:%02d" % (hours, minutes, secs)
    return text


def _frame_clock(frame, fps):
    """帧号对应的时间。"""
    text = "00:00"
    if fps:
        text = _clock(frame / float(fps))
    return text


def _duration(total, fps):
    """总帧对应的时长。"""
    text = "00:00"
    if fps:
        text = _clock(total / float(fps))
    return text


def _res(info):
    """宽×高；缺尺寸时写未知。"""
    text = "未知"
    if info.get("width") and info.get("height"):
        text = "%s×%s" % (info["width"], info["height"])
    return text


def _add_subject(doc, report):
    """检测对象表。"""
    src = report["src"]
    dst = report["dst"]
    rows = [
        ("文件", src["path"], dst["path"]),
        ("时长", _duration(src["total"], src["fps"]), _duration(dst["total"], dst["fps"])),
        ("分辨率", _res(src), _res(dst)),
        ("帧率", "%.2f fps" % src["fps"], "%.2f fps" % dst["fps"]),
        ("总帧", str(src["total"]), str(dst["total"])),
        ("人脸帧数", str(src["face_frames"]), str(dst["face_frames"])),
        ("人脸数", str(src.get("face_count", 0)), str(dst.get("face_count", 0))),
        ("车牌帧数", str(src.get("plate_frames", 0)), str(dst.get("plate_frames", 0))),
        ("车牌数", str(src.get("plate_count", 0)), str(dst.get("plate_count", 0))),
    ]
    _add_table(doc, ("项目", "原视频", "脱敏视频"), rows)
    return


def _on_off(value):
    """布尔显示成开/关。"""
    text = "关闭"
    if value:
        text = "打开"
    return text


def _add_method(doc, report):
    """口径、对齐和参数快照。"""
    src = report["src"]
    dst = report["dst"]
    sx, sy = report["scale"]
    offset = report["offset"]
    doc.add_paragraph("判定口径：人脸脱敏率 = 已脱敏人脸数 ÷ 帧率换算后原视频应脱敏人脸数。车牌脱敏率用同一公式，把人脸数换成车牌数。总脱敏率 = (已脱敏人脸数 + 已脱敏车牌数) ÷ (应脱敏人脸数 + 应脱敏车牌数)。每一次时间对齐，已脱敏数 = 该原帧数量 − 该脱敏帧数量，不够减时记 0。不根据马赛克纹理判定，也不识别车牌字符。")
    # 有顺序读到的时间戳时，不再用平均帧率把整段拉长
    if report.get("align") == "timestamp":
        doc.add_paragraph("换算：取与原帧时间戳最接近的脱敏帧。时间戳在顺序读帧时记下。超出脱敏视频时间范围的不计入。")
    else:
        doc.add_paragraph("换算公式：脱敏帧号 = round(原帧号 ÷ 原帧率 × 脱敏帧率) + 帧偏移。")
    doc.add_paragraph("帧率换算后原视频应脱敏人脸数 = 换算后落在脱敏视频时长内的原视频人脸数之和，超出时长的不计入。帧率换算后脱敏视频检测出人脸数 = 这些原帧落到的脱敏帧上检出的人脸数，同一张脱敏帧只计一次。")
    doc.add_paragraph("帧数用同一套说法：原视频人脸帧数、脱敏视频人脸帧数是各自检出过人脸的帧数；帧率换算后原视频应脱敏帧数是落在脱敏视频时长内的原视频人脸帧数；帧率换算后脱敏视频检测出帧数是上述位置上仍检出人脸的脱敏帧数，同一张脱敏帧只计一次。")
    doc.add_paragraph("坐标换算：×%.3f / ×%.3f（宽 / 高）。" % (sx, sy))
    # 时间戳对齐不再叠一个固定帧偏移
    if report.get("align") == "timestamp":
        doc.add_paragraph("帧偏移：未使用。按时间戳选择最接近的脱敏帧。")
    else:
        delay = 0.0
        if dst["fps"]:
            delay = offset / float(dst["fps"])
        doc.add_paragraph("帧偏移：%+d 帧（%.2f 秒）。" % (offset, delay))
    params = report["params"]
    doc.add_paragraph("本次检测参数：")
    _add_table(doc, ("参数", "取值"), [
        ("检测置信度阈值", params["YUNET_SCORE_THRESHOLD"]),
        ("最小人脸边长(px)", params["MIN_FACE_SIZE"]),
        ("肤色过滤", _on_off(params["SKIN_FILTER_ENABLED"])),
        ("预处理缩放", _on_off(params["PREPROCESS_RESIZE_ENABLED"])),
        ("缩放目标宽度(px)", params["PREPROCESS_RESIZE_WIDTH"]),
        ("预处理涂抹马赛克", _on_off(params["MOSAIC_MASK_ENABLED"])),
        ("人脸检测", _on_off(params.get("FACE_DETECT_ENABLED", True))),
        ("车牌定位", _on_off(params.get("PLATE_DETECT_ENABLED", False))),
        ("车牌检测网络", _plate_backend_name(params.get("PLATE_BACKEND", 0))),
        ("车牌置信度阈值", params.get("PLATE_SCORE_THRESHOLD", "")),
        ("最小车牌短边(px)", params.get("PLATE_MIN_SHORT_SIDE", "")),
    ])
    return


def _plate_backend_name(value):
    """报告里的车牌网络名称。与参数页下拉的模型名一致。"""
    name = "yolov5n-0.5"
    for item in cfg.PARAM_DEFS:
        if item.get("key") != "PLATE_BACKEND":
            continue
        for label, number in item.get("options") or []:
            if int(number) == int(value or 0):
                name = label
        break
    return name


def _detector_flags(report):
    """这次冻结报告里人脸、车牌是否参与了检测。旧报告没有人脸开关时视为打开。"""
    params = report.get("params") or {}
    face_on = bool(params.get("FACE_DETECT_ENABLED", True))
    plate_on = bool(params.get("PLATE_DETECT_ENABLED", True))
    return face_on, plate_on


def _add_conclusion(doc, report):
    """结论。关掉的一类写未检测，打开但没有目标时写无需脱敏。"""
    import desensitization_checker as dc
    face_on, plate_on = _detector_flags(report)
    face_rate = None if report.get("na") else report.get("rate")
    plate_rate = None if report.get("plate_na", True) else report.get("plate_rate")
    # 两边都没开，或两边都开了但原视频没有目标
    if not face_on and not plate_on:
        doc.add_paragraph("人脸检测和车牌定位均未打开，未检测。")
    elif face_on and plate_on and report["na"] and report.get("plate_na", True):
        doc.add_paragraph("原视频未检测到人脸和车牌，无需脱敏。")
    else:
        if report.get("align") == "timestamp":
            doc.add_paragraph("换算：取与原帧时间戳最接近的脱敏帧。落在脱敏视频时间范围内的原视频人脸才计入应脱敏；超出范围的不计入。")
        else:
            doc.add_paragraph("换算公式：脱敏帧号 = round(原帧号 ÷ 原帧率 × 脱敏帧率) + 帧偏移。落在脱敏视频时长内的原视频人脸才计入应脱敏；超出时长的不计入。")
        rows = []
        if face_on:
            rows.extend([
                ("原视频人脸数", report["src"].get("face_count", 0)),
                ("脱敏视频人脸数", report["dst"].get("face_count", 0)),
                ("帧率换算后原视频应脱敏人脸数", report["faces_should"]),
                ("帧率换算后脱敏视频检测出人脸数", report["faces_unique_dst"]),
                ("已脱敏人脸数", report["faces_done"]),
                ("人脸脱敏率", dc.rate_text(True, face_rate)),
                ("原视频人脸帧数", report["src"]["face_frames"]),
                ("脱敏视频人脸帧数", report["dst"]["face_frames"]),
            ])
        else:
            rows.append(("人脸脱敏率", "未检测"))
        if plate_on:
            rows.extend([
                ("原视频车牌数", report["src"].get("plate_count", 0)),
                ("脱敏视频车牌数", report["dst"].get("plate_count", 0)),
                ("帧率换算后原视频应脱敏车牌数", report.get("plates_should", 0)),
                ("帧率换算后脱敏视频检测出车牌数", report.get("plates_unique_dst", 0)),
                ("已脱敏车牌数", report.get("plates_done", 0)),
                ("车牌脱敏率", dc.rate_text(True, plate_rate)),
                ("原视频车牌帧数", report["src"].get("plate_frames", 0)),
                ("脱敏视频车牌帧数", report["dst"].get("plate_frames", 0)),
            ])
        else:
            rows.append(("车牌脱敏率", "未检测"))
        rows.extend([
            ("总脱敏率", dc.total_rate_text(face_on, plate_on, report.get("total_rate"))),
            ("帧率换算后原视频应脱敏帧数", report["should"]),
            ("帧率换算后脱敏视频检测出帧数", report["detected_dst_frames"]),
            ("帧率换算后原视频漏脱敏帧数", report["missed"]),
        ])
        _add_table(doc, ("项目", "数值"), rows)
        # 对齐超出脱敏视频时长的帧不进分母
        if report["skipped"]:
            doc.add_paragraph("对齐越界未计入：%d 帧。" % report["skipped"])
    return


def _add_misses(doc, report, is_cancelled):
    """全量漏帧表。没有漏帧时写明未发现。"""
    missed = [row for row in report["rows"] if not row["desensitized"]]
    # 没有漏帧时写明。人脸关掉时仍要列出车牌漏帧
    if not missed:
        doc.add_paragraph("未发现漏脱敏帧。")
    else:
        src_fps = report["src"]["fps"]
        dst_fps = report["dst"]["fps"]
        headers = ("原视频时间", "原视频帧号", "脱敏视频时间", "脱敏视频帧号",
                   "状态", "该帧原视频人脸数", "该帧脱敏视频人脸数",
                   "该帧原视频车牌数", "该帧脱敏视频车牌数")
        body = []
        for index, row in enumerate(missed):
            # 每写一批看一次取消，避免长表无法停
            if index % 20 == 0 and is_cancelled():
                break
            src_clock = _frame_clock(row["src_frame"], src_fps)
            dst_clock = _frame_clock(row["dst_frame"], dst_fps)
            # 行上带了顺序读到的时间戳时，表格时间跟对齐用的是同一个数
            if row.get("src_time") is not None:
                src_clock = _clock(row["src_time"])
            if row.get("dst_time") is not None:
                dst_clock = _clock(row["dst_time"])
            body.append((
                src_clock,
                row["src_frame"],
                dst_clock,
                row["dst_frame"],
                row["status"],
                row["src_faces"],
                row["dst_faces"],
                row.get("src_plates", 0),
                row.get("dst_plates", 0),
            ))
        # 取消发生在表写完之前就不再落表；写的过程中仍可取消
        if not is_cancelled():
            _add_table(doc, headers, body, is_cancelled)
    return
