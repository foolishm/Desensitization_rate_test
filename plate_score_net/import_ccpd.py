# -*- coding: utf-8 -*-
"""把 CCPD 文件名里的车牌框写成 13 列标签，挂进 train_data，然后开始训练。

原图不复制第二份，同一块盘上用硬链接。
CCPD2020 用自带的 train / val，test 不写入。
CCPD2019 这份压缩包没有验证划分，文件名哈希百分之一进验证集。
"""

import os
import shutil
import subprocess
import sys
import zipfile

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "plate_data_tool"))

import annotate


_ROOT = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_ROOT)
_TRAIN = os.path.join(_ROOT, "train_data")
_GREEN = os.path.join(_REPO, "CCPD2020", "ccpd_green")
_ZIP = os.path.join(_REPO, "datasets", "CCPD", "ccpd2019train.zip")
_EXTRACT = os.path.join(_REPO, "datasets", "CCPD", "ccpd2019")
_URL = "https://hf-mirror.com/datasets/okita-souji/ccpd2019train/resolve/main/train.zip"
_SAMPLE = "025-95_113-154&383_386&473-386&473_177&454_154&383_363&402-0_0_22_27_27_33_16-37-15.jpg"
_SAMPLE_LINE = (
    "0 0.375000 0.368966 0.322222 0.077586 "
    "0.213889 0.330172 0.504167 0.346552 "
    "0.536111 0.407759 0.245833 0.391379"
)


def _points(name):
    """文件名第 4 段是四个顶点。解析失败返回 None。"""
    fields = os.path.splitext(name)[0].split("-")
    points = None
    if len(fields) >= 4:
        parsed = []
        for part in fields[3].split("_"):
            pair = part.split("&")
            if len(pair) == 2 and pair[0].isdigit() and pair[1].isdigit():
                parsed.append((float(pair[0]), float(pair[1])))
        if len(parsed) == 4:
            points = parsed
    return points


def _jpeg_size(path):
    """只读 JPEG 头里的宽高，不解码整张图。"""
    width = 0
    height = 0
    with open(path, "rb") as handle:
        if handle.read(2) == b"\xff\xd8":
            marker = handle.read(1)
            while marker:
                if marker != b"\xff":
                    marker = handle.read(1)
                    continue
                kind = handle.read(1)
                while kind == b"\xff":
                    kind = handle.read(1)
                if kind in (b"\xd8", b"\xd9", b"\x00") or kind == b"":
                    marker = handle.read(1)
                    continue
                # 无长度的重启标记
                if b"\xd0" <= kind <= b"\xd7" or kind == b"\x01":
                    marker = handle.read(1)
                    continue
                size_bytes = handle.read(2)
                if len(size_bytes) < 2:
                    break
                size = int.from_bytes(size_bytes, "big")
                if size < 2:
                    break
                if kind in (b"\xc0", b"\xc1", b"\xc2"):
                    payload = handle.read(5)
                    if len(payload) == 5:
                        height = int.from_bytes(payload[1:3], "big")
                        width = int.from_bytes(payload[3:5], "big")
                    break
                handle.seek(size - 2, os.SEEK_CUR)
                marker = handle.read(1)
    return width, height


def _label_text(width, height, points):
    """13 列标签，末尾带换行。没有有效框时是空字符串。"""
    lines = annotate.label_lines(width, height, [points])
    text = "\n".join(lines)
    if text:
        text += "\n"
    return text


def _bucket(name):
    """稳定地把文件名分到 0–99，不使用会随进程变化的 hash()。"""
    total = 0
    for char in name:
        total = (total * 131 + ord(char)) % 1000003
    return total % 100


def _split_for(path):
    """官方目录优先。test 不进入训练。没有划分时百分之一做验证。"""
    found = ""
    for part in os.path.normpath(path).split(os.sep):
        lower = part.lower()
        if lower == "test":
            found = "test"
        elif lower in ("val", "valid", "validation"):
            found = "val"
        elif lower == "train":
            found = "train"
    chosen = None
    if found == "train":
        chosen = "train"
    elif found == "val":
        chosen = "val"
    elif found == "":
        chosen = "val" if _bucket(os.path.basename(path)) == 0 else "train"
    return chosen


def _image_ready(src, dest):
    """目标已是同一文件，或新建硬链接。不能覆盖已有的别的文件。"""
    ready = False
    if os.path.isfile(dest):
        ready = os.path.samefile(src, dest)
    else:
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        try:
            os.link(src, dest)
            ready = True
        except OSError:
            shutil.copyfile(src, dest)
            ready = os.path.isfile(dest)
    return ready


def _import_one(src, split, counts):
    """写入一张图的链接和标签。失败只计数。"""
    name = os.path.basename(src)
    stem, _ext = os.path.splitext(name)
    image_dest = os.path.join(_TRAIN, "images", split, name)
    label_dest = os.path.join(_TRAIN, "labels", split, stem + ".txt")
    points = _points(name)
    width, height = (0, 0)
    if points is not None:
        width, height = _jpeg_size(src)
    text = ""
    if width > 0 and height > 0 and points is not None:
        text = _label_text(width, height, points)
    if text and _image_ready(src, image_dest):
        os.makedirs(os.path.dirname(label_dest), exist_ok=True)
        with open(label_dest, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
        counts[split] += 1
    else:
        counts["bad"] += 1
    return


def _import_tree(root, counts):
    """遍历一个目录里的 jpg。"""
    if os.path.isdir(root):
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames.sort()
            for name in sorted(filenames):
                if not name.lower().endswith(".jpg"):
                    continue
                src = os.path.join(dirpath, name)
                split = _split_for(src)
                if split is None:
                    counts["skip"] += 1
                else:
                    _import_one(src, split, counts)
                    done = counts["train"] + counts["val"] + counts["bad"] + counts["skip"]
                    if done % 2000 == 0:
                        print("imported %d" % done, flush=True)
    return


def _pk(path):
    """文件开头是不是 zip。"""
    ok = False
    if os.path.isfile(path):
        with open(path, "rb") as handle:
            ok = handle.read(2) == b"PK"
    return ok


def _ensure_zip():
    """下完 CCPD2019 训练集压缩包。开头损坏的半截文件删掉重下。"""
    os.makedirs(os.path.dirname(_ZIP), exist_ok=True)
    if os.path.isfile(_ZIP) and not _pk(_ZIP):
        os.remove(_ZIP)
    ready = zipfile.is_zipfile(_ZIP)
    attempt = 0
    while attempt < 3 and not ready:
        print("download %s" % _URL, flush=True)
        code = subprocess.call([
            "curl.exe", "-L", "--fail", "--retry", "20", "--retry-delay", "5",
            "-C", "-", "--output", _ZIP, _URL,
        ])
        ready = zipfile.is_zipfile(_ZIP)
        print("curl %s  zip %s" % (code, ready), flush=True)
        attempt += 1
    return ready


def _extract():
    """解压到 datasets/CCPD/ccpd2019。已经解压过则跳过。"""
    marker = os.path.join(_EXTRACT, ".extracted")
    if not os.path.isfile(marker):
        os.makedirs(_EXTRACT, exist_ok=True)
        print("extract %s" % _ZIP, flush=True)
        with zipfile.ZipFile(_ZIP) as archive:
            archive.extractall(_EXTRACT)
        with open(marker, "w", encoding="utf-8") as handle:
            handle.write("ok\n")
    return


def _train():
    """沿用现有 train.py，从 best.pt 接着训。"""
    python = os.path.join(_ROOT, ".venv", "Scripts", "python.exe")
    code = subprocess.call([python, "-u", "train.py"], cwd=_ROOT)
    print("train exit %s" % code, flush=True)
    return


def main():
    counts = {"train": 0, "val": 0, "bad": 0, "skip": 0}
    got = _label_text(720, 1160, _points(_SAMPLE)).strip()
    if got != _SAMPLE_LINE:
        print("sample label mismatch", flush=True)
        print(got, flush=True)
    else:
        zip_ok = _ensure_zip()
        print("ccpd2019 zip %s" % zip_ok, flush=True)
        # 压缩包没下完就不整理、不开训，避免只用到一半数据
        if zip_ok:
            _extract()
            _import_tree(_EXTRACT, counts)
            if os.path.isdir(_GREEN):
                _import_tree(_GREEN, counts)
            else:
                print("missing %s" % _GREEN, flush=True)
            print(
                "done train %d  val %d  bad %d  skip %d" % (
                    counts["train"], counts["val"], counts["bad"], counts["skip"]),
                flush=True)
            if counts["train"] > 0:
                _train()
    return


if __name__ == "__main__":
    main()
