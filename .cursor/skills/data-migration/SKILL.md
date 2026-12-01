---
name: data-migration
description: >-
  数据迁移：把 plate_data_tool/dataset 里新采集的车牌标注缩放到 640×360，再按比例并入
  plate_score_net 的训练集和验证集。在用户说数据迁移、data-migration、采集数据、标注数据、
  并入训练集、并入验证集、按比例划分、缩放到 640 时使用。不重抽已经分好的帧，不删除 CRPD，
  不启动训练。
---

# 数据迁移

只运行本技能自带的脚本，不要另写一套划分。脚本路径相对于仓库根目录：

`.cursor/skills/data-migration/scripts/merge_split.py`

用 `plate_data_tool/plate_score_net/.venv/Scripts/python.exe` 执行。用户没说比例时用 `9:1`。说了别的比例就改 `--ratio`，格式是 `训练集:验证集`，例如 `8:2`。

```text
plate_data_tool/plate_score_net/.venv/Scripts/python.exe .cursor/skills/data-migration/scripts/merge_split.py --ratio 9:1
```

跑完把脚本打印的数量告诉用户。不要接着运行 `plate_data_tool/plate_score_net/train.py`，除非用户明确要求开始训练。不要运行 `plate_data_tool/plate_score_net/prepare_crpd640.py`，它会删掉整个训练目录。

## 脚本会做的事

- 只读 `plate_data_tool/dataset` 的原图和标签。标签是 13 列、坐标已经是 0 到 1，原文照抄。空标签是负样本。
- 宽于 640 的图用 `INTER_AREA` 缩到宽 640，不放大。缩完必须正好是 640×360 才写入。文件名加 `_w640`。
- 正样本和负样本分开打乱（种子 0）。验证集张数是 `张数 × 验证份数 / (训练份数 + 验证份数)` 的整数除法，其余进训练集。
- 训练目录里已经只有 `_w640`、没有原图或其他宽度的帧，保持原来的训练或验证划分。标签文本和采集目录不一致时只改标签。
- 标注工具重新导出时会在同一划分写下原图、`_w640` 和其他宽度。`_w640` 的创建时间更早，说明这张以前就分过：留在当前划分，刷新图片和标签，删掉其他宽度。创建时间和那些副本一样新的，算这批新增，参加本次比例划分。
- 名字对不上采集帧的文件一律不动，CRPD 因此不会被删也不会被重抽。
