## Why

导入视频后整机会卡住。预处理池里每个工作线程各建一个车牌检测会话，onnxruntime 默认按整机核数再开算子线程，线程数变成「工作线程 × 核数」。原视频和脱敏视频各有一个池子时还会再翻一倍。

## What Changes

- 车牌会话的 intra-op 和 inter-op 都固定为 1，推理落在调用它的那条工作线程上，不再按核数另开线程，也不再做一个和人脸池一样大的车牌池。
- 原视频和脱敏视频的人脸分析收成进程内一个 `ThreadPoolExecutor`，工作线程数仍是 `min(6, 核数 - 2)`。两路同时分析时共用它，不再各建一个池。同时在算的线程只有这一份。
- 每路视频仍各自保留马赛克档位锁定和按帧号顺序吐出结果。一路结束不得关掉这个池。
- 人脸在这个池的工作线程上跑，OpenCV 继续保持单线程。YuNet 不并进 onnxruntime 的池。
- 界面主线程、托盘循环、播放和跳转解码仍用各自的线程，不投进这个池。
- 不改车牌框、人脸框、三条脱敏率的口径，也不改马赛克开关。

## Capabilities

### New Capabilities

- `plate-thread-pool`: 车牌推理落在人脸分析那一个 `ThreadPoolExecutor` 的工作线程上；原视频与脱敏视频共用这个执行器。

### Modified Capabilities

## Impact

- `app/detect/plate.py`：创建 `InferenceSession` 时把 intra-op、inter-op 都设为 1。
- `app/detect/analyze.py`、`app/ui/desens.py`：两路预处理共用一个 `ThreadPoolExecutor`。
- 预览现场检测若在界面线程调用车牌会话，也只占用那一条线程，不按核数扩展。
- 依赖仍是现有 onnxruntime 1.23.2，不新增包。
- 人脸检测、马赛克、脱敏率公式不变。
