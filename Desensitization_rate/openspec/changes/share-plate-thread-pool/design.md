## Context

`FrameAnalyzerPool` 用 `ThreadPoolExecutor` 并行分析帧，工作线程数是 `min(6, 核数 - 2)`。池子启动时 `cv2.setNumThreads(1)`，YuNet 不再按核数开线程。

车牌定位在 `PlateDetector` 里用 onnxruntime 1.23.2 加载 `y5fu_320x_sim.onnx`。`InferenceSession` 使用默认 `SessionOptions`：`use_per_session_threads` 为真，`intra_op_num_threads` 为 0（按整机核数）。每个工作线程各建一个会话，预览第 0 帧还会再建一个。两路视频是两个池子，会话数再乘二。

人脸和车牌已经在同一个 `_task` 里顺序执行。多出来的是每个车牌会话自己的算子线程池，不是又一套帧级线程池。YuNet 属于 OpenCV，不能并进 onnxruntime 的池。

## Goals / Non-Goals

**Goals:**

- 同时占用 CPU 的分析线程只有一份，大小为 `min(6, max(1, 核数 - 2))`，给界面、播放和解码留出约 2 个核。
- 原视频和脱敏视频的人脸分析共用一个 `ThreadPoolExecutor`。
- 车牌推理的 intra-op、inter-op 都是 1，算在调用它的工作线程上。
- 车牌框和三条脱敏率的结果不变，只改变并行度。

**Non-Goals:**

- 不把 YuNet 改到 onnxruntime 上跑。
- 不把界面主线程、托盘循环、播放和跳转解码投进分析池。
- 不把车牌改成抽帧，也不把单路分析的工作线程数改小。
- 不改模型、阈值、马赛克开关。

## Decisions

1. 车牌会话在 `SessionOptions` 上把 `intra_op_num_threads` 和 `inter_op_num_threads` 都设为 1。一帧里先人脸、再车牌，车牌这段就占当前工作线程。不同帧有的还在 YuNet、有的已经在 `session.run` 时，占用仍是工作线程数，不会变成两份相加。

   不用 `set_global_thread_pool_sizes` 再做一个和人脸池一样大的车牌池。那样一份工作线程在跑 YuNet 时，另一份已经在跑车牌的帧会把车牌池的全部线程占满，8 核上大约是 6 + 6。

2. 人脸执行器做成进程内一个，由两路 `_preprocess_video` 共用，大小与现在的 `default_workers()` 相同。`with_mosaic`、`_style`、`_hits` 和每路的 `pending` 顺序队列仍按视频分开：原视频不做马赛克，脱敏视频的档位锁定不能写到原视频上。同一工作线程上的 YuNet 会话和车牌会话可以复用。一路 `close` 只结束这一路的投递，不 `shutdown` 共享执行器，也不释放另一路还在用的检测器。OpenCV 单线程在这个共享池创建时进入、进程里不再有分析在跑时退出。

## Risks / Trade-offs

- [车牌单帧不再吃满所有核，整段预处理墙钟时间变长] → 并行度改由人脸那一个池决定。框的内容不因此改变。
- [两路同时分析时抢这一个执行器] → 工作线程数仍是一份，机器保持可操作，总完成时间变长。
- [预览在界面线程调用车牌会话] → 该会话也是 1 个 intra-op 线程，只占界面线程这一次调用，不按核数扩展。

## Migration Plan

改 `PlateDetector` 的会话线程数，并把两路预处理改成共用一个执行器。不改配置格式，也不改已保存的框。回退时恢复每路一个 `ThreadPoolExecutor`，以及默认 `InferenceSession` 构造。

## Open Questions

无。会话的 `intra_op_num_threads` 在当前 onnxruntime 1.23.2 的 `SessionOptions` 上可用。
