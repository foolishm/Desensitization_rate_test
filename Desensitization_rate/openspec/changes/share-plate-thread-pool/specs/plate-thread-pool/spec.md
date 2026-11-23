## ADDED Requirements

### Requirement: Plate inference runs on the calling worker

每个车牌检测会话的 intra-op 线程数和 inter-op 线程数必须都是 1。推理必须在调用 `session.run` 的那条线程上完成，不得按整机核数另开算子线程，也不得再建立一套与人脸工作线程数相同的车牌线程池。

#### Scenario: A session does not take all cores

- **WHEN** 创建一个 `PlateDetector` 并对其一帧调用定位
- **THEN** 该会话的 intra-op 与 inter-op 线程数都是 1

#### Scenario: Mixed face and plate frames stay within the worker budget

- **WHEN** 共享执行器里一部分工作线程正在做人脸检测，另一部分正在做车牌定位
- **THEN** 这两部分占用的计算线程数之和不超过该执行器的工作线程数

### Requirement: Both videos share one face thread pool

原视频和脱敏视频的人脸分析必须共用进程内一个 `ThreadPoolExecutor`。工作线程数必须为 `min(6, max(1, 核数 - 2))`。两路同时分析时不得再各建一个执行器。一路分析结束不得关闭这个执行器，也不得释放另一路仍在使用的 YuNet 会话。

每路视频必须各自保留马赛克是否涂抹、马赛克档位锁定，以及按自己的帧号顺序吐出结果。

#### Scenario: Second video joins the existing executor

- **WHEN** 原视频的预处理仍在进行，并且开始脱敏视频的预处理
- **THEN** 脱敏视频的帧投进已经存在的那个执行器，进程内仍只有这一个分析用 `ThreadPoolExecutor`

#### Scenario: One video finishing leaves the pool running

- **WHEN** 两路都在分析，并且其中一路被重新导入或分析结束
- **THEN** 共享执行器继续为另一路工作，该路已提交的帧仍能按原顺序取回

#### Scenario: Mosaic lock stays per video

- **WHEN** 脱敏视频已经锁定某一种马赛克，并且原视频同时在分析
- **THEN** 原视频不套用脱敏视频的锁定档位

### Requirement: Face detection stays on the frame pool

人脸检测必须在上述共享执行器的工作线程上执行，OpenCV 在有分析运行期间必须保持单线程。本变更不得把 YuNet 会话并进 onnxruntime 全局线程池。界面主线程、托盘循环、播放和跳转解码不得改投这个执行器。

#### Scenario: A frame still runs face then plate

- **WHEN** 预处理分析一帧且车牌定位开着
- **THEN** 该帧先在共享执行器的工作线程上完成人脸检测，再在同一条工作线程上完成车牌定位

### Requirement: Plate results stay the same

共用线程池不得改变车牌框的坐标、条数或置信度取舍，也不得改变人脸框和人脸、车牌、总脱敏率的计算。

#### Scenario: Same frame yields the same plate boxes

- **WHEN** 用同一帧、同一置信度阈值分别在限制线程之前和之后做车牌定位
- **THEN** 返回的车牌框列表一致
