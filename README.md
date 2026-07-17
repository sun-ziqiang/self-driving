# TensorRT Self-Driving Multi-Task Perception Optimization

基于 C++ / OpenCV / TensorRT 的自动驾驶多任务感知工程化优化项目。项目集成目标检测、道路分割、单目深度估计和车道线检测四个感知任务，并围绕真实部署中的配置化、性能观测、异步 IO 和任务模块化做了改造。

## 优化内容

- 配置化部署：支持通过命令行配置输入/输出、GPU、warmup、最大处理帧数、检测阈值、NMS 阈值等参数。
- 任务模块化：支持 `--disable-det`、`--disable-road`、`--disable-depth`、`--disable-lane` 按需关闭感知任务。
- 异步视频写盘：将推理主线程与视频编码写盘线程解耦，使用有界队列进行背压控制。
- 实时丢帧策略：支持 `--drop-oldest`，当写盘队列堆积时丢弃旧帧保障实时性。
- 分阶段性能统计：输出 read、process_frame、output_submit、loop_total、writer_thread 的 avg / P50 / P90 / P99 / FPS。
- 基线保留：`original_baseline/main.cpp.original` 保留优化前入口，便于对比。

## 实测结果

测试环境：

- GPU: NVIDIA GeForce RTX 3090
- Input: 640x360, 30 FPS, 863 frames
- Output: 1280x540
- Warmup: 20 frames

| Mode | loop_total | FPS | output_submit | Wall time |
| --- | ---: | ---: | ---: | ---: |
| Sync write baseline | 27.067 ms | 36.95 FPS | 11.144 ms | 25.43 s |
| Async bounded writer | 16.372 ms | 61.08 FPS | 0.009 ms | 16.22 s |

优化收益：

- 主循环 FPS：36.95 -> 61.08，提升约 65.3%
- 主循环单帧耗时：27.07 ms -> 16.37 ms，降低约 39.5%
- 写盘阻塞：11.14 ms -> 0.009 ms，基本消除主线程 IO 阻塞
- 异步写盘完整输出 863 帧，0 丢帧

Benchmark 日志：

- `workspace/bench_sync_full.log`
- `workspace/bench_async_full.log`

## Usage

默认异步写盘：

```bash
cd workspace
./pro --output output_async_full.mp4
```

同步写盘基线：

```bash
cd workspace
./pro --sync-write --output output_sync_full.mp4
```

任务开关示例：

```bash
cd workspace
./pro --disable-depth --disable-road --max-frames 100
```

参数说明：

```bash
./pro --help
```

## Repository Notes

大体积文件未纳入 Git：

- TensorRT engine: `*.trtmodel`
- ONNX models: `*.onnx`
- model downloads
- local dependencies
- generated videos
- frame dumps

如需运行，请按本地环境准备 TensorRT、CUDA、OpenCV 依赖和模型文件。
