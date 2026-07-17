
// tensorRT include
// 编译 TensorRT engine 时会用到的核心 TensorRT 头文件。
#include <NvInfer.h>

// 推理阶段反序列化和执行 TensorRT engine 时会用到的运行时头文件。
#include <NvInferRuntime.h>

// CUDA Runtime 头文件，提供 cudaStream、cudaMemcpy、设备管理等 API。
#include <cuda_runtime.h>

// C 标准库头文件，提供 printf 风格函数等能力。
#include <stdio.h>
// 数学函数头文件，这里主要使用 fabs 计算绝对值。
#include <math.h>

#include <cstdlib>
#include <iostream>              // C++ 输入输出流。
#include <fstream>               // 文件流，当前文件中未直接使用，但通常用于读写文件。
#include <vector>                // std::vector 容器。
#include <memory>                // std::shared_ptr 智能指针。
#include <functional>            // std::function，当前文件中未直接使用。
#include <chrono>                // 统计端到端推理耗时。
#include <algorithm>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <sstream>
#include <thread>
#include <unistd.h>              // Linux 下的 access 函数，用于判断文件是否可读。
#include <opencv2/core.hpp>      // OpenCV 核心类型，例如 cv::Mat、cv::Scalar、cv::Rect。
#include <opencv2/imgcodecs.hpp> // OpenCV 图片读写，例如 cv::imread、cv::imwrite。
#include <opencv2/imgproc.hpp>   // OpenCV 图像处理，例如 resize、rectangle、putText、applyColorMap。
#include <opencv2/videoio.hpp>   // OpenCV 视频读写，例如 VideoCapture、VideoWriter。

#include <common/ilogger.hpp>     // 项目日志宏，例如 INFO、INFOE。
#include <builder/trt_builder.hpp> // TRT::compile，用于 ONNX -> TensorRT engine。
#include <app-yolo/yolo.hpp>       // YOLO 目标检测模块接口。
#include <app-road/road.hpp>       // 道路分割模块接口。
#include <app-ldrn/ldrn.hpp>       // LDRN 深度估计模块接口。
#include <app-lane/lane.hpp>       // 车道线检测模块接口。

using namespace std;              // 省略 std:: 前缀，后续可直接写 string、vector、shared_ptr。

// COCO 数据集 80 类标签，YOLO 输出的 class_label 会作为下标访问这个数组。
static const char* cocolabels[] = {
    "person", "bicycle", "car", "motorcycle", "airplane",                         // 0-4 类。
    "bus", "train", "truck", "boat", "traffic light", "fire hydrant",              // 5-10 类。
    "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse",          // 11-17 类。
    "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",            // 18-24 类。
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis",                  // 25-30 类。
    "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",          // 31-35 类。
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass",            // 36-40 类。
    "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich",        // 41-48 类。
    "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake",           // 49-55 类。
    "chair", "couch", "potted plant", "bed", "dining table", "toilet", "tv",       // 56-62 类。
    "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave",            // 63-68 类。
    "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase",            // 69-75 类。
    "scissors", "teddy bear", "hair drier", "toothbrush"                           // 76-79 类。
};

struct AppConfig{
    string input = "4k-tokyo-drive-thru-ikebukuro.mp4";
    string output = "output.mp4";
    int gpu = 0;
    int warmup = 20;
    int max_frames = 0;
    int queue_size = 8;
    bool async_write = true;
    bool drop_oldest = false;
    bool enable_det = true;
    bool enable_road = true;
    bool enable_depth = true;
    bool enable_lane = true;
    float confidence = 0.25f;
    float nms = 0.45f;
};

struct StageStats{
    string name;
    vector<double> values;

    explicit StageStats(const string& name = ""): name(name) {}

    void add(double value){
        values.push_back(value);
    }

    double avg() const{
        if(values.empty()) return 0.0;
        double sum = 0.0;
        for(double value : values) sum += value;
        return sum / values.size();
    }

    double percentile(double ratio) const{
        if(values.empty()) return 0.0;
        vector<double> sorted = values;
        sort(sorted.begin(), sorted.end());
        size_t index = static_cast<size_t>((sorted.size() - 1) * ratio + 0.5);
        if(index >= sorted.size()) index = sorted.size() - 1;
        return sorted[index];
    }

    void report() const{
        INFO("Benchmark %-16s count=%d avg=%.3f ms p50=%.3f ms p90=%.3f ms p99=%.3f ms fps=%.2f",
            name.c_str(), (int)values.size(), avg(), percentile(0.50), percentile(0.90), percentile(0.99),
            avg() > 0.0 ? 1000.0 / avg() : 0.0);
    }
};

struct BenchmarkStats{
    StageStats read{"read"};
    StageStats process{"process_frame"};
    StageStats output{"output_submit"};
    StageStats total{"loop_total"};

    void report() const{
        read.report();
        process.report();
        output.report();
        total.report();
    }
};

static double elapsed_ms(const std::chrono::steady_clock::time_point& start,
                         const std::chrono::steady_clock::time_point& end){
    return std::chrono::duration<double, std::milli>(end - start).count();
}

static void print_usage(const char* app){
    printf("Usage: %s [options]\n", app);
    printf("  --input PATH              Input video path, default: 4k-tokyo-drive-thru-ikebukuro.mp4\n");
    printf("  --output PATH             Output video path, default: output.mp4\n");
    printf("  --gpu ID                  GPU id, default: 0\n");
    printf("  --warmup N                Warmup frames skipped in benchmark, default: 20\n");
    printf("  --max-frames N            Stop after N frames, default: all\n");
    printf("  --queue-size N            Async writer bounded queue size, default: 8\n");
    printf("  --sync-write              Write video in main loop\n");
    printf("  --drop-oldest             Drop oldest frame when async queue is full\n");
    printf("  --disable-det|road|depth|lane\n");
    printf("  --conf VALUE              Detection confidence threshold, default: 0.25\n");
    printf("  --nms VALUE               NMS threshold, default: 0.45\n");
}

static bool parse_int(const char* text, int& value){
    char* end = nullptr;
    long parsed = strtol(text, &end, 10);
    if(end == text || *end != '\0') return false;
    value = static_cast<int>(parsed);
    return true;
}

static bool parse_float(const char* text, float& value){
    char* end = nullptr;
    float parsed = strtof(text, &end);
    if(end == text || *end != '\0') return false;
    value = parsed;
    return true;
}

static bool parse_args(int argc, char** argv, AppConfig& cfg){
    for(int i = 1; i < argc; ++i){
        string arg = argv[i];
        auto need_value = [&](const char* name)->const char*{
            if(i + 1 >= argc){
                INFOE("Missing value for %s", name);
                return nullptr;
            }
            return argv[++i];
        };

        if(arg == "--help" || arg == "-h"){
            print_usage(argv[0]);
            return false;
        }else if(arg == "--input"){
            const char* value = need_value("--input"); if(!value) return false;
            cfg.input = value;
        }else if(arg == "--output"){
            const char* value = need_value("--output"); if(!value) return false;
            cfg.output = value;
        }else if(arg == "--gpu"){
            const char* value = need_value("--gpu"); if(!value || !parse_int(value, cfg.gpu)) return false;
        }else if(arg == "--warmup"){
            const char* value = need_value("--warmup"); if(!value || !parse_int(value, cfg.warmup)) return false;
        }else if(arg == "--max-frames"){
            const char* value = need_value("--max-frames"); if(!value || !parse_int(value, cfg.max_frames)) return false;
        }else if(arg == "--queue-size"){
            const char* value = need_value("--queue-size"); if(!value || !parse_int(value, cfg.queue_size)) return false;
        }else if(arg == "--conf"){
            const char* value = need_value("--conf"); if(!value || !parse_float(value, cfg.confidence)) return false;
        }else if(arg == "--nms"){
            const char* value = need_value("--nms"); if(!value || !parse_float(value, cfg.nms)) return false;
        }else if(arg == "--sync-write"){
            cfg.async_write = false;
        }else if(arg == "--drop-oldest"){
            cfg.drop_oldest = true;
        }else if(arg == "--disable-det"){
            cfg.enable_det = false;
        }else if(arg == "--disable-road"){
            cfg.enable_road = false;
        }else if(arg == "--disable-depth"){
            cfg.enable_depth = false;
        }else if(arg == "--disable-lane"){
            cfg.enable_lane = false;
        }else{
            INFOE("Unknown argument: %s", arg.c_str());
            print_usage(argv[0]);
            return false;
        }
    }
    cfg.warmup = std::max(0, cfg.warmup);
    cfg.queue_size = std::max(1, cfg.queue_size);
    return true;
}

class AsyncVideoWriter{
public:
    AsyncVideoWriter(const string& output, int fourcc, double fps, const cv::Size& size,
                     int queue_size, bool drop_oldest)
        : capacity_(queue_size), drop_oldest_(drop_oldest){
        writer_.open(output, fourcc, fps, size);
    }

    bool is_opened() const{
        return writer_.isOpened();
    }

    void start(){
        worker_ = std::thread(&AsyncVideoWriter::run, this);
    }

    void push(cv::Mat frame){
        std::unique_lock<std::mutex> lock(mutex_);
        if(drop_oldest_){
            if(queue_.size() >= capacity_){
                queue_.pop_front();
                dropped_++;
            }
        }else{
            not_full_.wait(lock, [&](){ return queue_.size() < capacity_ || stopped_; });
        }
        if(stopped_) return;
        queue_.push_back(std::move(frame));
        not_empty_.notify_one();
    }

    void stop(){
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stopped_ = true;
        }
        not_empty_.notify_all();
        not_full_.notify_all();
        if(worker_.joinable()) worker_.join();
        writer_.release();
    }

    int written() const{
        return written_;
    }

    int dropped() const{
        return dropped_;
    }

    const StageStats& write_stats() const{
        return write_stats_;
    }

private:
    void run(){
        while(true){
            cv::Mat frame;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                not_empty_.wait(lock, [&](){ return stopped_ || !queue_.empty(); });
                if(queue_.empty()){
                    if(stopped_) break;
                    continue;
                }
                frame = std::move(queue_.front());
                queue_.pop_front();
                not_full_.notify_one();
            }

            auto t0 = std::chrono::steady_clock::now();
            writer_.write(frame);
            auto t1 = std::chrono::steady_clock::now();
            write_stats_.add(elapsed_ms(t0, t1));
            written_++;
        }
    }

private:
    cv::VideoWriter writer_;
    std::deque<cv::Mat> queue_;
    size_t capacity_ = 8;
    bool drop_oldest_ = false;
    bool stopped_ = false;
    int written_ = 0;
    int dropped_ = 0;
    StageStats write_stats_{"writer_thread"};
    std::mutex mutex_;
    std::condition_variable not_empty_;
    std::condition_variable not_full_;
    std::thread worker_;
};

// 判断指定路径的文件是否存在且当前进程可读。
static bool exists(const string& path){

#ifdef _WIN32
    // Windows 下用 PathFileExistsA 判断路径是否存在。
    return ::PathFileExistsA(path.c_str());
#else
    // Linux 下用 access(path, R_OK) 判断文件是否有读权限。
    return access(path.c_str(), R_OK) == 0;
#endif
}

// 检查运行目录里的 TensorRT engine 是否存在；不存在就从 ONNX 编译生成。
static bool build_model(const AppConfig& cfg){

    // 累积每一个模型编译结果；只要有一个失败，success 就会变成 false。
    bool success = true;

    // 如果 YOLOv5 的 TensorRT engine 不存在，就从 yolov5s.onnx 编译生成。
    if(cfg.enable_det && !exists("yolov5s.trtmodel"))
        // FP32 表示使用单精度浮点；5 表示构建时设置的最大 batch size。
        success = success && TRT::compile(TRT::Mode::FP32, 5, "yolov5s.onnx", "yolov5s.trtmodel");

    // 如果道路分割模型的 TensorRT engine 不存在，就从对应 ONNX 编译生成。
    if(cfg.enable_road && !exists("road-segmentation-adas.trtmodel"))
        // road-segmentation-adas.trtmodel 后续会被 Road::create_infer 加载。
        success = success && TRT::compile(TRT::Mode::FP32, 5, "road-segmentation-adas.onnx", "road-segmentation-adas.trtmodel");
    
    // 如果深度估计模型的 TensorRT engine 不存在，就从对应 ONNX 编译生成。
    if(cfg.enable_depth && !exists("ldrn_kitti_resnext101_pretrained_data_grad_256x512.trtmodel"))
        // 这个模型用于估计每个像素的深度，后续由 Ldrn::create_infer 加载。
        success = success && TRT::compile(TRT::Mode::FP32, 5, "ldrn_kitti_resnext101_pretrained_data_grad_256x512.onnx", "ldrn_kitti_resnext101_pretrained_data_grad_256x512.trtmodel");

    // 如果车道线检测模型的 TensorRT engine 不存在，就从 new-lane.onnx 编译生成。
    if(cfg.enable_lane && !exists("new-lane.trtmodel"))
        // 这个模型后续会输出车道线点位，供 Lane::create_infer 使用。
        success = success && TRT::compile(TRT::Mode::FP32, 5, "new-lane.onnx", "new-lane.trtmodel");

    return success;
}

// 把深度估计模型输出的 float 深度图转换成可视化的彩色图。
static cv::Mat to_render_depth(const cv::Mat& depth){

    // mask 用来保存转换后的 8 位灰度深度图。
    cv::Mat mask;
    // 将 float 深度图映射到 uint8：dst = src * (-5) + 255。
    depth.convertTo(mask, CV_8U, -5, 255);
    // 这行被注释掉了：原本可以裁剪掉深度图上方 18% 的区域。
    //mask = mask(cv::Rect(0, mask.rows * 0.18, mask.cols, mask.rows * (1 - 0.18)));
    // 给灰度深度图套 PLASMA 伪彩色，便于肉眼观察远近变化。
    cv::applyColorMap(mask, mask, cv::COLORMAP_PLASMA);
    // 返回彩色深度可视化图。
    return mask;
}

// 将检测结果图、道路分割图、深度图拼接到一张大画布 scence 上。
static void merge_images(
    const cv::Mat& image, const cv::Mat& road,  // image 是画了检测框和车道线的原图，road 是道路分割图。
    const cv::Mat& depth, cv::Mat& scence       // depth 是彩色深度图，scence 是最终输出画布。
){
    // 把原图放到左上角，位置是 x=0、y=0。
    image.copyTo(scence(cv::Rect(0, 0, image.cols, image.rows)));

    // 只取道路分割图的下半部分，因为道路主要在画面下方。
    auto road_crop = road(cv::Rect(0, road.rows * 0.5, road.cols, road.rows * 0.5));
    // 把道路分割图下半部分放到原图正下方。
    road_crop.copyTo(scence(cv::Rect(0, image.rows, road_crop.cols, road_crop.rows)));

    // 裁掉深度图上方 18% 的天空/远景区域，保留主要道路区域。
    auto depth_crop = depth(cv::Rect(0, depth.rows * 0.18, depth.cols, depth.rows * (1 - 0.18)));
    // 把裁剪后的深度图放到画布右侧，垂直位置从原图高度的 25% 开始。
    depth_crop.copyTo(scence(cv::Rect(image.cols, image.rows * 0.25, depth_crop.cols, depth_crop.rows)));
}

// 处理单帧图像：并行跑四个模型，绘制检测框、距离、车道线，再拼接输出画面。
static cv::Mat process_frame(
    const cv::Mat& frame,                    // 输入原始帧。
    const shared_ptr<Yolo::Infer>& yolov5,   // YOLO 目标检测推理器。
    const shared_ptr<Road::Infer>& road,     // 道路分割推理器。
    const shared_ptr<Ldrn::Infer>& ldrn,     // 深度估计推理器。
    const shared_ptr<Lane::Infer>& lane      // 车道线检测推理器。
){
    // clone 一份输入帧，后续绘制都在 image 上做，避免修改原始 frame。
    auto image = frame.clone();

    shared_future<cv::Mat> roadmask_fut;
    shared_future<cv::Mat> depth_fut;
    shared_future<Yolo::BoxArray> boxes_fut;
    shared_future<Lane::points> points_fut;

    if(road) roadmask_fut = road->commit(image);
    if(yolov5) boxes_fut = yolov5->commit(image);
    if(ldrn) depth_fut = ldrn->commit(image);
    if(lane) points_fut = lane->commit(image);

    cv::Mat roadmask;
    cv::Mat depth;
    Yolo::BoxArray boxes;
    Lane::points points;

    if(roadmask_fut.valid()) roadmask = roadmask_fut.get();
    if(boxes_fut.valid()) boxes = boxes_fut.get();
    if(depth_fut.valid()) depth = depth_fut.get();
    if(points_fut.valid()) points = points_fut.get();

    if(!depth.empty()) cv::resize(depth, depth, image.size());
    if(!roadmask.empty()) cv::resize(roadmask, roadmask, image.size());
    if(roadmask.empty()) roadmask = cv::Mat::zeros(image.size(), CV_8UC3);

    // 遍历 YOLO 检测出的每个目标框。
    for(auto& box : boxes){
        // 计算目标框中心点 x 坐标。
        int cx = (box.left + box.right) * 0.5 + 0.5;
        // 计算目标框中心点 y 坐标。
        int cy = (box.top + box.bottom) * 0.5 + 0.5;
        bool has_depth = !depth.empty() && cx >= 0 && cy >= 0 && cx < depth.cols && cy < depth.rows;
        float distance = has_depth ? depth.at<float>(cy, cx) / 5 : 0.0f;

        // 过滤掉画面底部中间区域的检测框，避免自车/近处无效区域干扰显示。
        if(fabs(cx - (image.cols * 0.5)) <= 200 && cy >= image.rows * 0.85)
            continue;

        // 绘制检测框和标签使用绿色。
        cv::Scalar color(0, 255, 0);
        // 在图像上画目标检测矩形框。
        cv::rectangle(image, cv::Point(box.left, box.top), cv::Point(box.right, box.bottom), color, 3);

        // 根据类别编号取 COCO 类别名称。
        auto name      = cocolabels[box.class_label];
        auto caption   = has_depth ? cv::format("%s %.2f", name, distance) : cv::format("%s %.2f", name, box.confidence);
        // 计算标签文字宽度，用于绘制绿色文字背景。
        int text_width = cv::getTextSize(caption, 0, 0.5, 1, nullptr).width + 10;
        // 绘制标签背景矩形，放在检测框左上方。
        cv::rectangle(image, cv::Point(box.left-3, box.top-20), cv::Point(box.left + text_width, box.top), color, -1);
        // 在标签背景上写类别和距离，黑色文字。
        cv::putText(image, caption, cv::Point(box.left, box.top-5), 0, 0.5, cv::Scalar::all(0), 1, 16);
    }

    // 四根车道线对应的显示颜色，左右两侧使用不同颜色。
    cv::Scalar colors[] = {
        cv::Scalar(255, 0, 0), // 第 0 根线，蓝色。
        cv::Scalar(0, 0, 255), // 第 1 根线，红色。
        cv::Scalar(0, 0, 255), // 第 2 根线，红色。
        cv::Scalar(255, 0, 0)  // 第 3 根线，蓝色。
    };
    // 每根车道线有 18 个 y 方向采样点。
    for(int i = 0; i < 18 && points.size() >= 72; ++i){
        // 一共预测 4 根车道线。
        for(int j = 0; j < 4; ++j){
            // points 按 18 行 * 4 列存储，i 表示采样行，j 表示第几根线。
            auto& p = points[i * 4 + j];
            // p.x > 0 表示该点有效；无效点不画。
            if(p.x > 0){
                // 取当前车道线对应颜色。
                auto color = colors[j];
                // 在原图上画一个实心圆表示车道线点。
                cv::circle(image, p, 5, color, -1, 16);
            }
        }
    }

    // 创建最终输出画布：高度是原图 1.5 倍，宽度是原图 2 倍，三通道黑色背景。
    cv::Mat scence(image.rows * 1.5, image.cols * 2, CV_8UC3, cv::Scalar::all(0));
    // 把检测/车道线图、道路 mask、深度可视化图合并到最终画布。
    cv::Mat depth_render = depth.empty() ? cv::Mat::zeros(image.size(), CV_8UC3) : to_render_depth(depth);
    merge_images(image, roadmask, depth_render, scence);
    // 返回这一帧的最终可视化结果。
    return scence;
}

// 程序的推理主流程：加载四个模型，读取视频或帧序列，逐帧处理并输出结果。
static void inference(const AppConfig& cfg){

    // 调试单张图片时可以启用这行，目前使用视频/帧序列作为输入。
    //auto image = cv::imread("imgs/dashcam_00.jpg");

    INFO("Config input=%s output=%s gpu=%d async_write=%d queue_size=%d drop_oldest=%d warmup=%d max_frames=%d",
        cfg.input.c_str(), cfg.output.c_str(), cfg.gpu, cfg.async_write ? 1 : 0,
        cfg.queue_size, cfg.drop_oldest ? 1 : 0, cfg.warmup, cfg.max_frames);
    INFO("Tasks det=%d road=%d depth=%d lane=%d", cfg.enable_det ? 1 : 0, cfg.enable_road ? 1 : 0,
        cfg.enable_depth ? 1 : 0, cfg.enable_lane ? 1 : 0);

    shared_ptr<Yolo::Infer> yolov5;
    shared_ptr<Road::Infer> road;
    shared_ptr<Ldrn::Infer> ldrn;
    shared_ptr<Lane::Infer> lane;

    if(cfg.enable_det) yolov5 = Yolo::create_infer("yolov5s.trtmodel", Yolo::Type::V5, cfg.gpu, cfg.confidence, cfg.nms);
    if(cfg.enable_road) road = Road::create_infer("road-segmentation-adas.trtmodel", cfg.gpu);
    if(cfg.enable_depth) ldrn = Ldrn::create_infer("ldrn_kitti_resnext101_pretrained_data_grad_256x512.trtmodel", cfg.gpu);
    if(cfg.enable_lane) lane = Lane::create_infer("new-lane.trtmodel", cfg.gpu);

    if((cfg.enable_det && !yolov5) || (cfg.enable_road && !road) || (cfg.enable_depth && !ldrn) || (cfg.enable_lane && !lane)){
        INFOE("Failed to initialize one or more enabled inference engines.");
        return;
    }

    // image 保存当前输入帧，scence 保存处理后的可视化结果。
    cv::Mat image, scence;
    // 打开运行目录下的视频文件。
    cv::VideoCapture cap(cfg.input);
    // 如果视频打开失败，则退化为读取 frames_input/*.jpg 图片序列。
    if(!cap.isOpened()){
        // 保存 glob 匹配到的所有输入帧文件名。
        vector<cv::String> frame_files;
        // 查找 frames_input 目录下的 jpg 文件，不递归子目录。
        cv::glob(cfg.input, frame_files, false);
        if(frame_files.empty()) cv::glob("frames_input/*.jpg", frame_files, false);
        // 如果没有视频也没有图片帧，就打印错误并退出推理流程。
        if(frame_files.empty()){
            // INFOE 是项目日志宏，用于输出错误信息。
            INFOE("Video open failed and frames_input/*.jpg is empty.");
            // 没有可处理的输入，直接返回。
            return;
        }

        // 创建图片序列输出目录 frames_output。
        system("mkdir -p frames_output");
        BenchmarkStats stats;
        // 逐张处理输入图片。
        for(int i = 0; i < frame_files.size(); ++i){
            // 读取当前图片文件。
            image = cv::imread(frame_files[i]);
            // 如果图片读取失败，打印错误并跳过该帧。
            if(image.empty()){
                // 输出无法打开的帧路径。
                INFOE("Frame open failed: %s", frame_files[i].c_str());
                // 跳过坏帧，继续处理下一帧。
                continue;
            }
            auto t0 = std::chrono::steady_clock::now();
            scence = process_frame(image, yolov5, road, ldrn, lane);
            auto t1 = std::chrono::steady_clock::now();
            cv::imwrite(cv::format("frames_output/%06d.jpg", i + 1), scence);
            auto t2 = std::chrono::steady_clock::now();
            if(i + 1 > cfg.warmup){
                stats.process.add(elapsed_ms(t0, t1));
                stats.output.add(elapsed_ms(t1, t2));
                stats.total.add(elapsed_ms(t0, t2));
            }
            // 打印当前处理进度。
            INFO("Process frame %d/%d", i + 1, (int)frame_files.size());
        }
        // 图片序列全部处理完成。
        INFO("Frame sequence processed: frames_output/*.jpg");
        stats.report();
        // 帧序列模式处理完成后直接返回，不再执行视频模式逻辑。
        return;
    }
    // 读取输入视频的帧率。
    float fps = cap.get(cv::CAP_PROP_FPS);
    // 读取输入视频宽度。
    int width  = cap.get(cv::CAP_PROP_FRAME_WIDTH);
    // 读取输入视频高度。
    int height = cap.get(cv::CAP_PROP_FRAME_HEIGHT);
    // 打印视频基本信息。
    INFO("Video opened: fps=%.2f, width=%d, height=%d", fps, width, height);
    // 根据输出拼接布局创建一张样例画布，用它的尺寸初始化 VideoWriter。
    scence = cv::Mat(height * 1.5, width * 2, CV_8UC3, cv::Scalar::all(0));
    std::unique_ptr<AsyncVideoWriter> async_writer;
    cv::VideoWriter sync_writer;
    int fourcc = cv::VideoWriter::fourcc('m', 'p', '4', 'v');
    if(cfg.async_write){
        async_writer.reset(new AsyncVideoWriter(cfg.output, fourcc, fps, scence.size(), cfg.queue_size, cfg.drop_oldest));
        if(!async_writer->is_opened()){
            INFOE("Async video writer open failed.");
            return;
        }
        async_writer->start();
    }else{
        sync_writer.open(cfg.output, fourcc, fps, scence.size());
        if(!sync_writer.isOpened()){
            INFOE("Video writer open failed.");
            return;
        }
    }
    // 旧写法保留注释：也可以在读到第一帧后再按 image 尺寸创建画布。
    //auto scence = cv::Mat(image.rows * 1.5, image.cols * 2, CV_8UC3, cv::Scalar::all(0));

    int frame_index = 0;
    BenchmarkStats stats;

    // 循环读取视频每一帧，直到 cap.read 返回 false。
    while(true){
        auto t_loop0 = std::chrono::steady_clock::now();
        bool ok = cap.read(image);
        auto t_read = std::chrono::steady_clock::now();
        if(!ok) break;

        // 处理当前帧，得到拼接后的可视化画面。
        scence = process_frame(image, yolov5, road, ldrn, lane);
        auto t_process = std::chrono::steady_clock::now();

        if(async_writer){
            async_writer->push(scence);
        }else{
            sync_writer.write(scence);
        }
        auto t_output = std::chrono::steady_clock::now();

        frame_index++;
        if(frame_index > cfg.warmup){
            stats.read.add(elapsed_ms(t_loop0, t_read));
            stats.process.add(elapsed_ms(t_read, t_process));
            stats.output.add(elapsed_ms(t_process, t_output));
            stats.total.add(elapsed_ms(t_loop0, t_output));
        }
        // 打印一帧处理完成的日志。
        INFO("Process");
        if(cfg.max_frames > 0 && frame_index >= cfg.max_frames) break;
    }

    if(async_writer){
        async_writer->stop();
        INFO("Async writer written=%d dropped=%d", async_writer->written(), async_writer->dropped());
        async_writer->write_stats().report();
    }else{
        sync_writer.release();
    }
    INFO("Processed frames=%d warmup=%d measured=%d", frame_index, cfg.warmup, (int)stats.process.values.size());
    stats.report();
}

// 程序入口函数。
int main(int argc, char** argv){
    AppConfig cfg;
    if(!parse_args(argc, argv, cfg)){
        return -1;
    }

    // 先确保四个 TensorRT engine 文件已经存在；不存在则尝试从 ONNX 编译。
    if(!build_model(cfg)){
        // build_model 返回 false 时，说明模型准备失败，程序用 -1 表示异常退出。
        return -1;
    }
    // 模型准备好后，进入视频/图片序列推理流程。
    inference(cfg);
    // 正常执行结束，返回 0。
    return 0;
}
