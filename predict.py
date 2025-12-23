from ultralytics import RTDETR
import os


def run_inference(source_path):
    # 1. 加载最佳权重
    weights_path = os.path.join('TrafficLight_Project', 'RTDETR_Large_Exp1', 'weights', 'best.pt')

    # 如果没有训练完，想直接测试官方权重，取消下面这行的注释：
    # weights_path = 'rtdetr-l.pt'

    model = RTDETR(weights_path)

    # 2. 执行推理
    # 这里的 conf 阈值设置高一点 (0.4-0.5)，为了过滤掉背景噪音，只保留确信的信号灯
    results = model.predict(
        source=source_path,  # 视频路径或图片文件夹路径
        save=True,  # 保存带有画框的结果
        imgsz=640,
        conf=0.4,  # 置信度阈值
        iou=0.45,  # NMS 阈值
        device=0,  # GPU
        line_width=2,  # 画框的线宽
        show_labels=True,  # 显示标签
        show_conf=True,  # 显示置信度
        project='TrafficLight_Project',
        name='Inference_Result'
    )

    print(f"✅ 推理完成，结果已保存至: TrafficLight_Project/Inference_Result/")


if __name__ == "__main__":
    # 在这里指定你要测试的图片或视频路径
    # 可以是 'test.mp4' 或 'datasets/traffic_light/test_images/'
    video_source = 'street_test.mp4'

    # 简单的检查文件是否存在
    if not os.path.exists(video_source):
        print(f"⚠️  警告: 找不到输入文件 '{video_source}'，请修改代码中的 source 路径。")
    else:
        run_inference(video_source)