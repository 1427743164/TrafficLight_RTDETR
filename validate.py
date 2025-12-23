from ultralytics import RTDETR
import os


def validate_model():
    # 1. 加载训练好的最佳权重
    # 请确保路径与你训练时的输出一致
    weights_path = os.path.join('TrafficLight_Project', 'RTDETR_Large_Exp1', 'weights', 'best.pt')

    if not os.path.exists(weights_path):
        print(f"❌ 错误: 找不到权重文件 {weights_path}，请先运行训练脚本。")
        return

    print(f"Loading weights from: {weights_path}")
    model = RTDETR(weights_path)

    # 2. 运行验证
    # split='test' 使用测试集，如果没有测试集，它会自动使用 'val' 集
    metrics = model.val(
        data='traffic_light.yaml',
        split='val',  # 验证集
        imgsz=640,
        batch=1,  # 验证时 batch=1 可以看到每张图的详细推理速度
        conf=0.001,  # NMS 置信度阈值 (设低一点以计算完整的 mAP)
        iou=0.6,  # NMS IoU 阈值
        project='TrafficLight_Project',
        name='RTDETR_Val_Analysis',
        plots=True  # 自动绘制 混淆矩阵、PR曲线 等图表
    )

    # 3. 打印关键科研指标
    print("\n" + "=" * 40)
    print(f"📊 验证结果摘要:")
    print(f"mAP@0.5    (IoU=0.5): {metrics.box.map50:.4f}")
    print(f"mAP@0.5:95 (综合精度): {metrics.box.map:.4f}")
    print(f"Precision  (精确率):   {metrics.box.mp:.4f}")
    print(f"Recall     (召回率):   {metrics.box.mr:.4f}")
    print("=" * 40 + "\n")
    print("✅ 详细图表 (F1曲线, 混淆矩阵) 已保存至: TrafficLight_Project/RTDETR_Val_Analysis/")


if __name__ == "__main__":
    validate_model()