from ultralytics import RTDETR
import os


def train_model():
    # ---------------------------------------------------
    # 1. 模型初始化
    # ---------------------------------------------------
    # 加载预训练的 RT-DETR-L 模型 (会自动从 GitHub 下载权重)
    # RT-DETR 的优势在于利用 Vision Transformers 处理全局特征，适合复杂路口
    model = RTDETR('rtdetr-l.pt')

    # ---------------------------------------------------
    # 2. 训练参数配置 (完全体配置)
    # ---------------------------------------------------
    # 这些参数对应论文中可能需要调整的实验设置
    results = model.train(
        data='traffic_light.yaml',  # 上一步生成的配置文件

        # --- 训练控制 ---
        epochs=300,  # 训练轮数 (论文通常设置 100-300)
        patience=20,  # Early Stopping: 20轮不再提升则停止
        batch=6,  # 显存不够请改为 4，显存大可改为 16
        imgsz=640,  # 输入分辨率 (若检测极小信号灯，建议设为 1280)
        device=0,  # 使用 GPU 0
        workers=8,  # 数据加载线程数

        # --- 优化器与损失 ---
        optimizer='AdamW',  # Transformer 模型通常配合 AdamW 收敛更好
        lr0=0.0001,  # 初始学习率 (RT-DETR 默认较小)
        cos_lr=True,  # 使用余弦退火学习率调度器

        # --- 输出与日志 ---
        project='TrafficLight_Project',  # 项目名称 (保存路径)
        name='RTDETR_Large_Exp1',  # 实验名称
        exist_ok=False,  # 如果存在同名实验是否覆盖 (False为新建)
        save=True,  # 保存 checkpoint
        save_period=10,  # 每 10 epochs 保存一次模型

        # --- 数据增强 (关键) ---
        # 针对信号灯这种小目标，过强的 Mosaic 可能会破坏语义，这里给出典型的微调值
        mosaic=1.0,  # Mosaic 概率
        mixup=0.1,  # Mixup 概率 (稍微给一点)
        degrees=0.0,  # 旋转角度 (信号灯通常是垂直的，不建议旋转太大)

        # --- 调试 ---
        verbose=True,  # 打印详细日志
        seed=42  # 固定随机种子，保证论文结果可复现
    )

    print("✅ 训练完成。最佳模型保存在: TrafficLight_Project/RTDETR_Large_Exp1/weights/best.pt")


if __name__ == "__main__":
    # 为了防止 Windows 下多进程报错，必须加这行
    train_model()