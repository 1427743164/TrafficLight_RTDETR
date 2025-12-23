import json
import os
import shutil
import random
from tqdm import tqdm  # 如果没有安装，请运行 pip install tqdm
import cv2  # 如果没有安装，请运行 pip install opencv-python

# ================= 配置区域 =================
# 输入：你解压后的 DatasetNinja 数据集路径
# 请修改为你实际解压的文件夹名字，例如 's2tld-DatasetNinja'
SOURCE_DIR = 's2tld-DatasetNinja'

# 输出：RT-DETR/YOLO 训练需要的标准目录
OUTPUT_DIR = 'datasets/traffic_light'

# 类别映射：确保这里的名字与 meta/classes.json 或 ann 文件里的 classTitle 一致
# S2TLD 的标准类别通常如下，根据 DatasetNinja 的习惯，首字母可能小写
CLASS_MAP = {
    'red': 0,
    'yellow': 1,
    'green': 2,
    'off': 3,
    'wait_on': 4
}


# ===========================================

def convert_to_yolo_bbox(img_width, img_height, x1, y1, x2, y2):
    """将坐标转换为 YOLO 归一化格式 (x_center, y_center, w, h)"""
    dw = 1. / img_width
    dh = 1. / img_height

    w = x2 - x1
    h = y2 - y1
    x_center = x1 + w / 2.0
    y_center = y1 + h / 2.0

    x_center *= dw
    w *= dw
    y_center *= dh
    h *= dh

    return x_center, y_center, w, h


def setup_directories():
    """创建标准的 datasets/traffic_light 结构"""
    for split in ['train', 'val']:
        for content in ['images', 'labels']:
            path = os.path.join(OUTPUT_DIR, content, split)
            if os.path.exists(path):
                shutil.rmtree(path)  # 清除旧数据，防止混淆
            os.makedirs(path)
    print(f"✅ 目录结构已创建: {OUTPUT_DIR}")


def process_dataset():
    img_src_dir = os.path.join(SOURCE_DIR, 'img')
    ann_src_dir = os.path.join(SOURCE_DIR, 'ann')

    if not os.path.exists(img_src_dir) or not os.path.exists(ann_src_dir):
        print(f"❌ 错误: 在 {SOURCE_DIR} 下找不到 img 或 ann 文件夹。请检查路径。")
        return

    # 获取所有图片文件
    all_images = [f for f in os.listdir(img_src_dir) if f.endswith(('.jpg', '.jpeg', '.png', '.bmp'))]
    random.shuffle(all_images)  # 打乱顺序

    # 划分 80% 训练, 20% 验证
    split_idx = int(len(all_images) * 0.8)
    train_imgs = all_images[:split_idx]
    val_imgs = all_images[split_idx:]

    print(f"🔍 发现 {len(all_images)} 张图片。训练集: {len(train_imgs)}, 验证集: {len(val_imgs)}")

    # 处理循环
    for split, imgs in [('train', train_imgs), ('val', val_imgs)]:
        print(f"🚀 正在处理 {split} 集...")

        for img_name in tqdm(imgs):
            # 1. 准备文件路径
            src_img_path = os.path.join(img_src_dir, img_name)

            # 对应的 json 文件通常需要在末尾加 .json (DatasetNinja 习惯)
            # 例如: image_01.jpg -> image_01.jpg.json
            json_name = img_name + '.json'
            src_json_path = os.path.join(ann_src_dir, json_name)

            # 如果找不到 .jpg.json，尝试直接找 .json (image_01.json)
            if not os.path.exists(src_json_path):
                src_json_path = os.path.join(ann_src_dir, os.path.splitext(img_name)[0] + '.json')

            if not os.path.exists(src_json_path):
                print(f"⚠️ 跳过: 找不到标注文件 {json_name}")
                continue

            # 2. 读取图片信息 (为了获取宽高)
            img = cv2.imread(src_img_path)
            if img is None:
                continue
            height, width, _ = img.shape

            # 3. 读取 JSON 标注
            yolo_lines = []
            try:
                with open(src_json_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)

                # DatasetNinja (Supervisely格式) 解析逻辑
                objects = data.get('objects', [])
                for obj in objects:
                    class_title = obj.get('classTitle')

                    # 过滤掉不在我们关注列表里的杂类
                    if class_title not in CLASS_MAP:
                        continue

                    class_id = CLASS_MAP[class_title]

                    # 获取坐标 [[x1, y1], [x2, y2]]
                    points = obj.get('points', {}).get('exterior', [])
                    if len(points) == 2:
                        p1, p2 = points
                        x1, y1 = min(p1[0], p2[0]), min(p1[1], p2[1])
                        x2, y2 = max(p1[0], p2[0]), max(p1[1], p2[1])

                        # 转换为 YOLO 格式
                        xc, yc, w_norm, h_norm = convert_to_yolo_bbox(width, height, x1, y1, x2, y2)

                        yolo_lines.append(f"{class_id} {xc:.6f} {yc:.6f} {w_norm:.6f} {h_norm:.6f}")

            except Exception as e:
                print(f"❌ 解析错误 {json_name}: {e}")
                continue

            # 4. 如果这张图有有效标注，则保存
            if yolo_lines:
                # 复制图片
                dst_img_path = os.path.join(OUTPUT_DIR, 'images', split, img_name)
                shutil.copy(src_img_path, dst_img_path)

                # 保存 txt 标签
                txt_name = os.path.splitext(img_name)[0] + '.txt'
                dst_label_path = os.path.join(OUTPUT_DIR, 'labels', split, txt_name)
                with open(dst_label_path, 'w') as f:
                    f.write('\n'.join(yolo_lines))


if __name__ == "__main__":
    setup_directories()
    process_dataset()
    print("\n✅ 数据集转换完成！现在可以运行 02_train.py 开始训练了。")