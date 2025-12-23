import yaml
import os


def create_yaml_config():
    # 1. 定义项目根目录
    project_root = os.getcwd()

    # 数据集存放的绝对路径 (指向我们转换后的 datasets/traffic_light)
    dataset_path = os.path.join(project_root, 'datasets', 'traffic_light')

    # 2. 定义类别 (必须与 01_convert_data.py 中的 CLASS_MAP 顺序完全一致！)
    # ID 0 -> red
    # ID 1 -> yellow
    # ID 2 -> green
    # ID 3 -> off
    # ID 4 -> wait_on
    class_names = ['red', 'yellow', 'green', 'off', 'wait_on']

    # 3. 构建 YAML 内容
    data_config = {
        'path': dataset_path,  # 数据集根目录 (绝对路径，防止报错)
        'train': 'images/train',  # 训练集相对路径
        'val': 'images/val',  # 验证集相对路径
        'test': 'images/val',  # (可选) 这里暂时用验证集代替测试集

        'nc': len(class_names),  # 类别数量 (5)
        'names': class_names  # 类别名称列表
    }

    # 4. 保存为 traffic_light.yaml
    yaml_path = os.path.join(project_root, 'traffic_light.yaml')

    with open(yaml_path, 'w') as f:
        yaml.dump(data_config, f, sort_keys=False)

    print(f"✅ 配置文件已生成: {yaml_path}")
    print(f"   - 包含类别: {class_names}")
    print(f"   - 数据路径: {dataset_path}")


if __name__ == "__main__":
    create_yaml_config()