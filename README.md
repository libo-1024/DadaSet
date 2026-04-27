# 已标注数据集情况说明

- 数量： 多目标912         单目标_香烟1000       总数  **1912**

- 图片场景多样化 ：真实后厨场景/监控视频帧截取/其他场景

- 图片质量差异化：清晰度不一/尺寸不一

- 已包含标签类别（不同数据集，使用标签不同，后期统一处理）
  `'harinet', 'mask', 'no_hat-hairnet', 'no_mask'`
  `'chef_hat', 'chef_uniform', 'mask', 'no_hat', 'no_mask', 'no_uniform', 'phone_use'`

  `'mask', 'no_mask', 'hair_covered', 'hair_exposed', 'smoking', 'phoning', 'calling', 'uniform', 'no_uniform'`



# 数据集提交规范

## 目录结构

```c
dataset/
├── train/
│   ├── images/
│   └── labels/
├── bounding_boxes_results/(终端执行check.py,结果校验图片集合)
│   
├── check.py（反向验证函数）
│  
└── class.txt（标签类别定义文件）
```


```c
//check.py 复制粘贴可用
import os
import cv2
import numpy as np
import yaml

# 配置参数
DATA_DIR = 'train'
IMAGES_DIR = os.path.join(DATA_DIR, 'images')
LABELS_DIR = os.path.join(DATA_DIR, 'labels')

# 从class.txt读取类别名称
def load_class_names():
    class_path = 'class.txt'
    if os.path.exists(class_path):
        with open(class_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
            for line in lines:
                if line.strip().startswith('names:'):
                    # 提取类别名称列表
                    names_str = line.strip().split(':', 1)[1].strip()
                    # 解析列表格式
                    import ast
                    try:
                        names = ast.literal_eval(names_str)
                        return names
                    except:
                        return []
    return []

# 颜色映射
COLORS = {
    0: (255, 0, 0),    # 红色
    1: (0, 255, 0),    # 绿色
    2: (0, 0, 255),    # 蓝色
    3: (255, 255, 0),  # 黄色
    4: (255, 0, 255),  # 洋红色
    5: (0, 255, 255),  # 青色
    6: (128, 0, 0),    # 深红色
}

# 加载类别名称
CLASS_NAMES = load_class_names()

def load_labels(label_path):
    """加载标签文件"""
    labels = []
    if not os.path.exists(label_path):
        return labels
    
    with open(label_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            try:
                cls_id = int(parts[0])
                x = float(parts[1])
                y = float(parts[2])
                w = float(parts[3])
                h = float(parts[4])
                labels.append((cls_id, x, y, w, h))
            except ValueError:
                continue
    return labels

def draw_bounding_boxes(image, labels):
    """在图片上绘制边界框"""
    h, w, _ = image.shape
    
    for label in labels:
        cls_id, x, y, width, height = label
        
        # 转换归一化坐标为像素坐标
        x_pixel = int(x * w)
        y_pixel = int(y * h)
        width_pixel = int(width * w)
        height_pixel = int(height * h)
        
        # 计算边界框坐标
        x1 = int(x_pixel - width_pixel / 2)
        y1 = int(y_pixel - height_pixel / 2)
        x2 = int(x_pixel + width_pixel / 2)
        y2 = int(y_pixel + height_pixel / 2)
        
        # 绘制边界框
        color = COLORS.get(cls_id % len(COLORS), (128, 128, 128))
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        
        # 获取类别名称
        if cls_id < len(CLASS_NAMES):
            class_name = CLASS_NAMES[cls_id]
        else:
            class_name = f'Class {cls_id}'
        
        # 添加类别标签
        cv2.putText(image, class_name, (x1, y1 - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    
    return image

def main():
    """主函数"""
    # 获取所有图片文件
    image_files = [f for f in os.listdir(IMAGES_DIR) if f.endswith(('.jpg', '.jpeg', '.png'))]
    
    if not image_files:
        print("未找到图片文件")
        return
    
    print(f"开始绘制边界框，共处理 {len(image_files)} 张图片\n")
    
    # 创建结果目录
    output_dir = 'bounding_boxes_results'
    os.makedirs(output_dir, exist_ok=True)
    
    for i, image_file in enumerate(image_files):
        print(f"处理第 {i+1}/{len(image_files)} 张: {image_file}")
        
        # 构建文件路径
        image_path = os.path.join(IMAGES_DIR, image_file)
        label_file = os.path.splitext(image_file)[0] + '.txt'
        label_path = os.path.join(LABELS_DIR, label_file)
        
        # 读取图片
        image = cv2.imread(image_path)
        if image is None:
            print(f"  警告: 无法读取图片 {image_file}")
            continue
        
        # 读取标签
        labels = load_labels(label_path)
        
        if not labels:
            print(f"  警告: 未找到标签文件或标签为空")
            continue
        
        # 绘制边界框
        image_with_boxes = image.copy()
        image_with_boxes = draw_bounding_boxes(image_with_boxes, labels)
        
        # 保存结果
        output_path = os.path.join(output_dir, f'boxed_{image_file}')
        cv2.imwrite(output_path, image_with_boxes)
        print(f"  已保存结果: {output_path}")
    
    print(f"\n边界框绘制完成，结果已保存到 {output_dir} 目录")

if __name__ == "__main__":
    main()
```

---

```c
//class.txt格式示例

nc: 4 
names: ['harinet', 'mask', 'no_hat-hairnet', 'no_mask']
```

