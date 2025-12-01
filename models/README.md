# 模型权重目录

将训练好的手写体检测模型权重文件（.pth格式）放置在此目录下。

## 模型要求

- **输入**: 224×224的3通道RGB图像（灰度图会自动转换为3通道）
- **输出**: 单个logit值，通过sigmoid函数后表示手写概率
- **架构**: 支持MobileNetV3-small或EfficientNetB0

## 训练模型

使用项目提供的训练脚本：

```bash
python examples/train_classifier.py \
    --data-dir dataset/ \
    --output models/handwriting_model.pth \
    --model mobilenet_v3_small \
    --epochs 20 \
    --batch-size 32
```

## 数据集结构

```
dataset/
├── train/
│   ├── handwriting/      # 包含手写的patch图像
│   └── non_handwriting/  # 不包含手写的patch图像
└── val/
    ├── handwriting/
    └── non_handwriting/
```

## 使用预训练模型

加载模型权重：

```python
from handwriting_detector import DetectorConfig, HandwritingDetector

config = DetectorConfig()
config.classifier.weights_path = "models/handwriting_model.pth"
detector = HandwritingDetector(config)
```
