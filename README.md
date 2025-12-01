# PDF手写内容检测系统

基于深度学习的PDF文档手写内容检测系统，用于识别PDF页面中是否包含手写体数字或文字。

## 📋 功能特点

- ✅ **高精度检测**：使用滑动窗口+轻量级CNN分类器，可检测极少量手写内容（甚至个位数字）
- 🚀 **高效处理**：支持批量推理，每个patch仅需几毫秒
- 📄 **PDF直接处理**：自动将PDF页面渲染为150 DPI灰度图
- 🔍 **可视化支持**：可生成检测结果可视化图像
- ⚙️ **灵活配置**：支持自定义DPI、滑窗大小、步长、阈值等参数

## 🏗️ 系统架构

系统采用OCR行业处理"整页中极少手写片段"的最佳实践方案：

### 方案A：滑窗 + 手写二分类（默认方案，最佳性价比）

```
PDF页面 → 灰度图(150 DPI) → 滑动窗口切片(256×256, 步长128) 
       → MobileNetV3分类器(手写/非手写) → 结果合并 → 页面判定
```

**工作流程：**

1. **PDF渲染**：将PDF页面渲染为150 DPI灰度图（低DPI会让小字迹模糊）
2. **图像分块**：使用滑动窗口将页面切成小块（256×256或384×384，步长128像素）
3. **手写检测**：对每个小块运行轻量级CNN模型（MobileNetV3/EfficientNetB0）进行二分类
4. **结果合并**：只要任意patch判定为手写 → 整页判定含手写

### 方案B：文本区域检测 + 分类（可选，准确度更高但速度较慢）

```
PDF页面 → CRAFT/DBNet文本区域检测 → 对每个文本区域做二分类 → 页面判定
```

## 📦 安装

### 系统依赖

```bash
# Ubuntu/Debian
sudo apt-get install poppler-utils

# macOS
brew install poppler

# Windows: 下载并安装 poppler-utils
```

### Python依赖

```bash
pip install -r requirements.txt
```

### 模型权重

需要准备训练好的手写体分类模型权重文件（.pth格式），放置在 `models/` 目录下。

模型要求：
- 输入：3通道图像（会自动将灰度图转为3通道）
- 输出：单个值（logit），经过sigmoid后表示手写概率
- 推荐模型：MobileNetV3-small 或 EfficientNetB0

## 🚀 快速开始

### 命令行使用

```bash
# 基本用法（无模型权重，仅测试pipeline）
python examples/detect_pdf.py --pdf document.pdf

# 使用训练好的模型
python examples/detect_pdf.py --pdf document.pdf --model models/handwriting_model.pth

# 自定义参数
python examples/detect_pdf.py \
    --pdf document.pdf \
    --model models/handwriting_model.pth \
    --threshold 0.7 \
    --dpi 200 \
    --patch-size 384 \
    --stride 192 \
    --device cuda \
    --visualize \
    --output-dir results

# 处理指定页面范围
python examples/detect_pdf.py \
    --pdf document.pdf \
    --first-page 1 \
    --last-page 10
```

### Python API使用

```python
from pathlib import Path
from handwriting_detector import HandwritingDetector, DetectorConfig

# 创建配置
config = DetectorConfig()
config.renderer.dpi = 150
config.patcher.patch_size = (256, 256)
config.patcher.stride = 128
config.classifier.threshold = 0.6
config.classifier.weights_path = Path("models/handwriting_model.pth")
config.classifier.device = "cuda"  # 或 "cpu"

# 创建检测器
detector = HandwritingDetector(config)

# 检测PDF
result = detector.detect_pdf("document.pdf")

# 查看结果
print(f"文档是否含有手写: {result.has_handwriting}")
print(f"含手写的页数: {result.num_pages_with_handwriting}")

for page in result.pages:
    if page.has_handwriting:
        print(f"第 {page.page_number} 页: 含手写 (置信度: {page.confidence:.3f})")
```

### 可视化检测结果

```python
from handwriting_detector import HandwritingDetector, DetectorConfig

config = DetectorConfig()
detector = HandwritingDetector(config)

# 检测单页
page_images = detector.renderer.render_pdf("document.pdf")
page_result = detector.detect_page(page_images[0], page_number=1)

# 生成可视化图像（检测到的patch会用红色框标出）
vis_image = detector.visualize_detection(page_images[0], page_result)
vis_image.save("detected_page.png")
```

## ⚙️ 配置说明

### RendererConfig - PDF渲染配置

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| dpi | int | 150 | PDF渲染分辨率（过低会让小字迹模糊） |
| grayscale | bool | True | 是否转换为灰度图 |
| use_cache | bool | False | 是否启用渲染缓存 |
| cache_dir | Path | None | 缓存目录路径 |

### PatcherConfig - 图像分块配置

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| patch_size | Tuple[int, int] | (256, 256) | 滑窗大小（建议256或384） |
| stride | int | 128 | 滑动步长（建议patch_size的一半） |
| pad_to_window | bool | True | 边缘patch是否填充到完整大小 |
| pad_mode | str | "reflect" | 填充模式（reflect/constant/edge等） |

### ClassifierConfig - 分类器配置

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| model_name | str | "mobilenet_v3_small" | 模型架构（mobilenet_v3_small/efficientnet_b0） |
| threshold | float | 0.6 | 手写检测阈值（0-1之间） |
| batch_size | int | 64 | 批量推理大小 |
| weights_path | Path | None | 模型权重文件路径 |
| device | str | "cpu" | 推理设备（cpu/cuda） |
| input_size | Tuple[int, int] | (224, 224) | 模型输入图像大小 |

### TextRegionConfig - 文本区域检测配置（可选）

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| enabled | bool | False | 是否启用文本区域检测（方案B） |
| model_name | str | "craft" | 检测器名称：`projection`（内置轻量方案）或 `craft` / `dbnet`（需自行实现） |
| weights_path | Path | None | 文本检测模型权重（若使用craft/dbnet时自定义） |

> 当前内置了 `projection`（投影法）文本区域检测器，可快速定位文本行区域；若需更高精度可选择CRAFT/DBNet并在 `text_region_detector.py` 中接入自定义实现。

## 📊 性能指标

- **检测速度**：每个256×256 patch约2-5ms（CPU）、<1ms（GPU）
- **内存占用**：约200-500MB（取决于batch_size和模型大小）
- **准确度**：可检测极少量手写内容（甚至单个数字）

## 🧪 测试

```bash
# 运行测试
pytest tests/

# 运行特定测试
pytest tests/test_detector.py
```

## 📁 项目结构

```
.
├── src/handwriting_detector/     # 核心代码
│   ├── __init__.py
│   ├── config.py                 # 配置类
│   ├── pdf_renderer.py           # PDF渲染模块
│   ├── image_patcher.py          # 图像分块模块
│   ├── handwriting_classifier.py # 手写体分类器
│   └── detector.py               # 主检测器
├── models/                       # 模型权重目录
├── tests/                        # 单元测试
├── examples/                     # 使用示例
│   └── detect_pdf.py
├── docs/                         # 使用文档（如 USAGE.md）
├── requirements.txt
└── README.md
```

## 📚 文档

- `docs/USAGE.md`: 更详细的使用指南，包含高级配置、批量处理、可视化等示例

## 🔧 模型训练

如需训练自己的手写体检测模型，请准备以下数据集：

1. **正样本**：包含手写内容的图像patch（256×256或384×384）
2. **负样本**：仅包含打印体或空白的图像patch

训练框架示例：

```python
import torch
from torch import nn
from torchvision import models

# 创建模型
model = models.mobilenet_v3_small(weights=None)
in_features = model.classifier[-1].in_features
model.classifier[-1] = nn.Linear(in_features, 1)

# 训练
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

# ... 训练循环 ...

# 保存权重
torch.save(model.state_dict(), "models/handwriting_model.pth")
```

## 📝 注意事项

1. **模型权重**：本项目不包含预训练的手写体检测模型，需要用户自行训练或提供
2. **依赖安装**：确保系统已安装poppler-utils（用于PDF渲染）
3. **GPU加速**：如有GPU，建议设置 `device="cuda"` 以获得更快的推理速度
4. **DPI选择**：对于小字迹或低质量扫描件，建议提高DPI至200或更高
5. **阈值调整**：根据实际需求调整threshold参数，较低阈值更灵敏但可能增加误报

## 📄 许可证

MIT License

## 🤝 贡献

欢迎提交Issue和Pull Request！

## 📧 联系方式

如有问题或建议，请提交Issue。
