# 使用指南

本文档详细说明如何使用PDF手写体检测系统。

## 基本概念

### 工作原理

系统使用滑动窗口方法检测PDF页面中的手写内容：

1. **PDF渲染**：将PDF页面转换为高清晰度灰度图像（默认150 DPI）
2. **图像分块**：使用滑动窗口将页面切成小块（patches）
3. **手写检测**：对每个patch运行CNN分类器判断是否含手写
4. **结果合并**：只要任意一个patch被判定为含手写，整页即判定为含手写

### 两种检测方案

#### 方案A：全页滑窗检测（默认）

```
整个页面 → 滑动窗口切片 → 逐片分类 → 结果合并
```

- **优点**：简单直接，不会遗漏任何区域
- **缺点**：对于大页面会产生较多patch，计算量稍大
- **适用场景**：手写内容可能出现在页面任何位置

#### 方案B：文本区域检测 + 分类（可选）

```
整个页面 → 检测文本区域 → 仅对文本区域切片 → 逐片分类 → 结果合并
```

- **优点**：只对文本区域检测，计算量更小，速度更快
- **缺点**：需要额外的文本检测模型，可能遗漏非常规位置的手写
- **适用场景**：手写内容主要出现在文本行中

## 快速开始

### 最简单的使用

```python
from handwriting_detector import HandwritingDetector

# 使用默认配置
detector = HandwritingDetector()

# 检测PDF
result = detector.detect_pdf("document.pdf")

# 查看结果
if result.has_handwriting:
    print("文档含有手写内容")
else:
    print("文档不含手写内容")
```

### 自定义配置

```python
from pathlib import Path
from handwriting_detector import DetectorConfig, HandwritingDetector

# 创建配置
config = DetectorConfig()

# 配置PDF渲染
config.renderer.dpi = 200  # 提高DPI以获得更清晰的图像

# 配置滑窗
config.patcher.patch_size = (384, 384)  # 使用更大的窗口
config.patcher.stride = 192  # 步长通常是patch_size的一半

# 配置分类器
config.classifier.model_name = "efficientnet_b0"  # 使用EfficientNet
config.classifier.threshold = 0.7  # 提高阈值以减少误报
config.classifier.weights_path = Path("models/my_model.pth")
config.classifier.device = "cuda"  # 使用GPU加速
config.classifier.batch_size = 128  # 增大batch size

# 创建检测器
detector = HandwritingDetector(config)
result = detector.detect_pdf("document.pdf")
```

## 详细功能

### 检测指定页面范围

```python
# 只检测第1-10页
result = detector.detect_pdf("document.pdf", first_page=1, last_page=10)

# 只检测第5页
result = detector.detect_pdf("document.pdf", first_page=5, last_page=5)
```

### 访问详细结果

```python
result = detector.detect_pdf("document.pdf")

# 整体结果
print(f"PDF路径: {result.pdf_path}")
print(f"是否含手写: {result.has_handwriting}")
print(f"含手写的页数: {result.num_pages_with_handwriting}")

# 逐页结果
for page in result.pages:
    print(f"\n第 {page.page_number} 页:")
    print(f"  含手写: {page.has_handwriting}")
    print(f"  最高置信度: {page.confidence:.3f}")
    print(f"  检测到的patch数: {page.num_patches_detected}")
    print(f"  总patch数: {len(page.patch_probabilities)}")
    
    # 查看所有patch的概率
    if page.has_handwriting:
        probs = page.patch_probabilities
        high_conf_patches = [i for i, p in enumerate(probs) if p > 0.8]
        print(f"  高置信度patch索引: {high_conf_patches}")
```

### 检测单个图像

如果已经有渲染好的页面图像：

```python
import numpy as np
from PIL import Image

# 加载图像
image = np.array(Image.open("page.png").convert("L"))

# 检测
page_result = detector.detect_page(image, page_number=1)

print(f"含手写: {page_result.has_handwriting}")
print(f"置信度: {page_result.confidence}")
```

### 可视化检测结果

```python
from PIL import Image

# 检测并可视化
page_images = detector.renderer.render_pdf("document.pdf")
result = detector.detect_pdf("document.pdf")

# 对每个含手写的页面生成可视化
for idx, (page_img, page_result) in enumerate(zip(page_images, result.pages)):
    if page_result.has_handwriting:
        # 生成可视化图像（含手写的patch用红框标出）
        vis_img = detector.visualize_detection(page_img, page_result)
        vis_img.save(f"page_{page_result.page_number}_detected.png")
        print(f"已保存: page_{page_result.page_number}_detected.png")
```

## 高级功能

### 使用文本区域检测（方案B）

```python
config = DetectorConfig()

# 启用文本区域检测
config.text_region.enabled = True
config.text_region.model_name = "projection"  # 使用内置的投影法检测器

detector = HandwritingDetector(config)
result = detector.detect_pdf("document.pdf")
```

### 启用缓存以加速重复处理

```python
from pathlib import Path

config = DetectorConfig()
config.renderer.use_cache = True
config.renderer.cache_dir = Path("cache/pdf_renders")

detector = HandwritingDetector(config)

# 第一次运行会较慢，后续运行会从缓存读取
result = detector.detect_pdf("document.pdf")
```

### 批量处理多个PDF

```python
from pathlib import Path

pdf_dir = Path("pdfs/")
pdf_files = list(pdf_dir.glob("*.pdf"))

results = {}
for pdf_file in pdf_files:
    try:
        result = detector.detect_pdf(pdf_file)
        results[pdf_file.name] = {
            "has_handwriting": result.has_handwriting,
            "num_pages": len(result.pages),
            "num_pages_with_handwriting": result.num_pages_with_handwriting
        }
        print(f"✓ {pdf_file.name}: {'含手写' if result.has_handwriting else '无手写'}")
    except Exception as e:
        print(f"✗ {pdf_file.name}: 处理失败 - {e}")

# 保存结果
import json
with open("batch_results.json", "w", encoding="utf-8") as f:
    json.dump(results, f, ensure_ascii=False, indent=2)
```

### 调整检测灵敏度

```python
config = DetectorConfig()

# 高灵敏度（更容易检测到手写，但可能误报）
config.classifier.threshold = 0.4

# 低灵敏度（更严格，减少误报但可能漏检）
config.classifier.threshold = 0.8
```

## 性能优化

### GPU加速

```python
import torch

config = DetectorConfig()

# 如果有GPU可用
if torch.cuda.is_available():
    config.classifier.device = "cuda"
    config.classifier.batch_size = 256  # GPU可以处理更大的batch
else:
    config.classifier.device = "cpu"
    config.classifier.batch_size = 64

detector = HandwritingDetector(config)
```

### 调整batch size

```python
# 小内存设备
config.classifier.batch_size = 16

# 大内存设备或GPU
config.classifier.batch_size = 256
```

### 降低DPI以加快速度

```python
# 如果对准确度要求不高，可以降低DPI
config.renderer.dpi = 100  # 默认150

# 对于高质量扫描件，可以提高DPI
config.renderer.dpi = 300
```

## 常见问题

### Q: 模型权重文件在哪里？

A: 本项目不包含预训练模型，需要自行训练。参考 `examples/train_classifier.py` 进行训练。

### Q: 如何提高检测准确率？

A: 
1. 提高DPI以获得更清晰的图像
2. 调整threshold找到最佳平衡点
3. 使用更大的patch_size（如384）
4. 使用更好的训练数据训练模型

### Q: 检测速度太慢怎么办？

A:
1. 使用GPU：`config.classifier.device = "cuda"`
2. 增大batch_size
3. 启用文本区域检测（方案B）
4. 降低DPI（牺牲一些准确率）
5. 增大stride（减少patch重叠）

### Q: 内存占用过高怎么办？

A:
1. 减小batch_size
2. 降低DPI
3. 分批处理页面

### Q: 支持哪些PDF格式？

A: 支持所有常见PDF格式，依赖于pdf2image库（底层使用poppler）。

## 命令行工具

安装后可以使用命令行工具：

```bash
# 基本使用
handwriting-detect document.pdf

# 带模型权重
handwriting-detect document.pdf --weights models/model.pth

# 完整参数
handwriting-detect document.pdf \
    --weights models/model.pth \
    --threshold 0.7 \
    --dpi 200 \
    --patch-size 384 \
    --stride 192 \
    --device cuda \
    --visualize \
    --output-dir results
```

## 更多示例

查看 `examples/` 目录获取更多使用示例：

- `detect_pdf.py`: 命令行工具使用示例
- `train_classifier.py`: 模型训练示例
- `demo_notebook.py`: Jupyter Notebook演示
