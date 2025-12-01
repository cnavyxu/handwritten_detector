# 系统架构文档

本文档描述PDF手写体检测系统的技术架构和设计决策。

## 系统概述

本系统实现了基于深度学习的PDF文档手写内容检测，采用模块化设计，支持两种检测策略：

- **方案A**（默认）：全页滑窗检测
- **方案B**（可选）：文本区域检测 + 分类

## 核心模块

### 1. PDFRenderer（PDF渲染模块）

**位置**：`src/handwriting_detector/pdf_renderer.py`

**职责**：
- 将PDF页面转换为灰度图像
- 支持自定义DPI
- 可选的渲染缓存机制

**关键类**：
- `PDFRenderer`: 主渲染类

**配置**：
- `RendererConfig`: DPI、灰度模式、缓存设置

**依赖**：
- `pdf2image`: PDF转图像
- `poppler-utils`: PDF解析（系统依赖）

**技术细节**：
```python
# 默认渲染为150 DPI灰度图
pil_images = convert_from_path(pdf_path, dpi=150, grayscale=True)

# 转换为numpy数组（H, W），dtype=uint8
images = [np.array(img, dtype=np.uint8) for img in pil_images]
```

**缓存机制**：
- 使用MD5哈希作为缓存键（基于文件名、修改时间、DPI等）
- 使用numpy的npz压缩格式存储

---

### 2. ImagePatcher（图像分块模块）

**位置**：`src/handwriting_detector/image_patcher.py`

**职责**：
- 使用滑动窗口将图像切分成小块（patches）
- 处理边界填充
- 支持坐标偏移（用于方案B的文本区域检测）
- 提供可视化功能

**关键类**：
- `ImagePatcher`: 主分块类

**配置**：
- `PatcherConfig`: patch大小、步长、填充模式

**算法**：
```python
# 滑动窗口
for r in range(0, height, stride):
    for c in range(0, width, stride):
        patch = image[r:r+patch_h, c:c+patch_w]
        # 如果patch不足大小，进行填充
        if pad_to_window and patch不完整:
            patch = pad(patch, mode='reflect')
```

**重叠策略**：
- 默认stride=128，patch_size=256，重叠度50%
- 重叠确保不会遗漏边界处的手写内容

---

### 3. HandwritingClassifier（手写体分类器）

**位置**：`src/handwriting_detector/handwriting_classifier.py`

**职责**：
- 对图像patch进行二分类（手写 vs 非手写）
- 批量推理优化
- 支持多种轻量级CNN架构

**关键类**：
- `HandwritingClassifier`: 主分类器类

**配置**：
- `ClassifierConfig`: 模型架构、阈值、批量大小、设备

**支持的模型**：
- `MobileNetV3-small`: 轻量、快速（推荐）
- `EfficientNetB0`: 准确度更高但稍慢

**模型结构**：
```python
# 基于ImageNet预训练的MobileNetV3
base_model = mobilenet_v3_small(weights=pretrained)

# 修改最后一层为二分类
model.classifier[-1] = nn.Linear(in_features, 1)

# 输出logit，通过sigmoid得到概率
prob = torch.sigmoid(logit)
```

**输入处理**：
1. 灰度图转3通道：`np.stack([gray] * 3, axis=-1)`
2. 归一化：`pixel / 255.0`
3. 调整大小到224×224
4. 通道转置：`(H,W,C) → (C,H,W)`

**批量推理**：
```python
for batch in DataLoader(patches, batch_size=64):
    with torch.no_grad():
        logits = model(batch)
        probs = torch.sigmoid(logits)
```

---

### 4. TextRegionDetector（文本区域检测器）

**位置**：`src/handwriting_detector/text_region_detector.py`

**职责**：
- 检测图像中的文本区域（方案B使用）
- 减少需要分类的patch数量

**关键类**：
- `BaseTextRegionDetector`: 抽象基类
- `ProjectionTextRegionDetector`: 投影法实现（内置）

**配置**：
- `TextRegionConfig`: 启用开关、模型选择

**投影法原理**：
```
1. 二值化图像（阈值<240的像素）
2. 计算行投影密度（每行黑色像素占比）
3. 找到密度超过阈值的行段
4. 对每个行段计算列投影密度
5. 找到密度超过阈值的列段
6. 行段×列段 = 文本区域矩形
```

**扩展性**：
- 可自行实现CRAFT/DBNet等更精确的检测器
- 只需继承`BaseTextRegionDetector`并实现`detect()`方法

---

### 5. HandwritingDetector（主检测器）

**位置**：`src/handwriting_detector/detector.py`

**职责**：
- 整合所有模块
- 实现完整的检测流程
- 提供高层API

**关键类**：
- `HandwritingDetector`: 主检测器
- `PageDetectionResult`: 单页结果
- `PDFDetectionResult`: 整个PDF的结果

**配置**：
- `DetectorConfig`: 顶层配置容器，包含所有子模块配置

**检测流程**：

#### 方案A（全页滑窗）：
```
PDF → render → Page Image
              ↓
        extract_patches → [patch1, patch2, ...]
              ↓
        classify → [prob1, prob2, ...]
              ↓
        aggregate → has_handwriting (any prob >= threshold)
```

#### 方案B（文本区域检测）：
```
PDF → render → Page Image
              ↓
        detect_text_regions → [region1, region2, ...]
              ↓
        for each region:
            extract_patches → [patch1, patch2, ...]
              ↓
        classify → [prob1, prob2, ...]
              ↓
        aggregate → has_handwriting (any prob >= threshold)
```

**结果结构**：
```python
@dataclass
class PageDetectionResult:
    page_number: int
    has_handwriting: bool
    confidence: float  # max(probabilities)
    patch_probabilities: List[float]
    patch_coordinates: List[tuple]
    num_patches_detected: int

@dataclass
class PDFDetectionResult:
    pdf_path: Path
    pages: List[PageDetectionResult]
```

---

## 配置系统

采用分层的dataclass配置：

```
DetectorConfig (顶层)
├── RendererConfig (PDF渲染)
├── PatcherConfig (图像分块)
├── ClassifierConfig (分类器)
└── TextRegionConfig (文本区域检测，可选)
```

**优点**：
- 类型安全
- 易于序列化/反序列化
- 支持嵌套配置
- IDE自动补全

**示例**：
```python
config = DetectorConfig()
config.renderer.dpi = 200
config.patcher.patch_size = (384, 384)
config.classifier.threshold = 0.7
```

---

## 设计决策

### 1. 为什么使用滑动窗口而不是直接分类整页？

**原因**：
- 手写内容通常只占页面很小一部分
- 整页图像太大（如A4 @ 150 DPI = 1240×1754像素）
- CNN需要固定输入大小（224×224）
- 小块检测可以定位手写位置

### 2. 为什么选择MobileNetV3/EfficientNet？

**原因**：
- 轻量级，推理速度快（每patch 2-5ms）
- 在ImageNet上预训练，特征提取能力强
- 易于微调到手写检测任务
- 移动端友好

### 3. 为什么默认步长是patch大小的一半？

**原因**：
- 50%重叠确保不会遗漏边界的手写内容
- 如果手写刚好跨越两个patch边界，重叠可以捕获
- 权衡了计算量和召回率

### 4. 为什么使用灰度图而不是彩色图？

**原因**：
- 手写检测不需要颜色信息
- 灰度图减少内存占用（1/3）
- 加快渲染和处理速度
- 模型仍转为3通道以利用预训练权重

### 5. 为什么提供两种方案？

**原因**：
- 方案A简单通用，适合大多数场景
- 方案B优化计算，只检测文本区域
- 不同场景有不同需求（速度 vs 通用性）

---

## 性能优化

### 计算复杂度

假设页面大小1240×1754，patch=256，stride=128：

- **Patch数量**: `⌈1240/128⌉ × ⌈1754/128⌉ ≈ 10 × 14 = 140 patches`
- **推理时间**: `140 patches × 3ms/patch ≈ 420ms` (CPU)
- **内存占用**: `140 × 256×256×3 × 4 bytes ≈ 110MB` (float32 batch)

### 优化策略

1. **GPU加速**: 可将推理时间降低到<100ms
2. **批量推理**: 减少前向传播次数
3. **文本区域检测**: 减少50-70%的patch数量
4. **FP16推理**: 减少一半内存和计算时间
5. **模型量化**: INT8可再提速2-4倍

---

## 扩展性

### 添加新的分类器

```python
# 在HandwritingClassifier._build_model中添加
elif model_name == "resnet18":
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, 1)
```

### 添加新的文本检测器

```python
class CRAFTTextRegionDetector(BaseTextRegionDetector):
    def detect(self, image: np.ndarray) -> List[TextRegion]:
        # 实现CRAFT检测逻辑
        pass

# 在build_text_region_detector中注册
if config.model_name == "craft":
    return CRAFTTextRegionDetector(config)
```

### 添加后处理逻辑

可以在`HandwritingDetector.detect_page`后添加：
- 非极大值抑制（NMS）去除重复检测
- 连通域分析合并相邻patch
- 置信度加权投票

---

## 测试策略

### 单元测试

- `test_image_patcher.py`: 测试滑窗切片逻辑
- `test_detector.py`: 测试检测流程（使用mock）

### 集成测试

创建包含已知手写的测试PDF，验证端到端流程

### 性能测试

基准测试不同配置下的速度和内存占用

---

## 依赖管理

### Python依赖

- `torch`: 深度学习框架
- `torchvision`: 预训练模型
- `pdf2image`: PDF渲染
- `Pillow`: 图像处理
- `numpy`: 数值计算

### 系统依赖

- `poppler-utils`: PDF解析（pdf2image依赖）

---

## 未来改进

1. **多尺度检测**: 使用不同patch大小检测不同大小的手写
2. **注意力机制**: 只对可能含手写的区域密集采样
3. **增量处理**: 支持超大PDF的流式处理
4. **结果缓存**: 避免重复检测相同PDF
5. **模型蒸馏**: 将大模型蒸馏为更小的模型
6. **ONNX导出**: 支持跨平台部署
7. **Web API**: 提供REST API服务
8. **语言检测**: 区分中文手写、英文手写等

---

## 参考资料

- [MobileNetV3 论文](https://arxiv.org/abs/1905.02244)
- [EfficientNet 论文](https://arxiv.org/abs/1905.11946)
- [CRAFT 论文](https://arxiv.org/abs/1904.01941) - 文本检测
- OCR行业最佳实践：滑动窗口 + 二分类器
