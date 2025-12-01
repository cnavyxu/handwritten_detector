"""
Jupyter Notebook演示脚本

这个脚本展示如何在Jupyter Notebook中使用手写体检测系统
可以通过 jupyter nbconvert --to notebook --execute demo_notebook.py 来执行
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from handwriting_detector import DetectorConfig, HandwritingDetector

print("=" * 50)
print("PDF手写体检测系统 - 交互式演示")
print("=" * 50)

print("\n1. 创建检测器配置")
config = DetectorConfig()
config.renderer.dpi = 150
config.patcher.patch_size = (256, 256)
config.patcher.stride = 128
config.classifier.threshold = 0.6

print(f"   - PDF渲染DPI: {config.renderer.dpi}")
print(f"   - 滑窗大小: {config.patcher.patch_size}")
print(f"   - 步长: {config.patcher.stride}")
print(f"   - 检测阈值: {config.classifier.threshold}")

print("\n2. 初始化检测器")
detector = HandwritingDetector(config)
print("   ✓ 检测器初始化成功")

print("\n3. 方案说明")
print("   方案A (默认): 滑动窗口 + MobileNetV3分类")
print("   - 将页面切成小块进行检测")
print("   - 适合检测极少量手写内容")
print("   - 无需额外模型，速度快")

print("\n   方案B (可选): 文本区域检测 + 分类")
print("   - 先检测文本区域，再对区域内容分类")
print("   - 减少计算量，更加高效")
print("   - 可使用内置的projection或CRAFT/DBNet")

print("\n4. 如何使用")
print("   detector.detect_pdf('document.pdf')")
print("   # 返回PDFDetectionResult对象，包含每页的检测结果")

print("\n5. 可视化结果")
print("   vis_image = detector.visualize_detection(page_image, page_result)")
print("   vis_image.save('detected.png')")
print("   # 检测到的patch会用红色框标出，其他用绿色框")

print("\n" + "=" * 50)
print("提示: 需要训练好的模型权重才能进行实际检测")
print("请参考 examples/train_classifier.py 进行模型训练")
print("=" * 50)
