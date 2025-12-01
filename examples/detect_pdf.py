#!/usr/bin/env python3
"""
使用示例：检测PDF文件中的手写内容

用法：
    python detect_pdf.py --pdf path/to/document.pdf --model path/to/model.pth
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from handwriting_detector import DetectorConfig, HandwritingDetector


def main():
    parser = argparse.ArgumentParser(description="检测PDF文件中的手写内容")
    parser.add_argument("--pdf", type=str, required=True, help="PDF文件路径")
    parser.add_argument("--model", type=str, help="模型权重文件路径（可选）")
    parser.add_argument("--threshold", type=float, default=0.6, help="检测阈值（默认：0.6）")
    parser.add_argument("--dpi", type=int, default=150, help="PDF渲染DPI（默认：150）")
    parser.add_argument("--patch-size", type=int, default=256, help="滑窗大小（默认：256）")
    parser.add_argument("--stride", type=int, default=128, help="滑窗步长（默认：128）")
    parser.add_argument("--device", type=str, default="cpu", help="推理设备（cpu/cuda，默认：cpu）")
    parser.add_argument("--first-page", type=int, help="开始页码（可选，1-indexed）")
    parser.add_argument("--last-page", type=int, help="结束页码（可选，1-indexed）")
    parser.add_argument("--visualize", action="store_true", help="保存可视化结果")
    parser.add_argument("--output-dir", type=str, default="output", help="输出目录（默认：output）")

    args = parser.parse_args()

    config = DetectorConfig()
    config.renderer.dpi = args.dpi
    config.patcher.patch_size = (args.patch_size, args.patch_size)
    config.patcher.stride = args.stride
    config.classifier.threshold = args.threshold
    config.classifier.device = args.device
    if args.model:
        config.classifier.weights_path = Path(args.model)

    detector = HandwritingDetector(config)

    print(f"正在处理PDF: {args.pdf}")
    print(f"配置: DPI={args.dpi}, 滑窗={args.patch_size}x{args.patch_size}, 步长={args.stride}, 阈值={args.threshold}")

    result = detector.detect_pdf(args.pdf, first_page=args.first_page, last_page=args.last_page)

    print(f"\n检测完成！")
    print(f"总页数: {len(result.pages)}")
    print(f"含有手写的页数: {result.num_pages_with_handwriting}")
    print(f"文档是否含有手写: {'是' if result.has_handwriting else '否'}")

    print("\n各页详细结果:")
    for page in result.pages:
        status = "✓ 含手写" if page.has_handwriting else "✗ 无手写"
        print(f"  第 {page.page_number} 页: {status} (置信度: {page.confidence:.3f}, 检测到 {page.num_patches_detected} 个patch)")

    if args.visualize:
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        page_images = detector.renderer.render_pdf(args.pdf, args.first_page, args.last_page)
        for page_image, page_result in zip(page_images, result.pages):
            if page_result.has_handwriting:
                vis_image = detector.visualize_detection(page_image, page_result)
                output_path = output_dir / f"page_{page_result.page_number}_detected.png"
                vis_image.save(output_path)
                print(f"  已保存可视化结果: {output_path}")


if __name__ == "__main__":
    main()
