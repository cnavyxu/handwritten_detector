import argparse
from pathlib import Path

from .config import DetectorConfig
from .detector import HandwritingDetector


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="检测PDF是否包含手写内容")
    parser.add_argument("pdf", type=str, help="PDF文件路径")
    parser.add_argument("--weights", type=str, help="模型权重文件路径")
    parser.add_argument("--threshold", type=float, default=0.6, help="手写分类阈值")
    parser.add_argument("--dpi", type=int, default=150, help="PDF渲染DPI")
    parser.add_argument("--patch-size", type=int, default=256, help="滑窗大小")
    parser.add_argument("--stride", type=int, default=128, help="滑窗步长")
    parser.add_argument("--device", type=str, default="cpu", help="推理设备 (cpu/cuda)")
    parser.add_argument("--first-page", type=int, help="起始页 (1-indexed)")
    parser.add_argument("--last-page", type=int, help="结束页 (1-indexed)")
    parser.add_argument("--visualize", action="store_true", help="保存检测结果可视化")
    parser.add_argument("--output-dir", type=str, default="detections", help="可视化输出目录")
    return parser


def main():
    parser = build_arg_parser()
    args = parser.parse_args()

    config = DetectorConfig()
    config.renderer.dpi = args.dpi
    config.patcher.patch_size = (args.patch_size, args.patch_size)
    config.patcher.stride = args.stride
    config.classifier.threshold = args.threshold
    config.classifier.device = args.device
    if args.weights:
        config.classifier.weights_path = Path(args.weights)

    detector = HandwritingDetector(config)
    result = detector.detect_pdf(args.pdf, first_page=args.first_page, last_page=args.last_page)

    print(f"PDF: {args.pdf}")
    print(f"总页数: {len(result.pages)}")
    print(f"含手写页数: {result.num_pages_with_handwriting}")
    print(f"文档是否含手写: {'是' if result.has_handwriting else '否'}")
    for page in result.pages:
        status = "✓" if page.has_handwriting else "✗"
        print(f"  第 {page.page_number} 页 {status} (置信度: {page.confidence:.3f}, 检测patch: {page.num_patches_detected})")

    if args.visualize:
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        page_images = detector.renderer.render_pdf(args.pdf, args.first_page, args.last_page)
        for page_image, page_result in zip(page_images, result.pages):
            if page_result.has_handwriting:
                vis_image = detector.visualize_detection(page_image, page_result)
                output_path = output_dir / f"page_{page_result.page_number}.png"
                vis_image.save(output_path)
                print(f"  可视化已保存: {output_path}")


if __name__ == "__main__":
    main()
