import sys
from pathlib import Path

# 将项目根目录下的src目录加入Python路径，便于测试导入
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))
