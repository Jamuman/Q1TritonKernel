"""pytest 根配置：把仓库根目录加入 sys.path，使移植的 kernel 源码包 q1kernels 可被直接 import。"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
