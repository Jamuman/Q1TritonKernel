"""packaging 的本地精简实现（仅版本号比较），避免为比较版本号额外安装 packaging。

用法与上游一致：`from q1kernels._support.packaging import version` 后调用 `version.parse(x)`。
"""
from .version import Version, parse

__all__ = ["Version", "parse"]
