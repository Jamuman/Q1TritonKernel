"""q1kernels 移植包：vllm_ascend.attention.utils（人工裁剪）。

移植说明：上游模块其余内容依赖 vllm 运行时（配置、attention backend 等），本仓只保留被
vllm_ascend.ops.triton.hy_v4_flash.c8_sparse_attention 引用的常量，取值与上游一致。
"""

SFA_QSFA_TILE_SIZE = 128
