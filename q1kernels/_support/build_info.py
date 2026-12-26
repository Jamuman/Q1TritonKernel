"""vllm_ascend._build_info 的本地替代。

上游 wheel 在构建时固化 __device_type__ / __soc_version__；移植版不区分构建，
默认 __device_type__ = None，由 device_config 在运行时通过 torch_npu 探测 SOC 版本。
"""
__version__ = "0.0.0+q1kernels"

# 可选环境覆盖："A2" / "A3" / "A5"（对应 AscendDeviceType 成员名）
__device_type__ = None
__soc_version__ = "ASCEND910B1"
