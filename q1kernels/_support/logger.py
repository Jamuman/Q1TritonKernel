"""vllm.logger 的本地精简实现。"""
import logging


def init_logger(name: str) -> logging.Logger:
    """同 vllm.logger.init_logger：返回带统一前缀的 logger。"""
    return logging.getLogger(name)


logger = init_logger("q1kernels")
