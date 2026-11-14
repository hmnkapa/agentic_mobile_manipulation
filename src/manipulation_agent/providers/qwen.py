"""Qwen Token Plan preset (distinct from local Qwen inference)."""
from .base import ProviderSpec

SPEC = ProviderSpec('qwen', 'Qwen Token Plan', 'qwen4-max-preview',
                    'https://token-plan.cn-beijing.maas.aliyuncs.com/compatible-mode/v1',
                    'QWEN_API_KEY', ('low', 'medium', 'xhigh'), 1000000, image_detail_original=True)
