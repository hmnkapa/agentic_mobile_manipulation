"""Kimi Open Platform preset (distinct from Kimi Coding Plan and CLI)."""
from .base import ProviderSpec

SPEC = ProviderSpec('kimi', 'Kimi Open Platform', 'kimi-k3.1-pro', 'https://api.moonshot.cn/v1',
                    'KIMI_API_KEY', ('low', 'high', 'max'), 1048576)
