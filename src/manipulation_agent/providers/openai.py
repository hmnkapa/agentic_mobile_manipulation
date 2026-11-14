"""Official OpenAI API preset."""
from .base import ProviderSpec

SPEC = ProviderSpec('openai', 'OpenAI', 'gpt-6.1-sol', 'https://api.openai.com/v1',
                    'OPENAI_API_KEY', ('low', 'medium', 'high', 'xhigh', 'max'), 1050000,
                    reasoning_summary='auto', image_detail_original=True, remote_compaction=None)
