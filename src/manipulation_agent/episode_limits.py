"""Explicit, independently optional limits for a configured episode budget."""
import math


LIMIT_KEYS = ('max_agent_steps', 'max_sim_steps', 'timeout_seconds')


def validate_episode_limits(value):
    """Return canonical settings; null/omitted fields impose no cutoff."""
    if not isinstance(value, dict) or set(value) - set(LIMIT_KEYS):
        raise ValueError('Episode limits accept only max_agent_steps, max_sim_steps and timeout_seconds')
    limits = {key: value.get(key) for key in LIMIT_KEYS}
    for key in LIMIT_KEYS[:2]:
        number = limits[key]
        if number is not None and (type(number) is not int or number <= 0):
            raise ValueError(key + ' must be a positive integer or null')
    seconds = limits['timeout_seconds']
    if seconds is not None and (isinstance(seconds, bool) or not isinstance(seconds, (int, float))
                                or not math.isfinite(seconds) or seconds <= 0):
        raise ValueError('timeout_seconds must be positive and finite, or null')
    if all(number is None for number in limits.values()):
        raise ValueError('Configure at least one episode limit; omit limits for unbounded episodes')
    return limits
