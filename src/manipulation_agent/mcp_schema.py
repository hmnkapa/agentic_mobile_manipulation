"""Model-facing JSON Schema spelling; execution contracts keep their types."""


def schema_for_mcp(value):
    """Express type unions as anyOf without coercing arguments or widening them.

    Qwen's Responses endpoint emits string arguments for nullable type arrays.
    Separate typed branches retain integers, numbers and nested target objects.
    Keep every constraint on each branch, including enums that exclude null.
    """
    if isinstance(value, list):
        return [schema_for_mcp(child) for child in value]
    if not isinstance(value, dict):
        return value
    result = {key: schema_for_mcp(child) for key, child in value.items()}
    kinds = result.get('type')
    if isinstance(kinds, list):
        constraints = {key: child for key, child in result.items() if key != 'type'}
        return {'anyOf': [{**constraints, 'type': kind} for kind in kinds]}
    return result
