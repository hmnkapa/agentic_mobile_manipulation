"""Nullable wire schemas preserve strict execution contracts and local catalogs."""
from copy import deepcopy

import pytest

from manipulation_agent.mcp_schema import schema_for_mcp
from manipulation_agent.tools import tool_specs


@pytest.mark.parametrize('tool, arguments', [
    ('task_notes', {'operation': 'write', 'content': 'Plan', 'expected_version': 0}),
    ('task_notes', {'operation': 'write', 'content': 'Plan', 'expected_version': '0'}),
    ('task_notes', {'operation': 'write', 'content': 'Plan', 'expected_version': True}),
    ('task_notes', {'operation': 'write', 'content': 'Plan', 'expected_version': -1}),
    ('task_notes', {'operation': 'read', 'content': None, 'expected_version': None}),
    ('act', {'primitive': 'grasp', 'revision': 0,
             'target': {'image_ref': 'front', 'point': [.2, .3]},
             'placement_yaw_degrees': None, 'wait_seconds': None}),
    ('act', {'primitive': 'grasp', 'revision': 0, 'target': '{"image_ref":"front","point":[.2,.3]}',
             'placement_yaw_degrees': None, 'wait_seconds': None}),
    ('act', {'primitive': 'wait', 'revision': 0, 'target': None,
             'placement_yaw_degrees': None, 'wait_seconds': .1}),
    ('act', {'primitive': 'wait', 'revision': 0, 'target': None,
             'placement_yaw_degrees': None, 'wait_seconds': '0.1'}),
    ('act', {'primitive': 'wait', 'revision': 0, 'target': None,
             'placement_yaw_degrees': None, 'wait_seconds': 21}),
])
def test_wire_schema_preserves_valid_and_invalid_arguments(tool, arguments):
    jsonschema = pytest.importorskip('jsonschema')
    original = next(spec['inputSchema'] for spec in tool_specs('skills') if spec['name'] == tool)
    frozen = deepcopy(original)
    advertised = schema_for_mcp(original)
    assert original == frozen
    assert jsonschema.Draft202012Validator(original).is_valid(arguments) == jsonschema.Draft202012Validator(advertised).is_valid(arguments)


def test_nullable_enum_does_not_start_accepting_null():
    jsonschema = pytest.importorskip('jsonschema')
    schema = schema_for_mcp({'type': ['integer', 'null'], 'enum': [0, 1]})
    assert jsonschema.Draft202012Validator(schema).is_valid(0)
    assert not jsonschema.Draft202012Validator(schema).is_valid(None)
