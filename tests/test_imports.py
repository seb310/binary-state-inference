"""Tests for package and subpackage imports."""

from importlib import import_module

import pytest


@pytest.mark.parametrize(
    "module_name",
    [
        "bsinference",
        "bsinference.ame",
        "bsinference.inference",
        "bsinference.lna",
        "bsinference.simulation",
        "bsinference.ssm",
    ],
)
def test_module_imports(module_name: str) -> None:
    module = import_module(module_name)
    assert module.__name__ == module_name
