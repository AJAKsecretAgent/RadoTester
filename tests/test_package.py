"""Scaffold checks: the package and every planned subpackage import cleanly."""

import importlib

import pytest

SUBPACKAGES = (
    "kinematics",
    "nodes",
    "imaging",
    "dose",
    "errors",
    "qa",
    "montecarlo",
    "coverage",
    "diagnose",
    "viz",
)


def test_package_imports() -> None:
    assert importlib.import_module("radotester").__name__ == "radotester"


@pytest.mark.parametrize("name", SUBPACKAGES)
def test_subpackage_imports(name: str) -> None:
    module = importlib.import_module(f"radotester.{name}")
    assert module.__doc__
