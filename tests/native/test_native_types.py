"""The type stub of `torchfits._native` names what the module has, with the same arguments."""

import ast
import inspect
from pathlib import Path

import pytest

import torchfits

native = pytest.importorskip("torchfits._native")
STUB = ast.parse((Path(torchfits.__file__).with_name("_native.pyi")).read_text())


def arguments_of(function):
    """The names of the arguments, and which of them have a default."""
    given = function.args
    places = [*given.posonlyargs, *given.args]
    are_needed = len(places) - len(given.defaults)
    found = [(arg.arg, "place", index >= are_needed) for index, arg in enumerate(places)]
    found += [(arg.arg, "name", value is not None) for arg, value in zip(given.kwonlyargs, given.kw_defaults)]
    return [entry for entry in found if entry[0] not in ("self", "cls")]


def live_arguments_of(function):
    found = []
    for parameter in inspect.signature(function).parameters.values():
        kind = "name" if parameter.kind is parameter.KEYWORD_ONLY else "place"
        found.append((parameter.name, kind, parameter.default is not parameter.empty))
    return [entry for entry in found if entry[0] != "self"]


def is_public(name):
    return not name.startswith("_")


def test_all_functions_and_their_arguments():
    functions = {node.name: node for node in STUB.body if isinstance(node, ast.FunctionDef)}
    live = {name: value for name, value in vars(native).items() if is_public(name) and not isinstance(value, type)}
    assert functions.keys() == live.keys()
    for name, function in live.items():
        assert arguments_of(functions[name]) == live_arguments_of(function), name


def test_all_classes_and_their_methods():
    classes = {node.name: node for node in STUB.body if isinstance(node, ast.ClassDef)}
    live = {name: value for name, value in vars(native).items() if isinstance(value, type)}
    assert classes.keys() == live.keys()
    for name, kind in live.items():
        methods = {node.name: node for node in classes[name].body if isinstance(node, ast.FunctionDef)}
        members = {member: value for member, value in vars(kind).items() if is_public(member)}
        assert {method for method in methods if is_public(method)} == members.keys(), name
        for member, value in members.items():
            is_property = any(getattr(mark, "id", "") == "property" for mark in methods[member].decorator_list)
            assert is_property == inspect.isgetsetdescriptor(value), (name, member)
            if not is_property:
                assert arguments_of(methods[member]) == live_arguments_of(value), (name, member)
        if "__new__" in methods:
            assert arguments_of(methods["__new__"]) == live_arguments_of(kind), name
