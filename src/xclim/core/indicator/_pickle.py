"""Pickling support for dynamically created Indicator classes."""

from __future__ import annotations

import copyreg
import sys
from collections.abc import Callable, Mapping
from typing import Any

from xclim.core.units import declare_relative_units, declare_units

# Mapping of built-in indicator identifiers to their dynamically created classes,
# populated once xclim finishes importing.
_builtin_indicator_classes: dict[str, type] = {}

_UNIT_DECORATORS: dict[str, Callable[..., Callable]] = {
    "in_units": declare_units,
    "relative_units": declare_relative_units,
}

_SKIP_CLASS_ATTRS = frozenset(
    {
        "__dict__",
        "__weakref__",
        "__module__",
        "__firstlineno__",
        "__static_attributes__",
        "__annotate__",
        "__annotate_func__",
    }
)


def _register_builtin_indicators(registry: Mapping[str, Any]) -> None:
    """Snapshot built-in indicator classes so they can be resolved by identifier when unpickling."""
    _builtin_indicator_classes.clear()
    for ind in registry.values():
        if ind.identifier is not None:
            _builtin_indicator_classes[ind.identifier] = ind.__class__


def _is_importable(obj: Any) -> bool:
    """Return True if an object is directly importable via its module and qualname."""
    module_name = getattr(obj, "__module__", None)
    qualname = getattr(obj, "__qualname__", None)
    if not module_name or not qualname or "<locals>" in qualname:
        return False
    mod = sys.modules.get(module_name)
    if mod is None:
        return False
    cur: Any = mod
    for part in qualname.split("."):
        cur = getattr(cur, part, None)
        if cur is None:
            return False
    return cur is obj


def _get_registered_indicator_class(identifier: str) -> type:
    """Retrieve a built-in indicator class by identifier during unpickling."""
    return _builtin_indicator_classes[identifier]


def _reconstruct_indicator_class(
    name: str,
    bases: tuple[type, ...],
    namespace: dict[str, Any],
    module: str,
    staticmethods: dict[str, tuple[Callable, tuple[tuple[str, dict[str, str]], ...]]] | None = None,
) -> type:
    """Reconstruct a dynamically created Indicator class during unpickling."""
    ns = dict(namespace)
    if staticmethods:
        for attr, (func, unit_wrappers) in staticmethods.items():
            for kind, units_map in unit_wrappers:
                func = _UNIT_DECORATORS[kind](**units_map)(func)
            ns[attr] = staticmethod(func)
    cls = _IndicatorMeta(name, bases, ns)
    cls.__module__ = module
    return cls


def _reduce_indicator_class(cls: type) -> str | tuple[Callable, tuple[Any, ...]]:
    """Reduce an Indicator class for pickling."""
    if _is_importable(cls):
        return cls.__qualname__

    identifier = getattr(cls, "identifier", None)
    if identifier is not None and _builtin_indicator_classes.get(identifier) is cls:
        return (_get_registered_indicator_class, (identifier,))

    namespace: dict[str, Any] = {}
    staticmethods: dict[str, tuple[Callable, tuple[tuple[str, dict[str, str]], ...]]] = {}
    for key, val in cls.__dict__.items():
        if key in _SKIP_CLASS_ATTRS:
            continue
        if isinstance(val, staticmethod):
            func = val.__func__
            wrappers: list[tuple[str, dict[str, str]]] = []
            while not _is_importable(func) and hasattr(func, "__wrapped__"):
                wrapped = func.__wrapped__
                in_units = getattr(func, "in_units", None)
                rel_units = getattr(func, "relative_units", None)
                if in_units is not None and in_units is not getattr(wrapped, "in_units", None):
                    wrappers.append(("in_units", dict(in_units)))
                elif rel_units is not None and rel_units is not getattr(wrapped, "relative_units", None):
                    wrappers.append(("relative_units", dict(rel_units)))
                else:
                    break
                func = wrapped
            staticmethods[key] = (func, tuple(reversed(wrappers)))
        else:
            namespace[key] = val

    return (_reconstruct_indicator_class, (cls.__name__, cls.__bases__, namespace, cls.__module__, staticmethods))


class _IndicatorMeta(type):
    """Metaclass for Indicator classes enabling pickling of dynamically created subclasses."""


copyreg.pickle(_IndicatorMeta, _reduce_indicator_class)
