"""Sandbox utilities for the RLM REPL.

This module is intentionally minimal — its global namespace is visible via
function.__globals__ on any function defined here, so it must NOT import
anything dangerous (no subprocess, sys, os, io, etc.).

The SandboxedTool class and safe_type function are created inside a closure
so that the internal _fns registry is NOT in module globals. The module
exports only {SandboxedTool, safe_type} — neither of which gives direct
access to the underlying bound methods.
"""


def _create_sandbox():
    """Create SandboxedTool and safe_type in a closure.

    _fns lives only as a closure variable — not in any module's globals.
    The only way to reach it is via __closure__ cell traversal on the class
    methods, which requires knowing about cell_contents (obscure CPython
    internals, not part of normal Python usage).
    """
    _fns = {}  # id(wrapper) -> (callable, name, doc)

    _BLOCKED_ATTRS = frozenset({
        "__func__", "__globals__", "__self__", "__code__", "__closure__",
        "__module__", "__qualname__", "__wrapped__",
    })

    class SandboxedTool:
        """Callable wrapper that blocks introspection attributes."""
        __slots__ = ("_id",)

        def __init__(self, fn, name=None, doc=None):
            oid = id(self)
            object.__setattr__(self, "_id", oid)
            _fns[oid] = (fn, name or getattr(fn, "__name__", "tool"), doc or "")

        def __call__(self, *args, **kwargs):
            fn, _, _ = _fns[object.__getattribute__(self, "_id")]
            return fn(*args, **kwargs)

        def __getattribute__(self, name):
            if name in ("__call__", "__repr__", "__hash__", "__eq__",
                        "__ne__", "__str__", "__bool__", "__del__"):
                return object.__getattribute__(self, name)
            if name == "__name__":
                _, n, _ = _fns[object.__getattribute__(self, "_id")]
                return n
            if name == "__doc__":
                _, _, d = _fns[object.__getattribute__(self, "_id")]
                return d
            raise AttributeError(f"Access to {name} is blocked in sandbox")

        def __repr__(self):
            entry = _fns.get(object.__getattribute__(self, "_id"))
            return f"<tool {entry[1] if entry else '?'}>"

        def __del__(self):
            _fns.pop(object.__getattribute__(self, "_id"), None)

    # Dummy class returned by safe_type for sandboxed tools.
    # Has no useful methods or attributes — dead end for introspection.
    class _ToolType:
        """Opaque type placeholder for sandboxed tools."""
        __slots__ = ()

    _real_type = type

    def safe_type(obj, *args):
        """Restricted type() that hides SandboxedTool internals.

        Returns _ToolType for sandboxed tool instances (dead-end for
        introspection). Returns the real type for everything else.
        Three-arg form (metaclass creation) is blocked.
        """
        if args:
            raise RuntimeError("type() metaclass creation is blocked in sandbox")
        if _real_type(obj) is SandboxedTool:
            return _ToolType
        return _real_type(obj)

    return SandboxedTool, safe_type


SandboxedTool, safe_type = _create_sandbox()
