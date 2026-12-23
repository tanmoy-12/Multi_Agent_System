# multi_agent_brain/tools/base.py
"""The tool contract.

A tool used to be three strings and an ``execute``. That is enough for a caller who
already knows the argument names, which was true while the coding agent was the only
one calling tools and had them hardcoded. It is not enough for anything else: a
planner cannot tell an agent what a tool needs, an agent cannot be handed an unknown
tool and work out how to drive it, and the arguments are never checked, so a missing
key surfaces as a ``KeyError`` from somewhere inside the tool rather than as a clear
rejection.

Every tool now publishes a JSON Schema for its arguments. That schema is what makes a
tool self-describing, and it is also the shape an MCP server expects, so the same
declaration will carry over when tools are exposed over MCP.

Results are plain dicts, by convention either::

    {"error": "...", "error_type": "INPUT_ERROR"}   # something the caller can fix
    {...}                                            # whatever the tool produces

``error_type`` is one of ERROR_TYPES. Agents branch on it, so it is a small closed
set rather than free text.
"""
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple

#: Why a tool call did not produce a result.
ERROR_TYPES = (
    "INPUT_ERROR",      # the arguments are wrong; the caller can fix them
    "NOT_FOUND",        # the thing asked for does not exist
    "NOT_CONFIGURED",   # a key or dependency is missing; the operator must fix it
    "BLOCKED",          # refused on purpose, e.g. a URL that fails the net guard
    "TIMEOUT",
    "UPSTREAM_ERROR",   # a remote service failed
    "EXECUTION_ERROR",  # the tool ran and failed
)

#: JSON Schema type names mapped to the Python types that satisfy them.
_JSON_TYPES: Dict[str, Tuple[type, ...]] = {
    "string": (str,),
    "number": (int, float),
    "integer": (int,),
    "boolean": (bool,),
    "array": (list, tuple),
    "object": (dict,),
}


def tool_error(message: str, error_type: str = "INPUT_ERROR", **extra: Any) -> Dict[str, Any]:
    """A tool failure in the shape every agent already expects."""
    if error_type not in ERROR_TYPES:
        error_type = "EXECUTION_ERROR"
    payload: Dict[str, Any] = {"error": message, "error_type": error_type}
    payload.update(extra)
    return payload


class BaseTool(ABC):
    tool_id: str
    name: str
    description: str

    #: JSON Schema (draft-07 subset) describing ``execute``'s ``arguments``.
    #: Declared by every tool. The default is deliberately permissive so that a tool
    #: written before this existed still loads rather than failing at import.
    parameters: Dict[str, Any] = {"type": "object", "properties": {}}

    #: True when the tool reaches the network, writes outside the workspace, or
    #: otherwise does something the operator may want to know about.
    side_effects: Tuple[str, ...] = ()

    @abstractmethod
    async def execute(self, arguments: Dict[str, Any]) -> Any:
        ...

    # ---- introspection ---------------------------------------------------

    def describe(self) -> Dict[str, Any]:
        """The tool as a planner, an agent or an MCP server would list it."""
        return {
            "tool_id": self.tool_id,
            "name": self.name,
            "description": self.description,
            "parameters": self.parameters,
            "side_effects": list(self.side_effects),
        }

    @property
    def required_arguments(self) -> List[str]:
        return list(self.parameters.get("required", []))

    # ---- argument checking -----------------------------------------------

    def validate_arguments(self, arguments: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Check ``arguments`` against ``parameters``; return an error dict or None.

        Only the parts of JSON Schema the tools actually use are enforced: required
        keys, types, and enums. A validator that silently ignores the rest is honest
        about what it checks; one that pretends to be complete is not.
        """
        if not isinstance(arguments, dict):
            return tool_error(
                f"{self.tool_id} expects an object of arguments, got "
                f"{type(arguments).__name__}")

        schema = self.parameters or {}
        properties: Dict[str, Any] = schema.get("properties", {})

        missing = [key for key in schema.get("required", [])
                   if arguments.get(key) in (None, "")]
        if missing:
            return tool_error(
                f"{self.tool_id} requires {', '.join(sorted(missing))}. "
                f"Accepted arguments: {', '.join(sorted(properties)) or 'none'}.")

        for key, value in arguments.items():
            spec = properties.get(key)
            if not spec or value is None:
                continue  # unknown keys are ignored, not rejected

            expected = spec.get("type")
            if expected and expected in _JSON_TYPES:
                # bool is a subclass of int in Python; a flag is not a number.
                if expected in ("number", "integer") and isinstance(value, bool):
                    return tool_error(
                        f"{self.tool_id}: '{key}' must be {expected}, got boolean")
                if not isinstance(value, _JSON_TYPES[expected]):
                    return tool_error(
                        f"{self.tool_id}: '{key}' must be {expected}, got "
                        f"{type(value).__name__}")

            allowed = spec.get("enum")
            if allowed and value not in allowed:
                return tool_error(
                    f"{self.tool_id}: '{key}' must be one of "
                    f"{', '.join(map(str, allowed))}; got {value!r}")

        return None

    async def __call__(self, arguments: Dict[str, Any]) -> Any:
        """Validate, then execute. Prefer this over calling ``execute`` directly."""
        problem = self.validate_arguments(arguments)
        if problem is not None:
            return problem
        return await self.execute(arguments)
