"""Tools package for Desk (Challenges 6 & 7)."""

from .registry import ToolCallRecord, ToolRegistry, ToolSpec, validate_tool_args
from .safe_eval import UnsafeExpressionError, safe_calculate

__all__ = [
    "ToolCallRecord",
    "ToolRegistry",
    "ToolSpec",
    "UnsafeExpressionError",
    "safe_calculate",
    "validate_tool_args",
]
