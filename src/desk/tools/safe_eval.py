"""Safe AST-based arithmetic expression evaluator (no eval/exec)."""

from __future__ import annotations

import ast
import operator
import re
from typing import Any

_BIN_OPS: dict[type[ast.operator], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS: dict[type[ast.unaryop], Any] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_SAFE_FUNCS: dict[str, Any] = {
    "round": round,
    "min": min,
    "max": max,
    "abs": abs,
}


class UnsafeExpressionError(ValueError):
    """Raised when an expression uses disallowed syntax or operations."""


def safe_calculate(expression: str) -> float:
    """Evaluate a pure arithmetic expression safely using Python's AST."""
    cleaned = re.sub(r"(?<=\d),(?=\d)", "", expression.strip()).replace("₹", "")
    if not cleaned or len(cleaned) > 256:
        raise UnsafeExpressionError("Expression must be 1..256 characters.")
    try:
        tree = ast.parse(cleaned, mode="eval")
    except SyntaxError as exc:
        raise UnsafeExpressionError(f"Invalid arithmetic syntax: {exc}") from exc

    def _eval(node: ast.AST) -> int | float:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
            left = _eval(node.left)
            right = _eval(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise UnsafeExpressionError("Exponent too large.")
            if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
                raise UnsafeExpressionError("Division by zero.")
            return _BIN_OPS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
            return _UNARY_OPS[type(node.op)](_eval(node.operand))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _SAFE_FUNCS:
            if node.keywords:
                raise UnsafeExpressionError("Keyword arguments are not allowed.")
            args = [_eval(a) for a in node.args]
            return float(_SAFE_FUNCS[node.func.id](*args))
        raise UnsafeExpressionError(f"Disallowed expression node: {type(node).__name__}")

    result = float(_eval(tree))
    return round(result, 6)
