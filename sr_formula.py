"""Compile a restricted PySR expression into a callable."""

import ast
import math
import re

import numpy as np

_ALLOWED_FUNCTIONS = {"square", "abs", "sqrtabs", "logabs1", "min", "max"}
_VARIABLE = re.compile(r"x(\d+)")


def _is_finite_number(value):
    return (isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value))


def _normalize(text):
    return text.replace("^", "**")


def _compile(node, width, vector):
    if isinstance(node, ast.Expression):
        return _compile(node.body, width, vector)

    if isinstance(node, ast.Constant):
        if not _is_finite_number(node.value):
            raise ValueError("invalid numeric literal")
        value = float(node.value)
        return lambda row, value=value: value

    if isinstance(node, ast.Num):  # Compatibility with older Python ASTs.
        if not _is_finite_number(node.n):
            raise ValueError("invalid numeric literal")
        value = float(node.n)
        return lambda row, value=value: value

    if isinstance(node, ast.Name):
        match = _VARIABLE.fullmatch(node.id)
        if match is None:
            raise ValueError("invalid name")
        index = int(match.group(1))
        if index < 0 or index >= width:
            raise ValueError("variable index out of range")
        if vector:
            return lambda row, index=index: np.asarray(row[index], dtype=float)
        return lambda row, index=index: float(row[index])

    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        operand = _compile(node.operand, width, vector)
        if isinstance(node.op, ast.UAdd):
            return lambda row, operand=operand: +operand(row)
        return lambda row, operand=operand: -operand(row)

    if isinstance(node, ast.BinOp):
        left = _compile(node.left, width, vector)
        right = _compile(node.right, width, vector)
        if isinstance(node.op, ast.Add):
            return lambda row, left=left, right=right: left(row) + right(row)
        if isinstance(node.op, ast.Sub):
            return lambda row, left=left, right=right: left(row) - right(row)
        if isinstance(node.op, ast.Mult):
            return lambda row, left=left, right=right: left(row) * right(row)
        if isinstance(node.op, ast.Div):
            return lambda row, left=left, right=right: left(row) / right(row)
        if isinstance(node.op, ast.Pow):
            exponent_node = node.right
            if isinstance(exponent_node, ast.Constant):
                exponent = exponent_node.value
            elif isinstance(exponent_node, ast.Num):
                exponent = exponent_node.n
            else:
                raise ValueError("invalid power exponent")
            if not _is_finite_number(exponent) or exponent != 2:
                raise ValueError("only square powers are allowed")
            base = left
            if vector:
                return lambda row, base=base: np.square(base(row))
            return lambda row, base=base: base(row) * base(row)
        raise ValueError("invalid binary operator")

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in _ALLOWED_FUNCTIONS:
            raise ValueError("invalid function")
        if node.keywords:
            raise ValueError("keyword arguments are not allowed")
        arguments = [_compile(argument, width, vector) for argument in node.args]
        name = node.func.id

        if name == "square":
            if len(arguments) != 1:
                raise ValueError("square expects one argument")
            operand = arguments[0]
            if vector:
                return lambda row, operand=operand: np.square(operand(row))
            return lambda row, operand=operand: operand(row) * operand(row)

        if name == "abs":
            if len(arguments) != 1:
                raise ValueError("abs expects one argument")
            operand = arguments[0]
            if vector:
                return lambda row, operand=operand: np.abs(operand(row))
            return lambda row, operand=operand: abs(operand(row))

        if name == "sqrtabs":
            if len(arguments) != 1:
                raise ValueError("sqrtabs expects one argument")
            operand = arguments[0]
            if vector:
                return lambda row, operand=operand: np.sqrt(np.abs(operand(row)))
            return lambda row, operand=operand: math.sqrt(abs(operand(row)))

        if name == "logabs1":
            if len(arguments) != 1:
                raise ValueError("logabs1 expects one argument")
            operand = arguments[0]
            if vector:
                return lambda row, operand=operand: np.log1p(np.abs(operand(row)))
            return lambda row, operand=operand: math.log1p(abs(operand(row)))

        if name in ("min", "max"):
            if len(arguments) != 2:
                raise ValueError("min and max expect two arguments")
            first, second = arguments
            if vector:
                if name == "min":
                    return lambda row, first=first, second=second: np.minimum(first(row), second(row))
                return lambda row, first=first, second=second: np.maximum(first(row), second(row))
            if name == "min":
                return lambda row, first=first, second=second: min(first(row), second(row))
            return lambda row, first=first, second=second: max(first(row), second(row))

        raise ValueError("invalid function")

    raise ValueError("invalid expression")


def compile_formula(text, width, vector=False):
    if not isinstance(text, str):
        raise ValueError("formula must be a string")
    if not isinstance(width, int) or isinstance(width, bool) or width < 0:
        raise ValueError("width must be a non-negative integer")
    if not isinstance(vector, bool):
        raise ValueError("vector must be a boolean")

    source = _normalize(text)
    try:
        tree = ast.parse(source, mode="eval")
    except (SyntaxError, ValueError) as exc:
        raise ValueError("invalid formula syntax") from exc

    return _compile(tree, width, vector)