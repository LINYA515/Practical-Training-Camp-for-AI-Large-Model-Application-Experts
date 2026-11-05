"""Conservative answer serialization, structural checks, and explicit arithmetic."""

from decimal import Decimal, InvalidOperation, Inexact, ROUND_HALF_UP, localcontext
import json
import re


NUMBER_RE = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?\Z", re.ASCII)
GROUPED_NUMBER_RE = re.compile(r"[+-]?\d{1,3}(?:,\d{3})+(?:\.\d+)?\Z", re.ASCII)
CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


def _decimal(value):
    if isinstance(value, bool) or not isinstance(value, (str, int, float, Decimal)):
        raise ValueError("Expected an explicit numeric value")
    text = str(value).strip()
    if not NUMBER_RE.fullmatch(text):
        raise ValueError(f"Not a plain number: {text!r}")
    number = Decimal(text)
    if not number.is_finite():
        raise ValueError("Numbers must be finite")
    return number


def _decimal_text(number):
    text = format(number, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return "0" if number == 0 else text


def _invalid_constant(value):
    raise ValueError(f"Non-finite JSON number: {value}")


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key!r}")
        result[key] = value
    return result


def _load_json(value):
    return json.loads(value, parse_float=Decimal, parse_constant=_invalid_constant,
                      object_pairs_hook=_unique_object)


def _json_text(value):
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float, Decimal)):
        return _decimal_text(_decimal(value))
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, list):
        return "[" + ",".join(_json_text(item) for item in value) + "]"
    if isinstance(value, dict):
        if any(not isinstance(key, str) for key in value):
            raise ValueError("JSON object keys must be strings")
        return "{" + ",".join(json.dumps(key, ensure_ascii=False) + ":" + _json_text(item)
                                for key, item in value.items()) + "}"
    raise ValueError(f"Unsupported JSON value type: {type(value).__name__}")


def normalize_answer(question: dict, value: object) -> str:
    """Normalize syntax only; never infer missing values, units, or table geometry."""
    if value is None:
        return ""
    answer_format = question["answer_format"]
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return ""
    if answer_format == "string":
        if isinstance(value, str):
            return value
        return _decimal_text(_decimal(value))
    if answer_format == "number":
        if isinstance(value, str) and GROUPED_NUMBER_RE.fullmatch(value):
            value = value.replace(",", "")
        return _decimal_text(_decimal(value))
    if answer_format in {"json", "json_array"}:
        if isinstance(value, str):
            fence = re.fullmatch(r"```(?:json)?\s*\n?(.*?)\n?```", value, flags=re.DOTALL | re.IGNORECASE)
            value = _load_json(fence.group(1).strip() if fence else value)
        if answer_format == "json_array" and not isinstance(value, list):
            raise ValueError("json_array answers must contain a JSON array")
        if answer_format == "json_array":
            if any(isinstance(item, (dict, list)) for item in value):
                raise ValueError("json_array entries must be simple scalar values")
            value = ["" if item is None else item for item in value]
        if str(question.get("id")) == "859":
            if isinstance(value, bool) or not isinstance(value, (int, float, Decimal)):
                raise ValueError("ID 859 requires a JSON numeric count")
        return _json_text(value)
    raise ValueError(f"Unknown answer format: {answer_format!r}")


def _integer(value, minimum):
    return isinstance(value, int) and not isinstance(value, bool) and value >= minimum


def _validate_structure(value):
    errors = []
    if not isinstance(value, dict):
        return ["structure: expected an object"]
    if not {"row_count", "col_count", "cells"}.issubset(value):
        return ["structure: row_count, col_count, cells are required"]
    rows, columns, cells = value["row_count"], value["col_count"], value["cells"]
    if not _integer(rows, 1) or not _integer(columns, 1):
        return ["structure: full-table dimensions must be positive integers"]
    if not isinstance(cells, list) or not cells:
        return ["structure: cells must be a nonempty list"]
    rectangles = []
    for index, cell in enumerate(cells):
        label = f"structure: cells[{index}]"
        if not isinstance(cell, dict) or not {"text", "row", "col", "rowspan", "colspan"}.issubset(cell):
            errors.append(f"{label} is missing required fields")
            continue
        if not isinstance(cell["text"], str):
            errors.append(f"{label}.text must be a string")
        if not all(_integer(cell[key], minimum) for key, minimum in
                   (("row", 0), ("col", 0), ("rowspan", 1), ("colspan", 1))):
            errors.append(f"{label} requires zero-based integer coordinates and positive integer spans")
            continue
        top, left = cell["row"], cell["col"]
        bottom, right = top + cell["rowspan"], left + cell["colspan"]
        if bottom > rows or right > columns:
            errors.append(f"{label} exceeds the full-table dimensions")
            continue
        for prior_index, prior_top, prior_left, prior_bottom, prior_right in rectangles:
            if top < prior_bottom and prior_top < bottom and left < prior_right and prior_left < right:
                errors.append(f"{label} overlaps cells[{prior_index}]")
                break
        rectangles.append((index, top, left, bottom, right))
    return errors


def validate_answer(question: dict, answer: str) -> list[str]:
    if not isinstance(answer, str):
        return ["type: answer must be a string"]
    if not answer.strip():
        return ["missing"]
    errors = []
    if len(answer) > 32767:
        errors.append("length: answer exceeds the Excel limit of 32767 characters")
    if CONTROL_RE.search(answer):
        errors.append("text: answer contains an XML-incompatible control character")
    answer_format = question["answer_format"]
    try:
        if answer_format == "number":
            _decimal(answer)
        elif answer_format in {"json", "json_array"}:
            value = _load_json(answer)
            if answer_format == "json_array" and not isinstance(value, list):
                errors.append("json_array: expected an array")
            elif answer_format == "json_array":
                if any(item is None or isinstance(item, (dict, list)) for item in value):
                    errors.append("json_array: entries must be simple scalars; blank cells require empty strings")
            if str(question.get("id")) == "859":
                if (isinstance(value, bool) or not isinstance(value, (int, Decimal))
                        or value < 0 or value != int(value)):
                    errors.append("count: ID 859 requires a nonnegative JSON integer")
            elif question.get("question_type") == "structure":
                errors.extend(_validate_structure(value))
        elif answer_format != "string":
            errors.append(f"format: unknown answer format {answer_format!r}")
    except (ValueError, InvalidOperation, TypeError) as error:
        errors.append(f"format: {error}")
    return errors


def calculate(spec: dict) -> str:
    """Calculate stated operands; growth_rate uses [new, old], percent multiplies by 100.

    ``digits`` requests ROUND_HALF_UP decimal places. Without it, inexact
    arithmetic raises instead of silently choosing a precision for the answer.
    The returned text contains no unit or percent symbol.
    """
    operation = spec.get("op")
    if operation not in {"sum", "difference", "ratio", "growth_rate", "product"}:
        raise ValueError("Unsupported arithmetic operation")
    raw_values = spec.get("values")
    if not isinstance(raw_values, list) or not raw_values:
        raise ValueError("values must be a nonempty list of explicit numbers")
    if operation in {"difference", "ratio", "growth_rate"} and len(raw_values) != 2:
        raise ValueError(f"{operation} requires exactly two operands")
    values = [_decimal(value) for value in raw_values]
    scale = _decimal(spec.get("scale", "1"))
    digits = spec.get("digits")
    if digits is not None and (not _integer(digits, 0) or digits > 1000):
        raise ValueError("digits must be an integer between 0 and 1000")
    percent = spec.get("percent", False)
    if not isinstance(percent, bool):
        raise ValueError("percent must be a boolean")
    precision = max(50, sum(len(number.as_tuple().digits) + abs(number.as_tuple().exponent)
                            for number in values + [scale]) + (digits or 0) + 20)
    try:
        with localcontext() as context:
            context.prec = precision
            context.traps[Inexact] = digits is None
            if operation == "sum":
                result = sum(values, Decimal(0))
            elif operation == "difference":
                result = values[0] - values[1]
            elif operation == "product":
                result = Decimal(1)
                for value in values:
                    result *= value
            else:
                if values[1] == 0:
                    raise ValueError("Division by zero")
                numerator = values[0] - values[1] if operation == "growth_rate" else values[0]
                result = (numerator * scale * (100 if percent else 1)) / values[1]
            if operation not in {"ratio", "growth_rate"}:
                result *= scale
                if percent:
                    result *= 100
            if digits is not None:
                result = result.quantize(Decimal(1).scaleb(-digits), rounding=ROUND_HALF_UP)
                return format(result, "f")
            return _decimal_text(result)
    except Inexact as error:
        raise ValueError("Non-terminating result requires explicitly stated digits") from error
