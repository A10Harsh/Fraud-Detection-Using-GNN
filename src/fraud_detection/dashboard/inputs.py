"""Small CSV inputs use the backend's actual serving schema, never inferred columns."""

from __future__ import annotations

import csv
import io
import math


def field_type(specification: dict) -> str:
    choices = specification.get("anyOf", [specification])
    return next(choice["type"] for choice in choices if choice.get("type") != "null")


def convert_value(value: str, specification: dict) -> object:
    if value == "":
        return None
    kind = field_type(specification)
    if kind == "boolean":
        if value.lower() not in {"true", "false"}:
            raise ValueError("Boolean fields must be true or false")
        return value.lower() == "true"
    if kind == "integer":
        return int(value)
    if kind == "number":
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("Numbers must be finite")
        return number
    return value


def parse_csv(content: bytes, contract: dict) -> list[dict]:
    if len(content) > contract["body_limit"]:
        raise ValueError("CSV exceeds the request-size limit")
    try:
        reader = csv.DictReader(io.StringIO(content.decode("utf-8-sig")))
        properties = contract["schema"]["properties"]
        if (
            reader.fieldnames is None
            or set(reader.fieldnames) != set(properties)
            or len(reader.fieldnames) != len(properties)
        ):
            raise ValueError(
                "CSV columns must match the serving contract exactly; "
                "labels are forbidden"
            )
        rows = []
        for index, row in enumerate(reader, 2):
            if len(rows) >= contract["batch_limit"]:
                raise ValueError(
                    "CSV batch limit exceeded; never split a tied timestamp group"
                )
            if None in row or any(value is None for value in row.values()):
                raise ValueError(
                    f"CSV row {index} has an inconsistent number of columns"
                )
            try:
                rows.append(
                    {
                        name: convert_value(row[name], specification)
                        for name, specification in properties.items()
                    }
                )
            except ValueError as exc:
                raise ValueError(f"Invalid CSV value on row {index}") from exc
        if not rows:
            raise ValueError("CSV has no transaction rows")
        return rows
    except UnicodeDecodeError as exc:
        raise ValueError("CSV must use UTF-8 encoding") from exc


def csv_bytes(rows: list[dict]) -> bytes:
    """Escape spreadsheet formula prefixes in downloadable text fields."""
    if not rows:
        return b""
    output = io.StringIO()
    writer = csv.DictWriter(output, fieldnames=list(rows[0]))
    writer.writeheader()
    for row in rows:
        writer.writerow(
            {
                key: "'" + value
                if isinstance(value, str) and value.startswith(("=", "+", "-", "@"))
                else value
                for key, value in row.items()
            }
        )
    return output.getvalue().encode()
