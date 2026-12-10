import base64
import json
import logging
import os
import re
import uuid
from collections import defaultdict
from datetime import date, datetime, timezone
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from typing import Any

import boto3
from boto3.dynamodb.conditions import Key
from botocore.exceptions import ClientError

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

DEFAULT_USER_ID = "demo-user"
MAX_USER_ID_LEN = 80
MAX_CATEGORY_LEN = 60
MAX_DESCRIPTION_LEN = 250
MIN_AMOUNT = Decimal("0.00")
MAX_AMOUNT = Decimal("999999999.99")
CURRENCY_QUANTUM = Decimal("0.01")
DEFAULT_PAGE_LIMIT = 50
MAX_PAGE_LIMIT = 100
DATE_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}$")

CORS_HEADERS = {
    "Content-Type": "application/json",
    "Access-Control-Allow-Origin": "*",
    "Access-Control-Allow-Headers": "content-type",
    "Access-Control-Allow-Methods": "GET,POST,OPTIONS",
}

_dynamodb_resource = None


class ValidationError(Exception):
    """Raised when incoming request data fails validation."""


class DecimalEncoder(json.JSONEncoder):
    """JSON encoder that serializes Decimal values cleanly as floats."""

    def default(self, obj: Any) -> Any:
        if isinstance(obj, Decimal):
            return float(obj)
        return super().default(obj)


def _get_table():
    """Return the configured DynamoDB Table resource."""
    global _dynamodb_resource
    table_name = os.environ.get("TABLE_NAME")
    if not table_name:
        raise RuntimeError("TABLE_NAME environment variable is not set")
    if _dynamodb_resource is None:
        _dynamodb_resource = boto3.resource("dynamodb")
    return _dynamodb_resource.Table(table_name)


def _response(status_code: int, body: dict[str, Any]) -> dict[str, Any]:
    """Build an API Gateway HTTP API v2 JSON response with CORS headers."""
    return {
        "statusCode": status_code,
        "headers": CORS_HEADERS,
        "body": json.dumps(body, cls=DecimalEncoder),
    }


def _extract_route(event: dict[str, Any]) -> tuple[str, str]:
    """Extract normalized HTTP method and path from an HTTP API v2 event."""
    request_context = event.get("requestContext") or {}
    http_info = request_context.get("http") or {}

    method = (
        http_info.get("method")
        or event.get("httpMethod")
        or ""
    ).upper()

    raw_path = (
        event.get("rawPath")
        or http_info.get("path")
        or event.get("path")
        or "/"
    )
    path = raw_path.rstrip("/") or "/"
    return method, path


def _parse_json_body(event: dict[str, Any]) -> dict[str, Any]:
    """Decode and parse a JSON object from the API Gateway event body."""
    raw_body = event.get("body")
    if raw_body is None or raw_body == "":
        raise ValidationError("Request body is required and must be valid JSON.")

    if event.get("isBase64Encoded"):
        try:
            raw_body = base64.b64decode(raw_body).decode("utf-8")
        except Exception as exc:
            raise ValidationError("Invalid base64-encoded request body.") from exc

    try:
        parsed = json.loads(raw_body)
    except json.JSONDecodeError as exc:
        raise ValidationError("Request body must be valid JSON.") from exc

    if not isinstance(parsed, dict):
        raise ValidationError("Request body must be a JSON object.")

    return parsed


def _validate_user_id(value: Any, *, allow_empty_as_default: bool = False) -> str:
    """Validate user_id (max 80 chars, defaults to 'demo-user')."""
    if value is None:
        return DEFAULT_USER_ID
    if not isinstance(value, str):
        raise ValidationError("user_id must be a string.")
    cleaned = value.strip()
    if not cleaned:
        if allow_empty_as_default:
            return DEFAULT_USER_ID
        raise ValidationError("user_id cannot be empty.")
    if len(cleaned) > MAX_USER_ID_LEN:
        raise ValidationError(f"user_id must be at most {MAX_USER_ID_LEN} characters.")
    return cleaned


def _validate_category(value: Any) -> str:
    """Validate required category (non-empty string, max 60 chars)."""
    if not isinstance(value, str):
        raise ValidationError("category is required and must be a string.")
    cleaned = value.strip()
    if not cleaned:
        raise ValidationError("category is required and cannot be empty.")
    if len(cleaned) > MAX_CATEGORY_LEN:
        raise ValidationError(f"category must be at most {MAX_CATEGORY_LEN} characters.")
    return cleaned


def _validate_description(value: Any) -> str:
    """Validate optional description (string, max 250 chars)."""
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ValidationError("description must be a string.")
    cleaned = value.strip()
    if len(cleaned) > MAX_DESCRIPTION_LEN:
        raise ValidationError(
            f"description must be at most {MAX_DESCRIPTION_LEN} characters."
        )
    return cleaned


def _validate_amount(value: Any) -> Decimal:
    """Validate monetary amount (> 0 and <= 999999999.99) with 0.01 Decimal precision."""
    if value is None or isinstance(value, bool):
        raise ValidationError("amount is required and must be a positive number.")

    try:
        raw_str = str(value).strip()
        parsed = Decimal(raw_str)
    except (InvalidOperation, ValueError) as exc:
        raise ValidationError("amount must be a valid decimal number.") from exc

    if not parsed.is_finite():
        raise ValidationError("amount must be a finite number.")
    if parsed <= MIN_AMOUNT or parsed > MAX_AMOUNT:
        raise ValidationError("amount must be greater than 0 and at most 999999999.99.")

    quantized = parsed.quantize(CURRENCY_QUANTUM, rounding=ROUND_HALF_UP)
    if quantized <= MIN_AMOUNT:
        raise ValidationError("amount must be at least 0.01.")
    return quantized


def _validate_expense_date(value: Any) -> str:
    """Validate expense_date as YYYY-MM-DD, defaulting to today's UTC date."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return datetime.now(timezone.utc).date().isoformat()
    if not isinstance(value, str):
        raise ValidationError("expense_date must be a string in YYYY-MM-DD format.")

    cleaned = value.strip()
    if not DATE_PATTERN.fullmatch(cleaned):
        raise ValidationError("expense_date must be in YYYY-MM-DD format.")
    try:
        date.fromisoformat(cleaned)
    except ValueError as exc:
        raise ValidationError("expense_date is not a valid calendar date.") from exc

    return cleaned


def _parse_limit(raw_limit: str | None) -> int:
    """Parse optional pagination limit query parameter."""
    if raw_limit is None or raw_limit == "":
        return DEFAULT_PAGE_LIMIT
    try:
        limit = int(raw_limit)
    except ValueError as exc:
        raise ValidationError("limit must be an integer.") from exc
    if limit < 1 or limit > MAX_PAGE_LIMIT:
        raise ValidationError(f"limit must be between 1 and {MAX_PAGE_LIMIT}.")
    return limit


def _encode_next_token(last_key: dict[str, Any] | None) -> str | None:
    """Encode DynamoDB LastEvaluatedKey into an opaque URL-safe token."""
    if not last_key:
        return None
    payload = json.dumps(last_key).encode("utf-8")
    return base64.urlsafe_b64encode(payload).decode("ascii")


def _decode_next_token(token: str | None) -> dict[str, Any] | None:
    """Decode an opaque pagination token back into ExclusiveStartKey."""
    if not token:
        return None
    try:
        raw = base64.urlsafe_b64decode(token.encode("ascii")).decode("utf-8")
        decoded = json.loads(raw)
        if not isinstance(decoded, dict):
            raise ValueError("Token payload is not an object.")
        return decoded
    except Exception as exc:
        raise ValidationError("Invalid next_token pagination parameter.") from exc


def _handle_create_expense(event: dict[str, Any]) -> dict[str, Any]:
    """Create and persist a new expense record in DynamoDB."""
    payload = _parse_json_body(event)

    user_id = _validate_user_id(payload.get("user_id"))
    category = _validate_category(payload.get("category"))
    description = _validate_description(payload.get("description"))
    amount = _validate_amount(payload.get("amount"))
    expense_date = _validate_expense_date(payload.get("expense_date"))

    created_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    expense_id = f"{created_at}#{uuid.uuid4().hex}"

    item = {
        "user_id": user_id,
        "expense_id": expense_id,
        "category": category,
        "description": description,
        "amount": amount,
        "expense_date": expense_date,
        "created_at": created_at,
    }

    table = _get_table()
    table.put_item(Item=item)

    return _response(201, {"message": "Expense created successfully.", "expense": item})


def _handle_list_expenses(event: dict[str, Any]) -> dict[str, Any]:
    """List expenses for a user ordered newest-first with DynamoDB pagination."""
    query_params = event.get("queryStringParameters") or {}
    user_id = _validate_user_id(
        query_params.get("user_id"),
        allow_empty_as_default=True,
    )
    limit = _parse_limit(query_params.get("limit"))
    exclusive_start_key = _decode_next_token(query_params.get("next_token"))

    table = _get_table()
    collected: list[dict[str, Any]] = []
    last_evaluated_key = exclusive_start_key

    while len(collected) < limit:
        remaining = limit - len(collected)
        query_kwargs: dict[str, Any] = {
            "KeyConditionExpression": Key("user_id").eq(user_id),
            "ScanIndexForward": False,
            "Limit": remaining,
        }
        if last_evaluated_key:
            query_kwargs["ExclusiveStartKey"] = last_evaluated_key

        result = table.query(**query_kwargs)
        collected.extend(result.get("Items", []))
        last_evaluated_key = result.get("LastEvaluatedKey")
        if not last_evaluated_key:
            break

    next_token = _encode_next_token(last_evaluated_key)
    return _response(
        200,
        {
            "user_id": user_id,
            "count": len(collected),
            "expenses": collected,
            "next_token": next_token,
        },
    )


def _handle_get_summary(event: dict[str, Any]) -> dict[str, Any]:
    """Aggregate total_spent and sorted spending_by_category across all user pages."""
    query_params = event.get("queryStringParameters") or {}
    user_id = _validate_user_id(
        query_params.get("user_id"),
        allow_empty_as_default=True,
    )

    table = _get_table()
    total_spent = Decimal("0.00")
    category_totals: dict[str, Decimal] = defaultdict(lambda: Decimal("0.00"))
    expense_count = 0
    last_evaluated_key = None

    while True:
        query_kwargs: dict[str, Any] = {
            "KeyConditionExpression": Key("user_id").eq(user_id),
            "ScanIndexForward": False,
        }
        if last_evaluated_key:
            query_kwargs["ExclusiveStartKey"] = last_evaluated_key

        result = table.query(**query_kwargs)
        for item in result.get("Items", []):
            amount = Decimal(str(item.get("amount", "0.00"))).quantize(
                CURRENCY_QUANTUM, rounding=ROUND_HALF_UP
            )
            category = str(item.get("category") or "Uncategorized")
            total_spent += amount
            category_totals[category] += amount
            expense_count += 1

        last_evaluated_key = result.get("LastEvaluatedKey")
        if not last_evaluated_key:
            break

    sorted_categories = {
        cat: amt.quantize(CURRENCY_QUANTUM, rounding=ROUND_HALF_UP)
        for cat, amt in sorted(
            category_totals.items(),
            key=lambda pair: (-pair[1], pair[0].lower()),
        )
    }

    return _response(
        200,
        {
            "user_id": user_id,
            "expense_count": expense_count,
            "total_spent": total_spent.quantize(CURRENCY_QUANTUM, rounding=ROUND_HALF_UP),
            "spending_by_category": sorted_categories,
        },
    )


def lambda_handler(event: dict[str, Any], context: Any) -> dict[str, Any]:
    """AWS Lambda entrypoint for Expense Tracker HTTP API routes."""
    try:
        method, path = _extract_route(event or {})
        logger.info("Handling request: method=%s path=%s", method, path)

        if method == "OPTIONS":
            return _response(200, {"message": "OK"})

        if method == "POST" and path == "/expenses":
            return _handle_create_expense(event)
        if method == "GET" and path == "/expenses":
            return _handle_list_expenses(event)
        if method == "GET" and path == "/summary":
            return _handle_get_summary(event)

        return _response(404, {"error": f"Route not found: {method} {path}"})
    except ValidationError as exc:
        logger.warning("Validation error: %s", exc)
        return _response(400, {"error": str(exc)})
    except ClientError as exc:
        logger.exception("DynamoDB client error: %s", exc)
        return _response(500, {"error": "Database operation failed."})
    except Exception:
        logger.exception("Unhandled exception while processing request")
        return _response(500, {"error": "Internal server error."})
