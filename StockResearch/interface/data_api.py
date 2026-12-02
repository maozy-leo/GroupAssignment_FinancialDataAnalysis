"""Bounded HTTP reads of the same local market data used by research."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pandas as pd
from flask import Blueprint, Flask, Response, jsonify, request

if TYPE_CHECKING:
    from ..service import ResearchService


def page(frame: pd.DataFrame) -> dict:
    """Serialize a stable page with native null values and ISO trading dates.

    Args:
        frame: An already bounded local data slice [stock observations, fields].

    Returns:
        Protocol version, total rows, pagination, column names and records.
    """
    limit = int(request.args.get("limit", 100))
    offset = int(request.args.get("offset", 0))
    if not 1 <= limit <= 1000 or offset < 0:
        raise ValueError("limit 应在 1 至 1000 之间，offset 应非负。")
    part = frame.iloc[offset : offset + limit].copy()
    for field in ("date", "as_of"):
        if field in part:
            part[field] = pd.to_datetime(part[field]).dt.strftime("%Y-%m-%d")
    return {
        "protocol": 1,
        "total": len(frame),
        "limit": limit,
        "offset": offset,
        "columns": list(frame),
        "rows": json.loads(part.to_json(orient="records", date_format="iso", double_precision=15)),
    }


def register_api(server: Flask, service: ResearchService) -> None:
    """Register session, industry membership and raw daily-bar reads.

    Args:
        server: Main application server.
        service: Local workspace providing the unified DataHub.
    """
    api = Blueprint("quant_lab_data_reads", __name__, url_prefix="/api/v1/datahub")

    @api.errorhandler(ValueError)
    def invalid(error: ValueError) -> tuple:
        return jsonify(error=str(error)), 400

    @api.get("/calendar")
    def calendar() -> Response:
        start, end = request.args.get("start", ""), request.args.get("end", "")
        days = service.hub.sessions(start, end)
        return jsonify(
            protocol=1,
            timezone="Asia/Shanghai",
            sessions=days,
            calendar_complete=service.hub.covers_calendar(start, end),
        )

    @api.get("/days/<day>/bars")
    def bars(day: str) -> Response:
        symbols = request.args.getlist("symbol") or None
        frame = service.hub.bars(symbols, day, day).sort_values("symbol")
        coverage = service.hub.day(day)
        if coverage["date"] != day:
            known_calendar = service.hub.covers_calendar(day, day)
            is_session = bool(service.hub.sessions(day, day)) if known_calendar else None
            expected = len(service.hub.symbols(day)) if is_session else None
            coverage = {
                "date": day,
                "source": "BaoStock",
                "is_session": is_session,
                "expected": 0 if is_session is False else expected or None,
                "observed": 0,
                "complete": False,
                "latest_observed_session": coverage["date"],
            }
        return jsonify(
            page(frame) | {"coverage": coverage, "price_unit": "CNY", "volume_unit": "shares"}
        )

    @api.get("/stocks")
    def stocks() -> Response:
        only_complete = request.args.get("historical_partitions_only", "false").lower()
        if only_complete not in {"true", "false"}:
            raise ValueError("historical_partitions_only 应为 true 或 false。")
        result = service.search_local_stocks(
            as_of=request.args.get("date"),
            query=request.args.get("q", ""),
            industry=request.args.get("industry", ""),
            limit=int(request.args.get("limit", 30)),
            offset=int(request.args.get("offset", 0)),
            historical_partitions_only=only_complete == "true",
        )
        return jsonify(protocol=1, **result)

    @api.get("/industries")
    def industries() -> Response:
        day = request.args.get("date") or service.hub.day().get("date")
        if not day:
            return jsonify(
                page(
                    pd.DataFrame(columns=["as_of", "date", "symbol", "industry", "classification"])
                )
            )
        frame = service.hub.sectors(day, request.args.getlist("symbol") or None)
        return jsonify(page(frame.sort_values("symbol")) | {"requested_as_of": day})

    server.register_blueprint(api)
