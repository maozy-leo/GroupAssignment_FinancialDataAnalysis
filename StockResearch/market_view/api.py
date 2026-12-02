"""Versioned local read API and explicit on-demand market brief generation."""

from __future__ import annotations

from datetime import date
from typing import Any

from flask import Blueprint, Flask, Response, jsonify, request

from ..agent import AgentError
from .analytics import MarketReader
from .brief import MarketBriefAgent


def _date(required: bool = False) -> str | None:
    day = request.args.get("date")
    if day is None and not required:
        return None
    if not day:
        raise ValueError("需要 date 查询参数（YYYY-MM-DD）。")
    if len(day) != 10 or date.fromisoformat(day).isoformat() != day:
        raise ValueError("交易日使用 YYYY-MM-DD 格式。")
    return day


def register_api(server: Flask, service: Any) -> None:
    """Expose daily market, stock, sector and independent market brief endpoints."""
    api = Blueprint(
        "market_view_v1",
        __name__,
        url_prefix="/api/v1/market",
        static_folder="assets",
        static_url_path="/assets",
    )

    @api.errorhandler(ValueError)
    @api.errorhandler(FileNotFoundError)
    def invalid(error: ValueError) -> tuple[Response, int]:
        return jsonify({"error": str(error)}), 400

    @api.errorhandler(AgentError)
    def agent_error(error: AgentError) -> tuple[Response, int]:
        return jsonify({"error": str(error)}), 502

    @api.get("/overview")
    def overview() -> Response:
        return jsonify(MarketReader(service.directory).overview(_date()))

    @api.get("/stock-map")
    def stock_map() -> Response:
        return jsonify(
            MarketReader(service.directory).stock_map(
                _date(True),
                industry=request.args.get("industry"),
                order=request.args.get("order", "amount"),
                search=request.args.get("search", ""),
            )
        )

    @api.get("/stocks/<symbol>")
    def stock(symbol: str) -> Response:
        return jsonify(
            MarketReader(service.directory).stock(
                symbol, _date(True), int(request.args.get("sessions", "60"))
            )
        )

    @api.get("/industries/<name>")
    def industry(name: str) -> Response:
        return jsonify(
            MarketReader(service.directory).industry(
                name, _date(True), int(request.args.get("sessions", "60"))
            )
        )

    @api.post("/brief")
    def brief() -> Response:
        report = MarketReader(service.directory).overview(_date(True))
        return jsonify(MarketBriefAgent(service.directory).generate(report))

    @api.get("/brief")
    def cached_brief() -> tuple[Response, int]:
        report = MarketReader(service.directory).overview(_date(True))
        existing = MarketBriefAgent(service.directory).cached(report)
        if existing is None:
            return jsonify({"date": report["date"], "available": False}), 404
        return jsonify(existing), 200

    server.register_blueprint(api)
