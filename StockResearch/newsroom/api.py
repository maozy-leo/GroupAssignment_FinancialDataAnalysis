"""Versioned local JSON interface to news evidence, jobs and observed equity factors."""

from __future__ import annotations

from typing import Any

from flask import Blueprint, Flask, jsonify, request

from .desk import NewsDesk
from .sources import ITEM_LIMIT, SOURCES


def register_api(server: Flask, service: Any) -> None:
    """Attach news queries, asynchronous retrieval and explicit factor publication.

    Args:
        server: Local Flask application.
        service: Active stock research workspace shared with the dashboard.

    Returns:
        None. The application receives the /api/v1/news routes.
    """
    bp = Blueprint(
        "local_newsroom",
        __name__,
        url_prefix="/api/v1/news",
        static_folder="assets",
    )

    @bp.errorhandler(ValueError)
    @bp.errorhandler(TypeError)
    @bp.errorhandler(KeyError)
    def bad_request(error: Exception) -> tuple:
        return jsonify(error=str(error)), 400

    @bp.get("/feed")
    def feed() -> Any:
        """Return general headlines or the feed for the requested issuer."""
        from .feed import latest

        symbol, name = NewsDesk(service).resolve(request.args.get("symbol"))
        return jsonify(latest(symbol, name if symbol else ""))

    @bp.get("/sources")
    def sources() -> Any:
        return jsonify(sources=SOURCES, evidence_limit=ITEM_LIMIT, maximum_days=7)

    @bp.get("/reports")
    def reports() -> Any:
        desk = NewsDesk(service)
        scope, _ = desk.resolve(request.args.get("symbol"))
        rows = desk.archive.history(scope or "market", int(request.args.get("limit", 30)))
        return jsonify(
            [
                {
                    key: row[key]
                    for key in (
                        "id",
                        "scope",
                        "name",
                        "status",
                        "available_at",
                        "model",
                        "sources",
                        "metrics",
                        "profile",
                    )
                }
                for row in rows
            ]
        )

    @bp.get("/reports/<identifier>")
    def report(identifier: str) -> Any:
        return jsonify(NewsDesk(service).archive.get(identifier))

    @bp.post("/refresh")
    def refresh() -> Any:
        body = request.get_json()
        if not isinstance(body, dict) or set(body) - {"symbol", "days", "sources"}:
            raise ValueError("仅接受 symbol、days、sources。")
        payload = NewsDesk(service).normalize(**body)
        return jsonify(service.jobs.submit("newsroom_refresh", payload)), 202

    @bp.post("/reports/<identifier>/factors")
    def publish(identifier: str) -> Any:
        body = request.get_json()
        if not isinstance(body, dict) or set(body) != {"metric"}:
            raise ValueError("请指定指标 metric。")
        return jsonify(NewsDesk(service).publish(identifier, body["metric"]))

    server.register_blueprint(bp)
