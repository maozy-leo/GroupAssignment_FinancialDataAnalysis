"""Versioned local JSON interface shared by external research clients and the UI server."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from flask import Blueprint, Flask, Response, jsonify, request

from .agent import AgentError
from .service import ResearchService


def _payload(required: dict[str, type], optional: Mapping[str, type] | None = None) -> dict:
    values = request.get_json(silent=True)
    if not isinstance(values, dict):
        raise ValueError("请求体应为 JSON 对象。")
    types = required | dict(optional or {})
    for name, expected in types.items():
        if name not in required and name not in values:
            continue
        if not isinstance(values.get(name), expected):
            raise ValueError(f"{name} 须为 {expected.__name__} 类型。")
    if set(values) - set(types):
        raise ValueError("请求中包含未定义的字段。")
    return values


def register_api(server: Flask, service: ResearchService) -> None:
    """Attach synchronous research endpoints under /api/v1 to a local Flask server.

    Args:
        server: Flask application backing this Dash session.
        service: Workspace which stores immutable market and experiment records.
    """
    api = Blueprint("stock_research_v1", __name__, url_prefix="/api/v1")

    @api.errorhandler(ValueError)
    def invalid(error: ValueError) -> tuple[Response, int]:
        return jsonify({"error": str(error)}), 400

    @api.errorhandler(AgentError)
    @api.errorhandler(RuntimeError)
    def unavailable(error: RuntimeError) -> tuple[Response, int]:
        return jsonify({"error": str(error)}), 502

    @api.get("/catalog")
    def catalog() -> Response:
        return jsonify(service.catalog())

    @api.get("/snapshots")
    def snapshots() -> Response:
        return jsonify(service.snapshots())

    @api.get("/snapshots/<snapshot_id>")
    def snapshot(snapshot_id: str) -> Response:
        return jsonify(service.snapshot(snapshot_id))

    @api.post("/snapshots")
    def refresh() -> tuple[Response, int]:
        body = _payload({"symbols": list, "start": str, "end": str})
        if not all(isinstance(symbol, str) for symbol in body["symbols"]):
            raise ValueError("symbols 应为股票代码字符串列表。")
        return jsonify({"snapshot_id": service.refresh(**body)}), 201

    @api.post("/plans")
    def plan() -> Response:
        body = _payload(
            {"prompt": str, "snapshot_id": str, "start": str, "end": str},
            {"current_plan": dict, "parent_run_id": str},
        )
        return jsonify(service.suggest(**body))

    @api.get("/runs")
    def history() -> Response:
        return jsonify(service.history(int(request.args.get("limit", "40"))))

    @api.post("/runs")
    def run() -> tuple[Response, int]:
        body = _payload(
            {"plan": dict, "snapshot_id": str, "start": str, "end": str},
            {"parent_run_id": str},
        )
        return jsonify({"run_id": service.run(**body)}), 201

    @api.get("/runs/<run_id>")
    def manifest(run_id: str) -> Response:
        return jsonify(service.get_run(run_id))

    @api.post("/runs/<run_id>/holdout")
    def holdout(run_id: str) -> tuple[Response, int]:
        body = _payload({"start": str, "end": str})
        return jsonify({"run_id": service.holdout(run_id, **body)}), 201

    @api.get("/runs/<run_id>/tables/<node>/<table>")
    def records(run_id: str, node: str, table: str) -> Response:
        limit = int(request.args.get("limit", "100"))
        offset = int(request.args.get("offset", "0"))
        frame, total = service.table_page(
            run_id,
            node,
            table,
            limit,
            offset,
        )
        rows: list[dict[str, Any]] = json.loads(frame.to_json(orient="records", date_format="iso"))
        return jsonify({"columns": list(frame), "total": total, "offset": offset, "rows": rows})

    server.register_blueprint(api)
