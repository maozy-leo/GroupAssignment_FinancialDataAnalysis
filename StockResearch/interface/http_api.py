"""Versioned local JSON interface shared by external research clients and the UI server."""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from flask import Blueprint, Flask, Response, jsonify, request

from StockResearch.agent import AgentError
from StockResearch.research_skills import skill_catalog
from StockResearch.service import ResearchService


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

    @api.get("/skills")
    def skills() -> Response:
        return jsonify(skill_catalog())

    @api.get("/skills/<name>")
    def skill_details(name: str) -> Response:
        from StockResearch.skills import load_skill

        return jsonify(load_skill(name))

    @api.post("/skills/<name>/compose")
    def compile_skill(name: str) -> Response:
        from StockResearch.skills import compose_skill

        body = _payload({"alias": str, "bindings": dict, "options": dict})
        return jsonify(compose_skill(name=name, **body))

    @api.get("/jobs/<identifier>")
    def job_status(identifier: str) -> Response:
        return jsonify(service.jobs.get(identifier))

    @api.get("/sessions")
    def sessions() -> Response:
        return jsonify(service.sessions(int(request.args.get("limit", "60"))))

    @api.post("/sessions")
    def create_session() -> tuple[Response, int]:
        body = _payload({}, {"title": str, "run_id": str}) if request.data else {}
        return jsonify(service.new_session(**body)), 201

    @api.get("/sessions/<session_id>")
    def session(session_id: str) -> Response:
        return jsonify(service.session(session_id))

    @api.post("/sessions/<session_id>/messages")
    def respond(session_id: str) -> Response:
        body = _payload(
            {"prompt": str},
            {
                "snapshot_id": str,
                "start": str,
                "end": str,
                "factor_pins": dict,
                "selected_skills": list,
            },
        )
        return jsonify(service.respond(session_id, **body))

    @api.post("/sessions/<session_id>/execute")
    def execute_session(session_id: str) -> Response:
        return jsonify(service.execute_session(session_id))

    @api.get("/factors/catalog")
    def factor_catalog() -> Response:
        return jsonify(service.factor_catalog())

    @api.get("/factors/snapshots")
    def factor_snapshots() -> Response:
        return jsonify(service.factor_snapshots(request.args.get("snapshot_id")))

    @api.post("/factors/snapshots")
    def acquire_factors() -> tuple[Response, int]:
        body = _payload({"snapshot_id": str, "provider": str, "names": list})
        return jsonify(service.acquire_factors(**body)), 201

    @api.get("/factors/snapshots/<vintage>")
    def factor_manifest(vintage: str) -> Response:
        return jsonify(service.factors.describe(vintage))

    @api.get("/factors/snapshots/<vintage>/values")
    def factor_values(vintage: str) -> Response:
        limit = int(request.args.get("limit", "100"))
        offset = int(request.args.get("offset", "0"))
        if not 1 <= limit <= 1000 or offset < 0:
            raise ValueError("limit 须介于 1 与 1000 之间，offset 应非负。")
        frame = (
            service.factor_values(vintage, request.args.get("key", ""))
            .rename_axis("date")
            .reset_index()
        )
        part = frame.iloc[offset : offset + limit]
        return jsonify(
            {
                "columns": list(frame),
                "total": len(frame),
                "offset": offset,
                "rows": json.loads(part.to_json(orient="records", date_format="iso")),
            }
        )

    @api.get("/snapshots")
    def snapshots() -> Response:
        return jsonify(service.snapshots())

    @api.get("/datahub/status")
    def local_data_status() -> Response:
        return jsonify(service.hub.status())

    @api.post("/datahub/sync")
    def sync_latest_session() -> tuple[Response, int]:
        return jsonify(service.jobs.submit("sync_market_day", {})), 202

    @api.post("/backtests/factors")
    def factor_backtest() -> tuple[Response, int]:
        from StockResearch.backtesting.lab import validate_request

        body = request.get_json(silent=True)
        return jsonify(service.jobs.submit("factor_backtest", validate_request(service, body))), 202

    @api.post("/backtests/portfolios")
    def portfolio_backtest() -> tuple[Response, int]:
        from StockResearch.backtesting.portfolio import validate_portfolio

        body = validate_portfolio(service, request.get_json(silent=True))
        return jsonify(service.jobs.submit("portfolio_backtest", body)), 202

    @api.get("/warehouse/status")
    def warehouse_status() -> Response:
        return jsonify(service.warehouse_status())

    @api.post("/warehouse/snapshots")
    def warehouse_subset() -> tuple[Response, int]:
        body = _payload({"symbols": list, "start": str, "end": str})
        return jsonify({"snapshot_id": service.warehouse_subset(**body)}), 201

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
