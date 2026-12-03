"""Read capital observations and create immutable reconciliation runs using the local warehouse."""

from __future__ import annotations

from flask import Blueprint, Flask, Response, jsonify, request

from .query import CapitalResearch, FIELDS
from .audit import AuditLog
from .coverage import coverage
from .store import EquityStore


def register_api(server: Flask, store: EquityStore, audits: AuditLog | None = None) -> None:
    """Bind the v1 equity-data endpoints to the active local workspace.

    Args:
        server: Main application server.
        store: Canonical local stock capital store.
        audits: Persistent source reconciliation service.
    """
    api = Blueprint("stock_equity_data", __name__, url_prefix="/api/v1/equity-data")

    @api.errorhandler(ValueError)
    def invalid(error: ValueError) -> tuple:
        return jsonify(error=str(error)), 400

    @api.get("/status")
    def status() -> Response:
        return jsonify(protocol=1, **store.status())

    @api.get("/coverage")
    def interval_coverage() -> Response:
        start = request.args.get("start", "")
        end = request.args.get("end", "")
        return jsonify(protocol=1, **coverage(store, start, end))

    @api.get("/schema")
    def schema() -> Response:
        return jsonify(
            protocol=1,
            fields=FIELDS,
            order=["date", "symbol"],
            source="Eastmoney/RPT_VALUEANALYSIS_DET",
        )

    @api.get("/observations")
    def observations() -> Response:
        day = request.args.get("date")
        if day and ("start" in request.args or "end" in request.args):
            raise ValueError("单日 date 与区间 start/end 应分开使用。")
        data = CapitalResearch(store).page(
            day or request.args.get("start", ""),
            day or request.args.get("end", ""),
            request.args.getlist("symbol") or None,
            request.args.get("basis", "published"),
            int(request.args.get("limit", 100)),
            int(request.args.get("offset", 0)),
        )
        return jsonify(data)

    @api.get("/export.csv")
    def export() -> Response:
        codes = request.args.getlist("symbol")
        if len(codes) != 1:
            raise ValueError("导出历史时须指定一个沪深股票代码。")
        symbol = codes[0].upper().strip()
        frame = CapitalResearch(store).history(
            request.args.get("start", ""),
            request.args.get("end", ""),
            symbol,
            request.args.get("basis", "published"),
        )
        return Response(
            frame.to_csv(index=False),
            mimetype="text/csv",
            headers={"Content-Disposition": f'attachment; filename="capital-{symbol}.csv"'},
        )

    if audits is None:
        server.register_blueprint(api)
        return

    @api.post("/audits")
    def audit() -> Response:
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict) or not isinstance(payload.get("date"), str):
            raise ValueError("请求体应包含 YYYY-MM-DD 格式的 date。")
        return jsonify(protocol=1, **audits.run(payload["date"])), 201

    @api.get("/audits")
    def latest() -> Response:
        return jsonify(protocol=1, audit=audits.latest(request.args.get("date", "")))

    @api.get("/audits/<audit_id>")
    def details(audit_id: str) -> Response:
        try:
            result = audits.details(
                audit_id,
                request.args.get("status"),
                int(request.args.get("limit", 100)),
                int(request.args.get("offset", 0)),
            )
        except KeyError:
            return jsonify(error="校验记录不存在。"), 404
        return jsonify(protocol=1, **result)

    server.register_blueprint(api)
