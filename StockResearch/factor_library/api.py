"""Local JSON protocol for factor definitions, publications and point-in-time reads."""

from __future__ import annotations

from dataclasses import fields
from typing import Any

import pandas as pd
from flask import Blueprint, Flask, jsonify, request

from .definitions import Definition
from .warehouse_sync import sync_parameters


def parse_definition(document: dict) -> Definition:
    """Parse only the documented definition fields from a JSON payload."""
    if not isinstance(document, dict):
        raise ValueError("definition 应为 JSON 对象。")
    allowed = {field.name for field in fields(Definition)}
    if set(document) - allowed:
        raise ValueError(f"未知定义字段 {sorted(set(document) - allowed)}。")
    return Definition(**document)


def register_api(server: Flask, service: Any) -> None:
    """Attach the versioned factor-library JSON interface to one local application."""
    bp = Blueprint("local_factor_library", __name__, url_prefix="/api/v1/factor-library")

    @bp.errorhandler(ValueError)
    @bp.errorhandler(TypeError)
    @bp.errorhandler(KeyError)
    def bad_request(error: Exception) -> tuple:
        return jsonify(error=str(error)), 400

    @bp.get("")
    def catalog() -> Any:
        return jsonify(service.factors.library.catalog(request.args.get("q", "")))

    @bp.post("/definitions")
    def add_definition() -> Any:
        return jsonify(service.factors.library.register(parse_definition(request.get_json())))

    @bp.post("/sync")
    def sync() -> Any:
        body = request.get_json()
        payload = sync_parameters(body["keys"], body.get("symbols"), body.get("batch_size", 16))
        return jsonify(service.jobs.submit("sync_library_factors", payload)), 202

    @bp.get("/revisions/<key>")
    def revisions(key: str) -> Any:
        return jsonify(service.factors.library.revisions(key))

    @bp.get("/observations/<key>")
    def observations(key: str) -> Any:
        args = request.args
        frame = service.factors.library.query(
            key,
            args.get("start"),
            args.get("end"),
            symbols=args.getlist("symbol") or None,
            revision=args.get("revision"),
            as_of=args.get("as_of"),
            limit=int(args.get("limit", 200)),
            offset=int(args.get("offset", 0)),
        )
        return records(frame)

    def records(frame: pd.DataFrame) -> Any:
        return server.response_class(
            frame.to_json(
                orient="records",
                date_format="iso",
                date_unit="us",
                double_precision=15,
            ),
            mimetype="application/json",
        )

    @bp.get("/latest/<key>")
    def latest(key: str) -> Any:
        args = request.args
        return records(
            service.factors.library.latest_observations(
                key,
                args.get("date"),
                symbols=args.getlist("symbol") or None,
                as_of=args.get("as_of"),
                limit=int(args.get("limit", 200)),
            )
        )

    @bp.get("/coverage")
    def coverage() -> Any:
        return jsonify(
            service.factors.library.coverage(request.args.get("date"), request.args.get("key"))
        )

    @bp.post("/publish")
    def publish() -> Any:
        body = request.get_json()
        return jsonify(
            service.factors.library.publish(
                parse_definition(body["definition"]),
                pd.DataFrame(body["observations"]),
                body["lineage"],
                base_revision=body.get("base_revision"),
            )
        )

    @bp.post("/import-run")
    def import_run() -> Any:
        body = request.get_json()
        return jsonify(
            service.factors.library.import_run(
                service,
                body["run_id"],
                body["node_id"],
                parse_definition(body["definition"]),
            )
        )

    server.register_blueprint(bp)
