"""Schema-driven, typed node editing for a research DAG."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from dash import dcc, html

from .research_schema import validate_plan
from .views import button, card, field, fid
from .visuals import TOOL_LABELS


NEW_NODE = "__new__"


def editor_panel(plan: dict, selected: str | None = None) -> html.Div:
    """Build the persistent selection controls for one graph editor."""
    ids = [n["id"] for n in plan["nodes"]]
    return card(
        "节点编辑",
        field(
            "选择节点",
            dcc.Dropdown(
                id=fid("edit-origin"),
                options=[{"label": n, "value": n} for n in ids]
                + [{"label": "＋ 新增节点", "value": NEW_NODE}],
                value=selected if selected in ids else ids[0],
                clearable=False,
            ),
        ),
        html.Div(id="edit-tool-row"),
        html.Div(id="edit-port-rows"),
        html.Div(
            [button("删除节点", "remove-node", True), button("应用节点修改", "apply-node")],
            className="actions",
        ),
    )


def tool_fields(plan: dict, origin: str, catalog: list[dict]) -> html.Div:
    """Prepare an identifier and tool selector for a new or existing node."""
    node = next((n for n in plan["nodes"] if n["id"] == origin), {})
    return html.Div(
        [
            field(
                "节点 ID",
                dcc.Input(
                    id=fid("edit-id"),
                    value=node.get("id", ""),
                    type="text",
                    placeholder="signal_new",
                ),
            ),
            field(
                "计算工具",
                dcc.Dropdown(
                    id=fid("edit-tool"),
                    value=node.get("tool", "signal"),
                    clearable=False,
                    options=[
                        {
                            "label": f"{TOOL_LABELS.get(s['name'], s['name'])} · {s['name']}",
                            "value": s["name"],
                        }
                        for s in catalog
                    ],
                ),
            ),
        ],
        className="two edit-row",
    )


def port_fields(
    plan: dict,
    origin: str,
    tool: str,
    catalog: list[dict],
) -> html.Div:
    """Build compatible input choices and typed controls from the live tool catalog.

    Args:
        plan: Session's current graph.
        origin: Node being edited, or NEW_NODE.
        tool: Selected primitive.
        catalog: Engine tool specifications.
    Returns:
        A form that binds inputs and parameter values using stable field IDs.
    """
    specs = {s["name"]: s for s in catalog}
    spec = specs[tool]
    node = next((n for n in plan["nodes"] if n["id"] == origin and n["tool"] == tool), {})
    types = {
        "market": "market",
        **{n["id"]: specs[n["tool"]]["output_type"] for n in plan["nodes"]},
    }
    prior_inputs = node.get("inputs", {})
    ports = []
    for key, port in spec["inputs"].items():
        compatible = [
            key0 for key0, value in types.items() if value == port["type"] and key0 != origin
        ]
        selected = prior_inputs.get(key)
        if selected not in compatible:
            selected = compatible[0] if compatible and port["required"] else None
        ports.append(
            field(
                f"{key} · {port['type']}",
                dcc.Dropdown(
                    id=fid(f"port:{key}"),
                    options=compatible,
                    value=selected,
                    clearable=not port["required"],
                ),
            )
        )
    params = []
    prior = node.get("params", {})
    for key, rule in spec["parameters"]["properties"].items():
        chosen = prior.get(key, rule.get("default"))
        control_id = fid(f"param:{key}")
        if "enum" in rule:
            control = dcc.Dropdown(
                id=control_id,
                options=rule["enum"],
                value=chosen,
                clearable=False,
            )
        elif rule.get("type") == "boolean":
            control = dcc.Dropdown(
                id=control_id,
                options=[{"label": "启用", "value": "true"}, {"label": "关闭", "value": "false"}],
                value="true" if chosen else "false",
                clearable=False,
            )
        elif rule.get("type") in {"integer", "number"}:
            control = dcc.Input(
                id=control_id,
                type="number",
                value=chosen,
                min=rule.get("minimum"),
                max=rule.get("maximum"),
                step=1 if rule["type"] == "integer" else "any",
            )
        else:
            control = dcc.Input(id=control_id, type="text", value=chosen)
        params.append(field(key, control))
    return html.Div(
        [
            html.P(spec["description"], className="tool-description"),
            html.H4("上游输入"),
            html.Div(ports, className="param-grid"),
            html.H4("计算参数"),
            html.Div(params, className="param-grid")
            if params
            else html.Small("使用上游输入直接计算。"),
        ]
    )


def edit_node(
    plan: dict,
    fields: dict[str, Any],
    catalog: list[dict],
    remove: bool = False,
) -> dict:
    """Apply one edit and validate the complete graph before replacing the draft.

    Args:
        plan: Editable plan; only a deep copy is modified.
        fields: Collected node, tool, port and parameter controls.
        catalog: Tool schemas used to coerce typed values.
        remove: Delete an unreferenced node.
    Returns:
        Valid graph with renamed input references propagated to downstream nodes.
    """
    result = deepcopy(plan)
    nodes = result["nodes"]
    origin = fields.get("edit-origin")
    ids = {n["id"] for n in nodes}
    if remove:
        if origin not in ids:
            raise ValueError("请选择已有节点。")
        dependent = [n["id"] for n in nodes if origin in n["inputs"].values()]
        if dependent:
            raise ValueError("先调整引用该节点的下游输入：" + "、".join(dependent))
        result["nodes"] = [n for n in nodes if n["id"] != origin]
    else:
        identifier = (fields.get("edit-id") or "").strip()
        if identifier != origin and identifier in ids:
            raise ValueError("节点 ID 已存在。")
        tool = fields["edit-tool"]
        spec = next(s for s in catalog if s["name"] == tool)
        params = {}
        for key, rule in spec["parameters"]["properties"].items():
            value = fields.get("param:" + key)
            if value is None or value == "":
                continue
            if rule.get("type") == "boolean":
                value = value == "true"
            params[key] = value
        inputs = {key: fields["port:" + key] for key in spec["inputs"] if fields.get("port:" + key)}
        replacement = {"id": identifier, "tool": tool, "params": params, "inputs": inputs}
        if origin == NEW_NODE:
            result["nodes"].append(replacement)
        else:
            if origin not in ids:
                raise ValueError("选中的节点已改变，请重新选择。")
            result["nodes"] = [replacement if n["id"] == origin else n for n in nodes]
            for node in result["nodes"]:
                node["inputs"] = {
                    key: identifier if ref == origin else ref for key, ref in node["inputs"].items()
                }
    validate_plan(result)
    return result
