"""Skill discovery and selection for the research workbench."""

from __future__ import annotations

import json
from urllib.parse import urlencode

from dash import dcc, html

from .registry import load_skill, skill_catalog
from ..views import card, fid


def selector(selected: list[str] | None = None) -> html.Div:
    """Choose required skills, or leave the selection empty for automatic planning.

    Args:
        selected: Identifiers pinned to the current session or navigation link.

    Returns:
        A multi-select bound to the workbench request payload.
    """
    return html.Div(
        [
            html.Div(
                [
                    html.Label("研究技能", className="input-label"),
                    dcc.Link("查看技能库 ↗", href="/skills"),
                ],
                className="skill-select-head",
            ),
            dcc.Dropdown(
                id=fid("selected-skills"),
                options=[
                    {"label": item["title"], "value": item["name"]} for item in skill_catalog()
                ],
                value=selected or [],
                multi=True,
                placeholder="由 Agent 按研究问题选择",
            ),
        ],
        className="skill-select",
    )


def layout(name: str | None = None) -> list:
    """Render a discoverable skill catalog and the selected package's executable contract.

    Args:
        name: Optional selected package permalink.

    Returns:
        Dash components displaying versions, node ports, parameters and an invocation link.
    """
    catalog = skill_catalog()
    package = load_skill(name) if name else load_skill("factor-backtest")
    cards = [
        dcc.Link(
            [
                html.Strong(item["title"]),
                html.Small(item["description"]),
                html.Span(f"v{item['version']} · {', '.join(item['tools'])}"),
            ],
            href="/skills?" + urlencode({"skill": item["name"]}),
            className="skill-link selected" if item["name"] == package["name"] else "skill-link",
        )
        for item in catalog
    ]
    fields = package["options"]["properties"]
    rows = [
        html.Tr(
            [
                html.Td(key),
                html.Td(spec["type"]),
                html.Td(
                    str(
                        spec.get(
                            "default",
                            "必填"
                            if key in package["options"].get("required", [])
                            else "沿用工具默认值",
                        )
                    )
                ),
                html.Td(
                    " / ".join(map(str, spec["enum"]))
                    if "enum" in spec
                    else f"{spec.get('minimum', '—')} … {spec.get('maximum', '—')}"
                ),
            ]
        )
        for key, spec in fields.items()
    ]
    bindings = "、".join(f"{key} ({value})" for key, value in package["bindings"].items())
    detail = card(
        package["title"],
        html.P(package["description"]),
        html.Small(
            f"版本 {package['version']} · 输入 {bindings or '行情'} · 输出 {package['output']}"
        ),
        dcc.Markdown(package["instructions"].partition("\n")[2].strip()),
        html.Div(
            html.Table(
                [
                    html.Thead(html.Tr([html.Th(x) for x in ["参数", "类型", "默认值", "取值"]])),
                    html.Tbody(rows),
                ]
            ),
            className="scroll-table",
        ),
        html.Details(
            [
                html.Summary("可执行图模板"),
                html.Pre(json.dumps(package["graph_template"], indent=2, ensure_ascii=False)),
            ]
        ),
        dcc.Link(
            "使用此技能开展研究 ↗",
            href="/?" + urlencode({"skill": package["name"]}),
            className="inspect-link",
        ),
    )
    return [
        html.Div(
            [html.H1("研究技能库"), html.P("查看方法、输入与参数，选择后可直接带入研究工作台。")],
            className="heading",
        ),
        html.Div([html.Div(cards, className="skill-list"), detail], className="skill-library-grid"),
    ]
