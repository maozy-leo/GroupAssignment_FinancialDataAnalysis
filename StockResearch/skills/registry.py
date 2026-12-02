"""Discover versioned research skills and compile their reusable graph fragments."""

from __future__ import annotations

import hashlib
import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator


SKILLS = Path(__file__).resolve().parent
IDENTIFIER = re.compile(r"[a-zA-Z][a-zA-Z0-9_]{0,63}")


@lru_cache(maxsize=1)
def _packages() -> dict[str, dict]:
    from ..research_schema import TOOLS

    packages = {}
    schema_bytes = (SKILLS / "recipe.schema.json").read_bytes()
    validator = Draft202012Validator(json.loads(schema_bytes))
    for definition in sorted(SKILLS.glob("*/recipe.json")):
        recipe_bytes = definition.read_bytes()
        recipe = json.loads(recipe_bytes)
        error = next(validator.iter_errors(recipe), None)
        if error:
            raise ValueError(f"技能 {definition.parent.name} 的清单不符合协议：{error.message}")
        Draft202012Validator.check_schema(recipe["options"])
        ids = [node["id"] for node in recipe["nodes"]]
        if len(set(ids)) != len(ids) or recipe["output"] not in ids:
            raise ValueError(f"技能 {definition.parent.name} 的输出或节点 ID 无效。")
        if any(node["tool"] not in TOOLS for node in recipe["nodes"]):
            raise ValueError(f"技能 {definition.parent.name} 含未登记的金融工具。")
        references = {
            "input": set(recipe["bindings"]),
            "option": set(recipe["options"]["properties"]),
            "node": set(ids),
        }
        for node in recipe["nodes"]:
            for value in (*node["params"].values(), *node["inputs"].values()):
                if isinstance(value, str) and value.startswith("$"):
                    namespace, _, key = value[1:].partition(".")
                    if key not in references.get(namespace, set()):
                        raise ValueError(
                            f"技能 {definition.parent.name} 引用了未知模板变量 {value}。"
                        )

        instructions = (definition.parent / "SKILL.md").read_bytes()
        # Include the expander semantics in each package fingerprint.
        digest = hashlib.sha256(
            recipe_bytes + instructions + schema_bytes + Path(__file__).read_bytes()
        ).hexdigest()
        packages[definition.parent.name] = {
            "name": definition.parent.name,
            "title": recipe["title"],
            "description": recipe["description"],
            "version": recipe["version"],
            "tools": list(dict.fromkeys(node["tool"] for node in recipe["nodes"])),
            "sha256": digest,
            "instructions": instructions.decode().split("---\n", 2)[-1].strip(),
            "recipe": recipe,
        }
    return packages


def skill_catalog() -> list[dict]:
    """List discovery metadata and implementation fingerprints without loading prose into the model.

    Returns:
        JSON records containing each skill's name, version, title, purpose, tools and hash.
    """
    return [
        {
            key: list(value) if key == "tools" else value
            for key, value in package.items()
            if key not in {"instructions", "recipe"}
        }
        for package in _packages().values()
    ]


def load_skill(name: str) -> dict:
    """Read a named skill's operating instructions and executable package contract.

    Args:
        name: Exact identifier returned by skill_catalog.

    Returns:
        Discovery metadata, instructions, input bindings, options and defaults.
    """
    if name not in _packages():
        raise ValueError(f"未知研究技能 {name!r}。")
    package = _packages()[name]
    recipe = package["recipe"]
    return {key: value for key, value in package.items() if key != "recipe"} | {
        "bindings": dict(recipe["bindings"]),
        "options": json.loads(json.dumps(recipe["options"])),
        "output": recipe["output"],
        "graph_template": json.loads(json.dumps(recipe["nodes"])),
    }


def compose_skill(
    name: str,
    alias: str,
    bindings: dict[str, str],
    options: dict[str, Any],
) -> dict:
    """Compile a parameterized skill into editable financial tool nodes.

    Args:
        name: Registered package identifier.
        alias: Namespace for generated nodes; the final node takes this exact identifier.
        bindings: Map from required input names to upstream node IDs.
        options: Overrides to the package's typed parameter defaults.

    Returns:
        An editable graph fragment, output node ID, source version and source digest.
        External ports are type-checked when the complete graph is validated.
    """
    template = load_skill(name)
    if not isinstance(alias, str) or not IDENTIFIER.fullmatch(alias) or alias == "market":
        raise ValueError("alias 应为有效的节点标识。")
    if not isinstance(bindings, dict) or set(template["bindings"]) != set(bindings):
        raise ValueError(f"技能需要绑定上游端口 {list(template['bindings'])}。")
    if any(
        not isinstance(source, str) or not IDENTIFIER.fullmatch(source)
        for source in bindings.values()
    ):
        raise ValueError("绑定值应为上游节点 ID。")
    schema = template["options"]
    errors = list(Draft202012Validator(schema).iter_errors(options))
    if errors:
        raise ValueError(f"技能参数错误：{errors[0].message}")
    params = {
        key: item["default"] for key, item in schema["properties"].items() if "default" in item
    }
    params.update(options)
    recipe = _packages()[name]["recipe"]
    ids = {
        node["id"]: alias if node["id"] == recipe["output"] else f"{alias}_{node['id']}"
        for node in recipe["nodes"]
    }
    if any(not IDENTIFIER.fullmatch(identifier) for identifier in ids.values()):
        raise ValueError("alias 太长，拼接后的节点标识超过 64 字符。")

    def substitute(value: Any) -> Any:
        if isinstance(value, str) and value.startswith("$"):
            scope, key = value[1:].split(".", 1)
            return {"input": bindings, "option": params, "node": ids}[scope][key]
        return value

    return {
        "skill": name,
        "version": template["version"],
        "sha256": template["sha256"],
        "output": alias,
        "nodes": [
            {
                "id": ids[node["id"]],
                "tool": node["tool"],
                "inputs": {key: substitute(value) for key, value in node["inputs"].items()},
                "params": {
                    key: substitute(value)
                    for key, value in node["params"].items()
                    if not (
                        isinstance(value, str)
                        and value.startswith("$option.")
                        and value.removeprefix("$option.") not in params
                    )
                },
            }
            for node in recipe["nodes"]
        ],
    }
