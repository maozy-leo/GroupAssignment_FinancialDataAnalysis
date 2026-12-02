"""DeepSeek JSON adapter with explicit provider configuration and offline fallback."""

import json
import os
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from dotenv import dotenv_values
from openai import OpenAI

from ..contracts import PRESETS, TASK_LABELS, preset, validate_request


class LanguageClient:
    """Supply constrained natural-language parsing and report generation."""

    def __init__(self, enabled: bool = True) -> None:
        self.client: OpenAI | None = None
        self.model = ""
        if not enabled:
            return
        root = Path(__file__).resolve().parents[2]
        settings = {}
        for path in (root.parent / ".env", root / ".env"):
            if path.is_file():
                settings.update(dotenv_values(path, interpolate=False))
        settings.update(os.environ)
        key = settings.get("OPENAI_API_KEY")
        origin = (settings.get("OPENAI_BASE_URL") or "https://api.deepseek.com").rstrip("/")
        address = urlparse(origin)
        if not key or address.scheme != "https" or address.hostname != "api.deepseek.com":
            return
        self.model = settings.get("DEEPSEEK_MODEL") or "deepseek-flash"
        self.client = OpenAI(
            api_key=key,
            base_url=origin,
            timeout=45.0,
            max_retries=0,
        )

    def json_reply(self, instruction: str, payload: dict) -> dict[str, Any]:
        """Request a structured response from the configured provider.

        Args:
            instruction: System instructions including the JSON shape.
            payload: User request or public economic facts.

        Returns:
            Decoded JSON object.
        """
        if self.client is None:
            raise RuntimeError("DeepSeek 未启用或未配置。")
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": instruction},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
            response_format={"type": "json_object"},
            max_tokens=1500,
            extra_body={"thinking": {"type": "disabled"}},
        )
        reply = json.loads(response.choices[0].message.content or "")
        if not isinstance(reply, dict):
            raise ValueError("LLM 输出应为 JSON 对象。")
        return reply

    def parse(self, query: str, form: dict) -> tuple[dict, str, str]:
        """Translate a question into editable validated parameters.

        Args:
            query: User's natural-language question.
            form: Existing structured form, used when inference is unavailable.

        Returns:
            Request, parser mode, and user-facing status.
        """
        if not isinstance(query, str) or not query.strip() or len(query) > 1500:
            raise ValueError("请输入 1 至 1500 字的研究问题。")
        fallback = validate_request({**form, "query": query})
        if self.client is None:
            return fallback, "Fallback", "已使用所选任务和表单参数。"
        try:
            patch = self.json_reply(
                "将金融研究问题转换为 JSON 请求补丁，只输出 task 和用户明确要求的 "
                "parameters、instruments、start、end。仅可使用提供的任务与参数名。"
                '例如 {"task":"portfolio_comparison","parameters":{"max_weight":0.3}}。',
                {
                    "question": query,
                    "current": fallback,
                    "tasks": {
                        name: {"label": TASK_LABELS[name], "parameters": PRESETS[name][-1]}
                        for name in PRESETS
                    },
                },
            )
            if set(patch) - {"task", "parameters", "instruments", "start", "end"}:
                raise ValueError("解析含未知字段。")
            task = patch.get("task", fallback["task"])
            base = fallback if task == fallback["task"] else preset(task)
            result = {**base, **patch, "query": query, "snapshot_id": fallback["snapshot_id"]}
            result["parameters"] = {**base["parameters"], **patch.get("parameters", {})}
            return validate_request(result), "LLM", f"已由 {self.model} 解析，请核对参数。"
        except Exception as error:
            return fallback, "Fallback", f"解析降级（{type(error).__name__}），已使用表单参数。"
