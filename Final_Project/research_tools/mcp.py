"""Transport-neutral MCP adapter. The caller retains session and authorization state."""

from __future__ import annotations

from pydantic import JsonValue

from .registry import RESEARCH_REGISTRY, ResearchRegistry, ToolContext, ToolRequest


class MCPAdapter:
    """Expose tool discovery and calls to a future MCP server without starting one."""

    def __init__(self, registry: ResearchRegistry = RESEARCH_REGISTRY) -> None:
        self.registry = registry


    def list_tools(self) -> list[dict]:
        """Translate L2 manifests to MCP names and schema fields.

        Returns:
            JSON-compatible tool definitions without conversation references.
        """
        return [
            {
                "name": tool["name"],
                "description": tool["description"],
                "inputSchema": tool["input_schema"],
                "outputSchema": tool["output_schema"],
            }
            for tool in self.registry.catalog()
        ]


    def call_tool(
        self,
        name: str,
        arguments: dict[str, JsonValue],
        *,
        run_id: str,
        task_id: str,
        context: ToolContext,
    ) -> dict:
        """Validate arguments using the same versioned protocol as local calls.

        Args:
            name: Registered public tool name.
            arguments: Schema-bound model arguments.
            run_id: Research identifier assigned by the host.
            task_id: Task identifier assigned by the host.
            context: Authorized host permissions for this task.

        Returns:
            JSON-compatible MCP text, structured content and error indication.
        """
        request = ToolRequest(
            tool=name,
            run_id=run_id,
            task_id=task_id,
            inputs=arguments,
        )
        result = self.registry.invoke(request, context)
        return {
            "isError": result.status == "failed",
            "content": [{"type": "text", "text": result.summary}],
            "structuredContent": result.model_dump(mode="json"),
        }
