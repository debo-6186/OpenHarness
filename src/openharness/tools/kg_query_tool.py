"""Query the project knowledge graph built by the PostToolUse capture hook."""

from __future__ import annotations

from pydantic import BaseModel, Field

from openharness.kg import format_query_result, load_graph, query_graph
from openharness.tools.base import BaseTool, ToolExecutionContext, ToolResult


class KnowledgeGraphQueryInput(BaseModel):
    """Arguments for the kg_query tool."""

    entity: str = Field(
        description=(
            "What to look up: a file path or filename, a function or class name, an error "
            "type such as 'TimeoutError', or a decision. Partial names are matched."
        )
    )
    depth: int = Field(
        default=1,
        ge=1,
        le=2,
        description="Hops to traverse. 2 surfaces indirect links but adds noise.",
    )
    limit: int = Field(
        default=20,
        ge=1,
        le=100,
        description="Maximum related entities to return per relation.",
    )


class KnowledgeGraphQueryTool(BaseTool):
    """Look up entities related to a file, function, error, or decision."""

    name = "kg_query"
    description = (
        "Query the project knowledge graph for entities related to a file, function, error, "
        "or decision. The graph is built automatically from prior tool activity and records "
        "which files are edited together, which functions are defined where, and which files "
        "are implicated in which errors. Useful before editing unfamiliar code, when a test "
        "fails and you want to know what usually causes it, or to find the blast radius of a "
        "change. Read-only; consults local data only and makes no model calls."
    )
    input_model = KnowledgeGraphQueryInput

    def is_read_only(self, arguments: BaseModel) -> bool:
        del arguments
        return True

    async def execute(self, arguments: BaseModel, context: ToolExecutionContext) -> ToolResult:
        assert isinstance(arguments, KnowledgeGraphQueryInput)
        graph = load_graph(context.cwd)
        result = query_graph(
            graph,
            arguments.entity,
            depth=arguments.depth,
            limit=arguments.limit,
        )
        return ToolResult(
            output=format_query_result(result),
            metadata={
                **result.to_metadata(),
                "graph_nodes": len(graph.nodes),
                "graph_edges": len(graph.edges),
            },
        )
