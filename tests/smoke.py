"""Smoke test for the retrieval core against synthetic but realistic tools."""

from toolrag.canonical import CanonicalTool, estimate_tokens
from toolrag.index import ToolIndex


def make_tools() -> list[CanonicalTool]:
    big_enum = [f"tag{n}" for n in range(300)]  # the token-bomb taxonomy
    return [
        CanonicalTool("codeindex", "find_symbol",
                      "Find classes, methods, fields by name or fully-qualified name.",
                      {"type": "object", "properties": {"name": {"type": "string"}},
                       "required": ["name"]}, tags=["code", "symbol", "search"]),
        CanonicalTool("codeindex", "callers_of",
                      "Find all call sites that invoke a given method or symbol.",
                      {"type": "object", "properties": {"name": {"type": "string"}},
                       "required": ["name"]}, tags=["code", "callgraph"]),
        CanonicalTool("codeindex", "get_strategy_canvas",
                      "Get the full strategy canvas graph: shapes, edges, page mappings.",
                      {"type": "object", "properties": {"strategy_key": {"type": "string"}},
                       "required": ["strategy_key"]}, tags=["pega", "strategy"]),
        CanonicalTool("knowledgehub", "CreatePage",
                      "Create a new KnowledgeHub wiki page with tags.",
                      {"type": "object",
                       "properties": {"title": {"type": "string"},
                                      "content": {"type": "string"},
                                      "tags": {"type": "array",
                                               "items": {"type": "string", "enum": big_enum}}},
                       "required": ["title", "content"]},
                      tags=["wiki", "documentation"]),
        CanonicalTool("knowledgehub", "Search",
                      "Search for wiki pages by keyword or phrase.",
                      {"type": "object", "properties": {"query": {"type": "string"}},
                       "required": ["query"]}, tags=["wiki", "search"]),
        CanonicalTool("github", "create_issue",
                      "Create a new issue (ticket) in a GitHub repository.",
                      {"type": "object",
                       "properties": {"owner": {"type": "string"}, "repo": {"type": "string"},
                                      "title": {"type": "string"}},
                       "required": ["owner", "repo", "title"]}, tags=["github", "issues"]),
        CanonicalTool("grafana", "query_alerts",
                      "List firing Grafana alerts and their current state.",
                      {"type": "object", "properties": {"state": {"type": "string"}}},
                      tags=["observability", "alerts", "metrics"]),
    ]


def main() -> None:
    tools = make_tools()
    idx = ToolIndex(tools)

    total = sum(t.full_tokens for t in tools)
    print(f"== {len(tools)} tools, full schema cost ~{total} tokens ==\n")

    queries = [
        "create a jira ticket for the bug",
        "make a wiki page documenting the design",
        "who calls this method",
        "find the function that validates input",
        "show me firing alerts",
        "look at the decision strategy graph",
    ]
    for q in queries:
        res = idx.find(q, k=3)
        print(f"Q: {q}")
        for t, s in res:
            print(f"   {s:6.3f}  {t.fqn:32s} {t.description[:40]}")
        print()

    # token-savings illustration: model sees 3 meta-tools (~constant)
    meta = estimate_tokens(
        {"name": "find_tools", "description": "x" * 300,
         "inputSchema": {"type": "object",
                         "properties": {"task": {"type": "string"},
                                        "k": {"type": "integer"}}}}) * 3
    print(f"Gateway meta-tools cost ~{meta} tokens vs {total} loaded => "
          f"{100 * (1 - meta / total):.0f}% reduction (this tiny set; grows with toolcount)")


if __name__ == "__main__":
    main()
