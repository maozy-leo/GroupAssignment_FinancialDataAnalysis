---
name: quant-lab-research
description: Use Quant Lab's local stock warehouse, factor-code runtime, portfolio backtester and evidence tables for A-share research. Use when the user wants an external agent to conduct or reproduce research in Quant Lab.
---

# Quant Lab research

Use the running local service from any working directory. The default base URL is `http://127.0.0.1:8050/api/v1`. If unreachable, locate the project and run `python -m StockResearch.app --port 8050` in its Python environment. HTTP errors include a JSON error message.

## Conduct research directly

1. Read `GET /catalog` for current node schemas and defaults, `GET /skills` for reusable research graphs, and `GET /snapshots` for data coverage. Select a snapshot containing the requested universe, evaluation period and sufficient prior trading days. To materialize one from downloaded data, POST `{"symbols":["600036.SH","600519.SH","000333.SZ","000651.SZ","000858.SZ"],"start":"2023-01-01","end":"2024-12-31"}` to `/warehouse/snapshots`. Adjust the scope to the question.
2. Author the research graph yourself. For example, send the following body to `POST /runs` after replacing the snapshot ID. This uses the local execution engine without a model key.

```json
{
  "snapshot_id": "<snapshot_id>",
  "start": "2024-01-02",
  "end": "2024-06-28",
  "plan": {
    "name": "五日反转与次日收益",
    "nodes": [
      {"id":"reversal","tool":"factor_code","inputs":{"prices":"market"},"params":{"body":"return -ret(close, 5)"}},
      {"id":"diagnosis","tool":"evaluate","inputs":{"prices":"market","signal":"reversal"},"params":{"horizon":1,"groups":5}}
    ]
  }
}
```

Use at least five eligible symbols for five-group analysis. Factor code accepts the engine's bounded panel expressions and intermediate assignments. For portfolio comparisons share the price snapshot, execution assumptions and costs across both backtests. For timing eligibility applied after selection, connect the baseline weights and gate to a separate timing_overlay node.

3. Read `GET /runs/{run_id}`. Check status and inspect its artifact manifest. Fetch evidence with `GET /runs/{run_id}/tables/{node}/{table}?limit=100&offset=0`. Use metrics for full-period claims, page through observations when recomputing, and distinguish signal dates from target dates. Cite the node/table and link to `/results?run={run_id}` on the service origin.
4. For a later sample in the pinned snapshot, POST `{"start":"2024-07-01","end":"2024-12-31"}` to `/runs/{run_id}/holdout`. Read the child manifest and results before drawing conclusions.

## Use the terminal's configured model

From the project root, run `python -m StockResearch.cli new --title "研究问题"`. Use the returned session ID with `python -m StockResearch.cli ask SESSION "研究问题" --snapshot SNAPSHOT --start YYYY-MM-DD --end YYYY-MM-DD`. Inspect and refine the plan with further ask calls, execute with `python -m StockResearch.cli execute SESSION`, then use ask for evidence-based follow-ups. This route uses the workbench's configured provider and OPENAI_API_KEY. The same workflow is available in the web terminal.
