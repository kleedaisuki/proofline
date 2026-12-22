# Proofline over MCP

Run `proofline mcp` as a stdio server. The server implements the [2024-11-05 MCP tool interface](https://modelcontextprotocol.io/specification/2024-11-05/server/tools). Each line below is one JSON-RPC request; the transport also supports Content-Length framing. The server writes protocol responses to stdout and redirects model and library output to stderr while handling tool calls.

## Select a device for the session

Save this **illustrative** device as `lab.toml`. It inherits the H100 profile, then changes two rates; the numbers are chosen for easy arithmetic rather than as calibration results.

```toml
[defaults.analysis]
gpu = "rpc_device"

[catalogs.devices.rpc_device]
extends = "h100"
F = 1e12
BW = 1e11
```

Connect a client to `proofline mcp --config lab.toml`, or run the following command and paste the request lines. For an installed checkout, `python -m proofline.cli mcp --config lab.toml` is equivalent.

```sh
proofline mcp --config lab.toml
```

```jsonl
{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05","capabilities":{},"clientInfo":{"name":"lab","version":"1"}}}
{"jsonrpc":"2.0","method":"notifications/initialized"}
{"jsonrpc":"2.0","id":2,"method":"tools/list"}
{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"proofline_solve","arguments":{"program":{"inputs":{"m":[32,64]},"stages":[{"name":"mul","demand":{"compute":"2*m**3"}}]}}}}
```

The client receives `result.content[0].text` as a JSON string on a successful call. Parse this field once to get the same report as `proofline.engine.solve(program)`. Selected values for request 3:

| Row | Device | m | Compute demand (FLOP) | Modeled latency (s) |
| --- | --- | ---: | ---: | ---: |
| 0 | rpc_device | 32 | 65,536 | 6.5536e-8 |
| 1 | rpc_device | 64 | 524,288 | 5.24288e-7 |

This program requests only compute, so the latency is the work divided by the configured throughput. Add memory and dispatch demands explicitly when modeling those resources. To compare machines in one call, put `"device": ["rpc_device", "h100"]` alongside `inputs` and `stages`. An explicit device affects just this request. The next request inherits the active session defaults again.

## Publish optimized source on the server

With the checkout as the server's working directory, submit a trusted
factory selector and either or both output destinations:

```json
{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"proofline_compile","arguments":{"target":"examples/source_export.py:DynamicProjection","input_spec":"256,16","gpu":"h100","dtype":"fp32","backend":"triton","semantics":"algebraic","specialize":"hybrid","emit_source":"build/mcp_projection","emit_patch":"build/mcp_projection.patch"}}}
```

The reply includes the plan ID, per-site decisions and artifact paths.
Paths belong to the server filesystem. The `profile` field takes a JSON
object with shape observations and costs. For training, set `mode` to
`training`, `objective` to `training-throughput` and `memory_budget_mb` to
a saved-activation budget in decimal MB. Follow the [replay guide](source-export.md)
to compare actual outputs and performance.

## Using catalogs and diagnosing errors

- Discover tools and their input schemas through `tools/list`. Schemas are built in the active configuration: for example, `proofline_check` advertises the configured default GPU, and `proofline_pareto` exposes the configured precision-cost families. Tool-specific defaults can override general analysis settings. Explicit arguments take precedence.
- Use `proofline_check` or `proofline_diff` with a target such as `@small_block` to invoke a recipe from `catalogs.targets`. Supplying `input_spec` overrides the recipe input. A PyTorch target imports application code and invokes its factory; `proofline_solve` accepts a declarative program object, not a path to a Python file.
- The `policy` argument to `proofline_schedule` names a search space in `catalogs.schedules` for GEMM or `catalogs.nongemm` for the other families. In a GEMM request with `use_z3: true`, the solver and certificate share this search space. `top_k` controls how many alternatives are displayed.
- Inspect JSON-RPC `error` first (e.g. unknown tool), then `result.isError`. A malformed program such as `"compute": "2*missing**3"` produces a tool error with the field path `stages.mul.demand.compute` and the unknown name `missing`. Correct the expression and send another request on the same connection. Error text may be plain text rather than a JSON report.
- A partial PyTorch graph returns structured diagnostics marked as a tool error. Check `ok` and `error` for single-model checks and `trace_errors` for comparisons. A completed comparison can separately fail its regression budget; use `gate_passed` for that decision.

See the [stdio, config, and parity tests](../tests/commands/test_mcp_applications.py) for executable examples of overriding a device, changing an input, and recovering from a failed request.
