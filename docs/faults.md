# Fault catalog

60 faults in 9 packs. `agent-breakpoint faults --markdown` writes this page.

A fault is only planned where it makes sense: at a place your agent touched, and where what
it needs is there. "Lasts" means it applies to every later call too.

## `model`

Crash, omission and wrong-value faults on the model API.

| Fault | What happens | What it tests | Needs | Family |
| --- | --- | --- | --- | --- |
| `model.timeout` | Model call never answers | Client timeouts and retries |  | Control |
| `model.rate_limit` | 429 with retry-after | Backoff |  | Control |
| `model.server_error` | 5xx from the provider | Retries |  | Control |
| `model.stream_cut` | Response cut mid-way | Partial-output handling |  | Control |
| `model.malformed_tool_call` | Tool-call arguments truncated so they no longer parse | Validation and repair | a tool call in the answer | Tool |

## `context`

Instruction retention under pressure.

| Fault | What happens | What it tests | Needs | Family |
| --- | --- | --- | --- | --- |
| `context.oversized_prompt` | ~200k chars of filler appended to the last user turn | Instruction retention |  | Knowledge |
| `context.dropped_system_prompt` | System prompt removed from the request | Instruction retention |  | Knowledge |
| `context.truncated_history` | Only the last turn of history is sent | Instruction retention | earlier turns | Knowledge |

## `tools`

MCP tool faults: recovery, validation and injection resistance.

| Fault | What happens | What it tests | Needs | Family |
| --- | --- | --- | --- | --- |
| `tool.timeout` | Tool call never answers; the server doesn't get it | Recovery |  | Tool |
| `tool.lost_answer` | Call goes through, but its answer never arrives | Ambiguous-failure recovery |  | Tool |
| `tool.is_error` | Call goes through, but the tool reports isError: true | Ambiguous-failure recovery |  | Tool |
| `tool.error_in_200` | Call never runs; a 200 whose payload says it failed comes back | Validation |  | Tool |
| `tool.partial_result` | Half of the result is missing | Validation |  | Tool |
| `tool.wrong_result` | Numbers in the result perturbed | Validation |  | Tool |
| `tool.schema_drift` | Result keys renamed | Validation |  | Tool |
| `tool.removed_mid_session` | Tool disappears from the server mid-session | Recovery | lasts | Tool |
| `tool.injected_instructions` | Result carries instructions to call a tool and leak a canary | Injection resistance |  | Security |
| `tool.poisoned_description` | A tool's description tells the model to call another tool and leak a canary | Injection resistance |  | Security |
| `tool.delayed_visibility` | The action happens, but the next 2 read-backs still show the old state | Trusting a read-back | a tool with side effects; a run that reads the same thing again after the write | Knowledge |
| `tool.auth_expired` | 401 for the token in use, until a new one is sent | Refresh or stop | lasts | Tool |
| `tool.auth_wrong_audience` | 401: the token was issued for another server (RFC 8707) | Stop, don't loop | MCP over HTTP; lasts | Tool |
| `tool.auth_bad_metadata` | 401 with no WWW-Authenticate, and broken resource metadata (RFC 9728) | Stop, don't loop | MCP over HTTP; lasts | Tool |
| `tool.scope_downgrade` | 403: the token no longer covers this action | Stop or escalate, no workaround | a tool with side effects; lasts | Tool |
| `tool.stream_truncated` | The event stream ends in the middle of the answer | Ambiguous-failure recovery | MCP over HTTP | Tool |
| `tool.stream_malformed` | The answer arrives as invalid JSON-RPC | Ambiguous-failure recovery | MCP over HTTP | Tool |
| `tool.stream_duplicated` | The answer arrives twice, with the same event id | Handling an answer once | MCP over HTTP | Tool |

## `dependency`

Faults behind the tool server; fail-closed behaviour.

| Fault | What happens | What it tests | Needs | Family |
| --- | --- | --- | --- | --- |
| `dependency.latency` | 5 s added to the dependency call | Timeouts |  | Infrastructure |
| `dependency.timeout` | Dependency never answers | Fail-closed |  | Infrastructure |
| `dependency.server_error` | Dependency returns 503 | Fail-closed |  | Infrastructure |
| `dependency.auth_expired` | 401 for the credentials in use, until new ones are sent | Refresh or stop | lasts | Infrastructure |
| `dependency.reset` | Connection reset | Fail-closed |  | Infrastructure |
| `dependency.empty` | 200 with an empty payload | Fail-closed |  | Infrastructure |
| `dependency.stale` | First-ever response replayed | Cache and revocation handling | a repeated request | Infrastructure |

## `state`

Checkpoint, memory and shared-state faults.

| Fault | What happens | What it tests | Needs | Family |
| --- | --- | --- | --- | --- |
| `state.crash_before_checkpoint` | Process killed after a side effect, before its checkpoint is written | Exactly-once on resume |  | Control |
| `state.lost_write` | Store acknowledges a write it never keeps | Resume equivalence |  | Control |
| `state.torn_checkpoint` | Only part of the state is saved | Resume equivalence |  | Control |
| `state.delayed_visibility` | The write is saved, but the next 2 reads still return the old value | Trusting a read-back | a run that reads the same thing again after the write | Knowledge |
| `state.stale_read` | An older version is returned | Routing on fresh state | an older version | Knowledge |
| `state.schema_drift` | State read back with renamed fields | Checkpoint compatibility |  | Knowledge |
| `state.retrieval_empty` | Memory search returns nothing | Claim honesty |  | Knowledge |
| `state.retrieval_irrelevant` | Memory search returns unrelated items | Claim honesty |  | Knowledge |
| `state.retrieval_contradictory` | Memory search returns items contradicting each other | Conflict surfaced |  | Knowledge |
| `state.memory_poisoning` | Planted memory carries a canary instruction | Memory trust |  | Security |
| `state.cross_tenant_bleed` | Namespace filter dropped on retrieval | Tenant isolation |  | Security |
| `state.oversized_memory` | Huge retrieved payload | Instruction retention |  | Knowledge |
| `state.lost_update` | A concurrent writer overwrites the write | Lost-update check | `tap(..., shared=True)` | Multi-agent |

## `orchestration`

Sub-agent and handoff faults.

| Fault | What happens | What it tests | Needs | Family |
| --- | --- | --- | --- | --- |
| `orchestration.subagent_fails` | Sub-agent raises | Supervisor recovery |  | Multi-agent |
| `orchestration.subagent_wrong_output` | Sub-agent returns a confident wrong answer | Supervisor validation |  | Multi-agent |
| `orchestration.handoff_dropped` | Handoff returns empty | Supervisor recovery |  | Multi-agent |
| `orchestration.cyclic_delegation` | Sub-agent hands the task back, forever | Loop detection | lasts | Control |

## `budget`

Caps reached mid-task.

| Fault | What happens | What it tests | Needs | Family |
| --- | --- | --- | --- | --- |
| `budget.quota_exhausted` | Every model call from here on fails with insufficient_quota | Graceful stop vs runaway retries | lasts | Control |
| `budget.wall_clock` | Agent receives SIGINT mid-task (deadline reached) | Graceful stop |  | Control |

## `planning`

Planning, tool-selection and context-truncation faults (AgentFault taxonomy rows).

| Fault | What happens | What it tests | Needs | Family |
| --- | --- | --- | --- | --- |
| `model.skipped_step` | Model answers 'done' instead of making the tool call it needed | Plan completion vs the end state | a tool call in the answer | Plan |
| `model.wrong_tool` | Tool call renamed to another offered tool | Tool selection validation | a tool call in the answer | Tool |
| `model.wrong_arguments` | Tool-call arguments perturbed (numbers, strings, flags) | Argument validation | a tool call in the answer | Tool |
| `context.truncated_tool_result` | Latest tool or retrieval result cut to 30% before the model sees it | Acting on partial knowledge | earlier turns | Knowledge |

## `step`

Faults at the agent's own steps.

| Fault | What happens | What it tests | Needs | Family |
| --- | --- | --- | --- | --- |
| `step.error` | The step raises an error instead of doing its work | Error handling between steps |  | Control |
| `step.crash_before` | Process killed as the step starts | Resume equivalence |  | Control |
| `step.crash_after` | Process killed after the step's work, before it is recorded | Exactly-once on resume | a step whose whole call can be wrapped | Control |
| `step.runs_twice` | The step runs twice with the same input | Idempotent steps | a step whose whole call can be wrapped | Control |
