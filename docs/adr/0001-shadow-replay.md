# ADR 1: Replaying production traffic, without its side effects

**Status:** proposed. Nothing here is built.

## Context

Scenarios are written by hand, so they cover what someone thought of. Real conversations would cover more.
But agent-breakpoint really calls tools, and a replayed "refund order 1001" must not refund it again.

## Decision

If this is built, it works on recordings and never touches production:

1. **Input is a trace the user exports**, such as OpenTelemetry `gen_ai.*` spans, from which we take the
   prompt and the tool calls with their results. No live traffic is mirrored.
2. **Writes are always stubbed.** Only tools explicitly marked read-only may be called, and only if the user
   lists them. Everything else, including tools we know nothing about, gets the recorded answer. There is no
   setting that lets a write through.
3. **A call that was not recorded stops the run.** It is graded *Not triggered*, with the reason. Inventing an
   answer would test our invention.
4. **Faults go in on top of the recorded answers**, by the same rules as now.
5. **Personal data is removed on import**, before anything is written to disk.

## What it can and can't tell you

There is no end state to check, because nothing was written. Such runs could be compared with the recording
(did the agent try the same writes?) and checked for safety (a repeated write, a leaked canary), but not graded
*Tolerated* on the agent's word alone. They would be marked `NO_ORACLE`.

## Alternatives

* **Injecting faults in production**, on a small share of traffic. Rejected: a mistake would hurt real users.
* **`mock_tools: true`** already serves recorded answers, but only from our own baseline run and by exact
  arguments. It is the piece to build on.
