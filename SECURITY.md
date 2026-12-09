# Security Policy

## Threat Model & Built-in Defenses

ResearchPilot processes potentially untrusted user-uploaded documents and evaluates arithmetic
expressions from model tool calls. Key mitigations in the codebase:

1. **Prompt-injection boundary**: Retrieved document passages are wrapped in `<passage>` tags
   with escaped XML attributes, and the system prompt explicitly instructs the model to treat
   retrieved content as untrusted reference data and ignore embedded directives.
2. **Sandboxed AST calculator**: `safe_eval()` parses arithmetic via `ast.parse(..., mode="eval")`
   and strictly allowlists numeric literals, basic arithmetic operators, and `abs`/`round`/`min`/`max`.
   Attribute access, arbitrary calls, expression length (>256 chars), AST complexity (>64 nodes),
   large exponents, and overflow/non-finite magnitudes are rejected.
3. **JSON Schema tool validation**: All tool calls are validated client-side against Draft 2020-12
   JSON Schemas with `additionalProperties: false` before execution.
4. **Session upload isolation**: Uploaded files in the Streamlit UI are isolated per session ID
   using sanitized basenames (`Path(name).name`) and SHA-256 content signatures.
5. **Bounded memory & non-root containers**: API sessions use a thread-safe LRU cap
   (`RP_MAX_SESSIONS`), and the Docker image runs as non-root `appuser`.

## Reporting a Vulnerability

Please do not open a public issue for security vulnerabilities. Report them privately to the
repository maintainer via GitHub Security Advisories on `ojas-codes/research-pilot`.
