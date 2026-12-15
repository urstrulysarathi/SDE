# Security policy

SDE is experimental trusted-process research software, not an OS sandbox. Never run untrusted Python callbacks in the evaluator process. Isolate adversarial agents in separate restricted processes, use private seeds and do not expose evaluator internals or credentials. Only configure trusted endpoints; remote endpoints receive observations. HTTPS does not prevent access to internal network services, and loopback services must also be trusted.

Implemented controls include restricted AST evaluation, strict JSON action validation, duplicate/nonfinite JSON rejection, redirect blocking, disabled environment proxies in the hardened transport, a 2,000,000-byte response limit, a 16,000-character action limit, experiment budget caps and invalid-action lockout. Socket timeouts are not total execution deadlines. Historical scripts may not all use the hardened transport. Load only trusted model checkpoints. No independent penetration test or comprehensive vulnerability assessment has been performed.

The hardened source passed 277 unit tests, including 31 dedicated transport/resource tests. The saved dependency audit reports no known vulnerabilities in ten audited training dependencies on 15 December 2026; it is not an audit of the OS, Ollama, model weights or all installed software.

Report suspected vulnerabilities privately to the repository owner through GitHub private vulnerability reporting once enabled. Do not post credentials or exploit details publicly. No response-time guarantee is offered.
