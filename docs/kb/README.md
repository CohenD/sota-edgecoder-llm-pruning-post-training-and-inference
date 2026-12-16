# Knowledge base

Versioned, verified facts that agents load on demand. Each file states its sources. Each fact
carries a citation (file:line at a pinned revision, or a URL with a commit SHA).

| KB | Scope | Version file |
|---|---|---|
| `deepseek-v41/` | DeepSeek-V4.1-Flash(-1214) architecture, numerics, runtimes, prompt format | `deepseek-v41/KB_VERSION` |

Rules:
- **Public, verified facts only.** Experimental findings (our measurements, ablations,
  interpretations) live in `private/kb/` and are never committed.
- Inferences are labelled INFERRED. Unknowns are written as unknown.
- Every change is recorded in the KB's `CHANGELOG.md` and bumps `KB_VERSION` (semver: major for
  a new model revision, minor for new files, patch for corrections).
- Generic ML skills never override a model KB on model-specific facts.
