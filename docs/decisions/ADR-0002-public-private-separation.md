# ADR-0002: Public code, private findings

**Status:** accepted (2026-12-16)

## Context
The GitHub repository is public; branches and pull requests are public too. The project may
produce valuable unpublished findings, and the owner has asked that nothing novel be published
without approval.

## Decision
**Public (committed):**
- code and tests
- methodology and protocols
- configuration
- verified facts about public artifacts (with sources)
- a prior-art matrix of published work

**Private (gitignored `private/`, plus `runs/`, `artifacts/`):**
- experiment results and their interpretation
- novelty assessments and gap analyses
- prioritized research plans
- feasibility conclusions for specific targets
- compute budgets and ledgers
- unpublished weights

A durable private store (for example a private companion repository) is set up only with the
owner's explicit approval.

## Consequences
- Private material lives only where the owner has approved storage. In an ephemeral container
  it is lost when the container is reclaimed unless it is exported.
- Moving anything from private to public needs owner approval (`publication-prep` skill).
