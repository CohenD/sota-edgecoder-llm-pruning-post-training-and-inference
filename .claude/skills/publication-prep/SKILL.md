---
name: publication-prep
description: Prepare material for public release (README updates, blog, paper, weights) with owner approval, attribution and license checks. Use only when the owner asks to publish.
---

# publication-prep

## Rules
- Nothing moves from `private/` to the public repo, a PR, the HF Hub or a preprint without
  explicit owner approval in the current conversation.

## Steps
1. **List** exactly what would become public: files, numbers, weights, and claims.
2. **Check** each claim with `critical-reviewer`. Every number must trace to a run dir or a
   cited source.
3. **Licenses:**
   - derived weights inherit the upstream license (e.g. MIT for DeepSeek-V4.1)
   - credit datasets (CC-BY needs attribution)
   - update `NOTICE`
4. **Remove** personal data, internal paths and credentials. Remove patent-sensitive detail the
   owner has flagged.
5. **Ask** the owner to approve the exact diff or artifact list.
