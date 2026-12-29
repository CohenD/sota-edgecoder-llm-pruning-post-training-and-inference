---
name: session-handoff
description: End-of-session state capture so the next agent session can resume. Use before finishing any substantial session.
---

# session-handoff

## Steps
1. **Update `STATUS.md`** (public-safe): what exists, what is running, next actions, owner
   actions needed. Include no private results.
2. **Update `private/STATUS_PRIVATE.md`:**
   - results so far, with run dirs
   - open hypotheses
   - budget used vs approved
   - exact commands to resume
   - anything in flight (background jobs, remote sessions)
3. **Make sure no remote session is running** (`colab sessions`) and the ledger has no open
   reservation (`Ledger().summary()`).
4. **Commit** public-safe changes on the working branch. `private/`, `runs/`, `artifacts/` stay
   uncommitted.
5. **Durability:** if the container is ephemeral and the owner has not set up private storage,
   say so, and say which private files would be lost.
