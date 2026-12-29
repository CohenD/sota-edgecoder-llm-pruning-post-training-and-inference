---
name: gpu-job
description: Provision, run, monitor and tear down a GPU job on an approved provider within the approved compute budget. Use for any non-local compute.
---

# gpu-job

## Preconditions
- The owner has approved a budget in `private/compute/budget.yaml`. Its fields: `limit_cu`,
  `per_job_cap_cu`, `max_job_hours`, `allowed` (e.g. `colab/L4`), `approved_by`, `approved_on`.
- Provider auth was done by the owner (see `docs/infra/compute_providers.md`). Never ask for
  credentials in chat.

## Steps
1. **Smoke locally** first:
   ```python
   LocalProvider().launch(JobSpec(...), dry_run=False)
   ```
   Use a tiny config.
2. **Estimate** wall time. Then dry-run:
   ```python
   ColabCLIProvider(auth=...).launch(job, dry_run=True)
   ```
   This prints the worst-case CU and the exact command.
3. **Launch** with `dry_run=False`:
   - the ledger reserves the worst case
   - `colab run` uses a fresh VM that is released on exit
   - a wall-clock cap is enforced locally
   - `colab stop` runs in `finally`
4. **Verify teardown.** `colab sessions` must show no leftover session. Record the measured
   burn rate from `colab usage` in `private/compute/ledger.jsonl`, either as a note or a
   corrected commit.
5. **Download** artifacts to `runs/` or `/home/user/artifacts`, never into git.
6. **Report** the CU used against the remaining budget.

## Job script contract
- self-contained
- installs pinned deps
- pins model/data revisions
- writes everything under one output dir
- prints progress at least every `idle_timeout_s`
