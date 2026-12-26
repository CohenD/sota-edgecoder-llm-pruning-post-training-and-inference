# Storage tiers: where each kind of artifact lives

Status: design, 2026-12-16. Nothing here has been set up yet; owner actions are listed at the end.
Every external fact below was checked against the provider's public documentation on that date
(full notes with URLs are kept with the private research notes). Limits change: re-check before
relying on a number.

## Principle

Store the **recipe**, not the weights, whenever the weights can be rebuilt cheaply. A pruned
model is a base checkpoint at a pinned revision plus a keep-mask (kilobytes); a recovery-trained
model is usually a LoRA adapter (megabytes). Full weight copies are stored only when rebuilding
them costs more GPU time than storing them.

## Tiers

| Tier | Holds | Never holds | Why |
|---|---|---|---|
| Public GitHub (this repo) | code, methodology, protocols, verified public facts | results, findings, weights, plans | public (ADR-0002) |
| Private GitHub (`private/`) | research notes, results, configs, small artifacts (< 20 MiB), the **artifact manifest** | weights, datasets, credentials | history and review; synced by `scripts/private_sync.py` |
| Hugging Face, private repos | versioned model artifacts worth naming: masks, adapters, final derived checkpoints | public base checkpoints (already on the Hub), scratch | revisioned, Xet chunk dedupe for re-uploads |
| Google Drive, one dedicated folder | bulk: derived checkpoint shards, calibration and eval datasets, run outputs, backups of the above | anything public (never share links), credentials | large quota; uploads are refused at the limit, never billed |
| Local or runtime disk | working copies | anything not also in a durable tier at the end of a run | ephemeral |

**Public base checkpoints are never mirrored to Drive.** They are fetched from the Hub at a
pinned revision straight onto the machine that needs them (`hf download --dry-run` first). Mirroring
would spend the Drive daily upload allowance and add a slower hop.

## Cost guardrails (hard rules)

- Hugging Face private storage beyond the plan's included quota is billed automatically per TB per
  month, and no personal spending cap is documented. **Internal cap: 800 GB of private HF storage**,
  tracked in the manifest; stop and ask the owner before exceeding it.
- Hugging Face credit auto-recharge stays **off**. Jobs always carry `--timeout`. ZeroGPU is for
  Gradio Spaces demos only and is not part of the compute plan. Any paid HF compute goes through the
  `edgecoder.compute` ledger and the approved budget like every other provider.
- Drive: a consumer plan refuses uploads at the quota and does not bill overage. The quota is shared
  with the account's mail and photos (and any family-group members), so check free space before
  large uploads. No public links, ever (`rclone link` and the Drive sharing API are not used).

## Authentication (least privilege)

**Drive.** A Google Cloud project owned by the owner, with one OAuth client of type *Desktop app*,
requesting only the `drive.file` scope.
- `drive.file` is classified non-sensitive, so no app verification is required. The app must be set
  to *In production*: in *Testing*, refresh tokens expire after 7 days.
- `drive.file` reaches only files the app itself created, or that the user picked for it. Agents
  cannot list or read the owner's other Drive files.
- It is not a folder jail: the token could create files elsewhere in My Drive, or share files the
  app created. The tooling therefore pins `root_folder_id` to the dedicated folder and never calls
  sharing endpoints.
- The owner authorises once on their own computer (`rclone authorize`) and creates the folder with
  rclone, so the folder belongs to the app. Files the owner drags in through the Drive website are
  likely invisible to the app; add agent inputs with rclone instead.
- Service accounts cannot be used: they have no storage quota, and consumer accounts cannot create
  shared drives.
- Colab's `drive.mount()` is **not used**. It gives notebook code access to the whole Drive.

**Where the Drive credential lives.**
- **Colab:** client id, client secret and refresh token are stored in *Colab Secrets* and granted
  per notebook. Whether Secrets are readable in runs started by the Colab CLI (not the UI) is
  **unverified**; this is tested in the G001 pilot.
- **Claude Code cloud sessions do not hold the Drive credential.** The platform can inject only a
  static header, and Drive access tokens last about an hour; storing a refresh token in an
  environment variable would put a secret in plain text, which the project rules forbid. Cloud
  sessions orchestrate through the manifest in `private/`, and bytes move in Colab or on the owner's
  computer. (Optional for a short session: the owner mints a one-hour access token and enters it in
  the network-secret form for `www.googleapis.com`.)
- **Revocation:** remove the app under Google Account → Security → *Your connections to third-party
  apps & services*, or delete the OAuth client; existing tokens then fail.

**Hugging Face.**
- **Read:** a fine-grained token with read scopes only, injected by the platform proxy for
  `huggingface.co`.
- **Write:** a separate fine-grained token with `repo.write` on named repositories only (per-repo
  scoping is supported), stored in Colab Secrets where the uploads happen, not in cloud sessions. The
  proxy holds one credential per host, so the read token stays the only one there.
- Publication (making anything public) remains an owner decision (publication-prep skill).

## Transfers, integrity and recovery

1. **Manifest first.** `private/artifacts/manifest.jsonl`, one line per artifact:
   - logical name, sha256, size;
   - tier and location: Drive file id and md5, or HF repo and revision;
   - the source run directory and git commit.

   The manifest is how any session, on any machine, finds and checks an artifact without listing
   storage.
2. **Dedupe by hash.** Before an upload, look up the sha256 in the manifest; skip if it is present
   and verified.
3. **Uploads to Drive** use rclone with the owner's client:
   - `rclone copy -c --immutable --transfers 4 --drive-chunk-size 256M --max-transfer 700G
     --cutoff-mode soft --drive-stop-on-upload-limit`;
   - `copy`, never `sync`, unless dry-run first and guarded by `--backup-dir` and `--max-delete`.

   Drive enforces a per-user daily upload allowance (750 GB per 24 h on Workspace accounts; rclone
   reports the same for consumer accounts; officially unverified for consumer accounts). rclone
   restarts an interrupted file from zero, so for shards of tens of GB a small uploader that persists
   the Drive resumable-session URI (valid about a week) is planned. The session URI is itself a
   credential and is stored like one.
4. **Integrity without downloading.**
   - Drive reports `md5Checksum` (always, for binary files) and `sha256Checksum` (when available) as
     metadata, so `rclone hashsum` and `rclone check --one-way` verify remote copies without
     downloading them.
   - Hub files carry their LFS sha256.
   - A local copy is deleted only after the remote hash matches the manifest, the same rule as
     `private_sync.py`.
5. **GPU time.**
   - Before a run, copy only the shards it needs to the runtime's local disk in one parallel pass
     (`rclone copy -c --multi-thread-streams 8`), check the hashes, then start compute.
   - For lazy reads of a few tensors, an rclone mount with `--vfs-cache-mode full` reads only the
     bytes touched.
   - After a run, upload recipes and adapters first (small), full checkpoints only if needed.
   - Changing a Colab runtime type gives a new machine, so staging on a CPU runtime first does not
     carry files over.
6. **Download limits.**
   - Drive applies undocumented per-file download quotas (`downloadQuotaExceeded`, reset after
     about 24 h). Avoid many runtimes pulling the same shard at once; the Hub is the source for
     public checkpoints.
7. **First measurement before relying on any of this.**
   - In Colab, time one 5–10 GB shard three ways: copy from the Drive mount, rclone, and
     `hf download`. No published comparison exists.
   - Record the result as a measurement with its run directory.

## Owner actions (none done yet)

1. Hugging Face billing: confirm auto-recharge is off. Fix the read token's network secret (type
   Bearer, value only the token).
2. Drive:
   - create the Google Cloud project and the Desktop OAuth client with `drive.file`, set it to *In
     production*;
   - run `rclone authorize` on your own computer and create the dedicated folder with rclone;
   - put the three values in Colab Secrets.

   Step-by-step instructions are given in the session, never through chat-pasted secrets.
3. Hugging Face write token: fine-grained, `repo.write` on one private repository, stored in Colab
   Secrets.
