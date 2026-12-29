# Compute providers: setup and owner actions

The code never asks for, stores or prints credentials. Each provider authenticates through its
own official mechanism, set up by the account owner.

## Google Colab (google-colab-cli, pinned 0.8.1, Apache-2.0)
- **Install** (isolated tool environment):
  ```bash
  uv tool install google-colab-cli==0.8.1
  ```
- **Commands used** (checked against `--help` for 0.8.1):
  ```bash
  colab run --gpu {T4|L4|A100|H100} [--high-mem] [--env K=V] script.py   # fresh VM, released on exit
  colab sessions
  colab stop --session <name>
  colab usage
  ```
- **Authentication on a personal machine:** run `colab usage` once. It opens the browser
  OAuth flow and stores the token in the OS keyring. No secret passes through this repository.
- **Authentication in an ephemeral cloud container** (no browser, no keyring): the only
  supported path is Application Default Credentials with the Colab scope.
  ```bash
  gcloud auth application-default login --no-launch-browser \
    --scopes=openid,https://www.googleapis.com/auth/cloud-platform,https://www.googleapis.com/auth/userinfo.email,https://www.googleapis.com/auth/colaboratory
  colab --auth adc usage
  ```
  The command prints a Google URL. The account owner opens it, signs in, and gets a one-time
  authorization code that the waiting command reads on stdin. The code is short-lived and
  single-use, but it is still a credential. Decide whether to allow entering it through an
  agent session. Credentials last only for the container's lifetime.
- **Budget:** CU burn rates vary (`configs/compute/rates.yaml`). Every job reserves its worst
  case in the ledger. `colab usage` shows the live balance.

## Launching a job
`scripts/launch_job.py` is a dry run unless you pass `--go`. With `--go` it:
1. checks provider auth
2. reserves the worst-case CU in the ledger, and refuses if the approved budget would be
   exceeded
3. runs `colab run` with a wall-clock cap
4. downloads `--artifact` paths
5. always stops the session
6. commits the measured hours

```bash
python scripts/launch_job.py --provider colab --accelerator A100 --max-hours 0.4 --name pilot \
  --script scripts/jobs/task_eval.py --config configs/experiments/g001_task_eval_minicpm5.yaml \
  --artifact /content/g001.tar.gz -- --install <commit-sha> --execute --limit 16 --out /content/g001
```

## Kaggle (not yet wired)
Free GPU quota (weekly). The API key must be supplied through the environment's secret
mechanism (network-secret injection), never pasted into chat or committed.

## Local
`LocalProvider` runs jobs as subprocesses at zero CU. Use it for smoke tests before any remote
job.
