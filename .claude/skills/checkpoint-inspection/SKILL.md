---
name: checkpoint-inspection
description: Inspect a Hugging Face checkpoint's exact architecture and memory footprint without downloading weights. Use before choosing, downloading, or modelling any model.
---

# checkpoint-inspection

## Steps
1. **Pin the revision:**
   ```bash
   python -c "from huggingface_hub import HfApi; print(HfApi().model_info('<repo>').sha)"
   ```
2. **Header-only inventory:**
   ```bash
   edgecoder-inventory <repo> --revision <sha> --out artifacts/<name>_inventory.json --json
   ```
   This reads the 8-byte length plus the JSON header of every shard over HTTP range requests.
3. **Read `config.json`** (and `inference/config.json` if present) plus the modelling code. Check
   `transformers` support with:
   ```python
   from transformers.models.auto.configuration_auto import CONFIG_MAPPING
   '<model_type>' in CONFIG_MAPPING
   ```
4. **Categorize bytes.** Group them as routed experts / shared / attention / embeddings / extra
   memories (Engram) / draft heads / vision. Add rules to `DEFAULT_RULES` if categories are
   unmatched.
5. **Record the results:**
   - exact params and effective bits → `configs/models/<name>.yaml`
   - facts → `docs/architecture/<name>.md`, with the revision and date

## Guardrails
- Download nothing larger than 1 GB without first checking free disk (`df -h`), RAM
  (`free -g`) and necessity. Weights go outside the repo (`/home/user/hf_models/`), never into
  git.
