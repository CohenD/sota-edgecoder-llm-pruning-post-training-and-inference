---
name: literature-review
description: Verify a paper, model card or repo claim against its primary source and record it in the prior-art matrix. Use when citing work, checking a lead, or assessing novelty.
---

# literature-review

## Steps
1. **Resolve the id.** Fetch `https://arxiv.org/abs/<id>`, the HF card at a pinned revision
   (`https://huggingface.co/api/models/<repo>/revision/<sha>`), or the repo at a commit.
2. **Extract each claim** with its conditions: model, data, hardware, batch, context, metric,
   baseline.
3. **Classify each claim:**
   - verified: seen in the primary source
   - secondary: only in a blog/card
   - not found
   - contradicted: write down both numbers
4. **Novelty question:** search arXiv (title + abstract + recent listings), Semantic Scholar,
   GitHub code search, HF papers/models, and preprints from the last 60 days. State the closest
   prior work and the delta.
5. **Write it down:**
   - published facts → `docs/research/prior_art.md`
   - gap/novelty reasoning → `private/research/novelty_assessment.md`

## Output row
`| arXiv id | short name | finding with conditions | relevance | status |`
