# How EcoRoute decides, per prompt

Every request goes through the same three steps. The model list (`configs/models.yaml`) is
configuration; the algorithm does not depend on which models are in it.

## 1. Privacy filter (hard rule)

The prompt, and the whole conversation for chats, is classified as public, internal,
confidential or restricted. Models whose `clearance` is below that level are removed;
nothing else can bring them back. Layers run cheapest first and the strictest wins:

| Layer | Catches | Cost |
|---|---|---|
| Caller policy | sensitivity labels the calling app passes (`X-EcoRoute-Sensitivity`) | 0 ms |
| Rules | keys and tokens, cards (Luhn), IBANs (mod-97), SSNs, labelled IDs, long bare numbers, emails, phones, IPs, company terms | < 1 ms |
| PII model | names, addresses, IDs, passwords in free text (DeBERTa-v3 on ai4privacy) | ~26 ms on a T4 |

Once a prompt is restricted the slower layers are skipped. Measured on 2,000 labelled
texts and 2,000 benchmark prompts (run 27): 99.0% of texts with restricted data were rated
restricted, 96.7% with any personal data were rated confidential or higher, and 7.6% of
ordinary prompts were flagged. Recall comes first: a false alarm only keeps a
prompt on a cleared model, a miss leaks it.

## 2. The decision graph: who is likely to answer correctly

```
prompt --P(skill|prompt)--> skill --P(level|prompt)--> (skill, level) --solve rate--> model
prompt --similarity--> similar past prompts --solved?--> model
```

- Skills are the task families of the outcome data (math, knowledge, reasoning, ...).
- Levels are easy / medium / hard, learned from how many models solved each training
  prompt and from RouterArena's labelled prompts.
- Each (skill, level) -> model edge is the share of such prompts that model solved.
- Similar past prompts add a second path, weighted by beta (chosen on validation).

A model's predicted success is the sum of its paths, and the heaviest paths are printed in
the explanation. Deployed models are scored through an anchor model of the training data
plus a shift that can be fitted on a few hundred graded answers.

## 3. Cost and energy: the cheapest model that is good enough

Among the allowed models whose predicted success is at least tau, take the lowest
`cost + lambda_energy * energy`. If none reaches tau, take the allowed model most likely
to succeed, or the cheapest one within the profile's fallback margin of it.

- API models cost their token prices. Self-hosted models cost their GPU's electricity
  while generating (plus an optional hourly hardware cost); nothing is free.
- Profiles are accuracy targets: `quality` gives up nothing against the most accurate
  model, `balanced` at most 1 point, `eco` at most 3. Training measures on validation
  the cheapest tau that meets each target and stores it in the router file, so tau is
  read on the predictor's own scale. Energy is ignored by `quality`, priced at about
  $0.25/kWh (electricity plus its carbon) by `balanced`, and ten times that by `eco`.
  Untrained defaults are 0.85, 0.7 and 0.6.
- The fallback margin covers prompts where no model reaches tau. The predictor rarely
  separates models by a few points there (a coding prompt sits at P 0.69 to 0.74 for
  every model), so paying the top price for that edge mostly buys nothing. Each margin is
  chosen after its tau, on the same validation prompts, and may only spend the slack
  that tau's bound leaves: what the margin itself costs, plus 1.645 standard errors, must
  fit within the target minus tau's bound (run 36). Held only to the overall bound
  (run 35), it saved more but pushed balanced's test interval to 1.25 points.

## Claude Code requests: cost of the whole request, cache and switching

On `/v1/messages` (Claude Code and Anthropic SDK apps) the cost side works on the whole
request, and every figure it produces is an estimate, labelled as one:

- **Whole request.** Tokens are estimated for the system prompt, tools, every message
  and every tool result (about 4 characters per token, no tokenizer), not just the last
  thing typed. That count is taken as Claude Haiku 4.5 tokens; each model is priced on
  its own tokens, the count times its tokenizer ratio (`tokens_per_estimate` in the
  catalog, with `tokenizer_source` and `tokenizer_checked`). Anthropic's pricing page
  says Claude 4.7 and later models produce approximately 30% more tokens for the same
  text, so the 5.x Claude models count x1.3 (the real increase depends on the content);
  a model without a ratio counts x1.0 and its label says the ratio is unknown. Billed
  usage is never rescaled. Output is counted at `max_tokens` (already in the model's
  tokens), or 500 Haiku 4.5 tokens (650 on a x1.3 model) when no limit is set.
- **Cache reads, cache writes and tiers.** Each model has its own prompt cache. The
  model that is probably warm for this conversation (from earlier turns and the
  provider's billed usage) is priced at cache-read prices; the others pay a cache write
  of the whole prefix. A price tier over a prompt-length threshold (Claude Haiku 5.5
  over 100,000 of its own tokens) applies to all of that request's tokens. Prices come from the
  catalog (`configs/models.yaml`), each entry with its source and the date it was read
  (`price_source`, `prices_checked`).
- **Switching.** A conversation warm on one model stays there unless the estimated saving
  of moving beats the cost of moving, the likely return included, by a margin
  (`SWITCH_MARGIN` and the other `SWITCH_*` constants in `routing/decision.py`). Those
  constants are assumptions picked on simulated sessions, not measurements. When the
  saving is unclear, it stays. Clearance and the quality bar come first.
- **Model IDs.** A dated ID of a known model (`claude-haiku-4-5-20251001`) stays on that
  model, never a newer version. A model the catalog does not know is passed through
  unchanged and unrouted when the content is at most `internal`, and refused (HTTP 403,
  nothing sent) when it is confidential or restricted.

No saving has been measured on current Claude models or on billed usage yet. That
comparison is the next milestone, and no savings figure is claimed before it.

## What it achieved in research (SPROUT test set, held-out threshold)

These are research results on public benchmark prompts, with the benchmark's own model
pool and dataset prices, against always using GPT-4o. They are not a measured saving on
current models or on anyone's bill.

Graph router v14 (run 36, trained on SPROUT plus BigCodeBench coding tasks), against
always using GPT-4o (test accuracy 0.845 on SPROUT prompts). Each profile's tau and
fallback margin are chosen on validation prompts the calibrator never saw, and qualify
only if the gap plus 1.645 standard errors stays within the profile's target.

Accuracy change against GPT-4o on test, in percentage points (positive means more
accurate), with a 90% interval:

| Profile  | Target           | tau  | Margin | Accuracy change (90% CI) | Cost saved |
|----------|------------------|------|--------|--------------------------|------------|
| quality  | no loss          | 0.98 | 0      | +1.55 (+0.85 to +2.22)   | 34.2%      |
| balanced | at most 1 point  | 0.91 | 0.02   | -0.27 (-0.99 to +0.43)   | 69.7%      |
| eco      | at most 3 points | 0.86 | 0      | -1.57 (-2.34 to -0.79)   | 75.0%      |

On the 108 coding test prompts (BigCodeBench, hard: GPT-4o solves 54.6%), the router is
1.8 points below GPT-4o at 48% lower cost (60% for balanced, whose fallback margin takes
a cheaper model where none is clearly better); predicting which model solves a coding
task is still weak there (AUC 0.65). Earlier runs reported larger savings with taus
picked partly on the calibrator's own data, which made the predictions look better than
they were.

- Against a black-box ensemble (kNN, matrix factorization, IRT and MLP) under the same
  protocol (run 31), both reach GPT-4o's accuracy on test (0.848 vs 0.845); the
  ensemble saves 66.5% and the graph 64.9%. The graph is better calibrated (ECE 0.017
  vs 0.019) and explains every decision, so it stays the default.
- Telling hard from easy on unseen RouterArena prompts: AUC 0.76-0.80 across versions.
- The privacy check (rules + PII model) rates 99% of texts with restricted data as restricted and 97%
  of texts with any personal data as confidential or higher, with 7.6% false alarms on
  ordinary prompts (run 27). Long bare numbers (9+ digits, not part of a calculation)
  count as confidential: most missed account and ID numbers carry no label. First names,
  cities, building numbers and similar weak kinds need PII-model confidence 0.85,
  passwords 0.9. About 26 ms per request on a T4 GPU.
- A whole routing decision (privacy check, embedding, prediction, explanation) takes
  about 72 ms per request on a T4 GPU; each response carries the breakdown in the
  X-EcoRoute-Time-Ms header.
