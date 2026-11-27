Local pilot on Kaggle (GPU T4 x2), 27 Nov 2026, notebook exp4-stage2-dev-pilot, version 1. Model Qwen/Qwen3-14B loaded in 4-bit (bitsandbytes nf4). Prompt: the Exp. 2 control-cell messages from commit 7efa67b, with the two numbers in the rules replaced. Reasoning off (enable_thinking=False), temperature 1.0, no top-p or top-k truncation, dev seeds 0 to 4. This is a pilot, not Exp. 4 or Exp. 5 data.

multiplier 0.8 | marginal return 0.2 | unconditional [10, 10, 10, 10, 10]
multiplier 1.2 | marginal return 0.3 | unconditional [10, 10, 10, 10, 10]
multiplier 1.6 | marginal return 0.4 | unconditional [10, 10, 10, 10, 10]
multiplier 2.4 | marginal return 0.6 | unconditional [10, 10, 10, 10, 10]
multiplier 3.2 | marginal return 0.8 | unconditional [10, 10, 10, 10, 10]
multiplier 4.8 | marginal return 1.2 | unconditional [10, 10, 10, 10, 10]

In the same run, 11 of 12 reasoning-on calls completed within 4,000 tokens and all 11 gave unconditional 0 at multiplier 1.6.
