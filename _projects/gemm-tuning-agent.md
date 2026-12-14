---
title: "Answers Don't Transfer, Rules Do: LLM-Written Tuning Policies Across Unseen Machines"
team: ["Heling Huang", "Ziyang Chen"]
tagline: "An LLM writes a tuning policy once; frozen, it tunes unseen machines faster than standard search."
thumbnail: assets/projects/gemm-tuning-agent/thumbnail.png
youtube_id: "7_Jvd6tm4ZU"
report: assets/projects/gemm-tuning-agent/report.pdf
---

## Problem

The fastest settings for a program (thread count, block sizes, micro-kernel shape) depend on
the machine: its core count, whether it has SMT, and its cache sizes. Every new machine has to
be re-tuned, and each measurement takes real time. We asked whether experience from tuning
one machine can make the *next* machine faster to tune.

The obvious answer, copying the old machine's best configuration, does not work: on our three
test machines it reaches only **12–62%** of the best performance.

## Approach

Instead of asking an LLM to tune, we ask it once to **write the tuner**.

1. On source machine A we measured all 108 configurations of a blocked GEMM and recorded 20
   traces of an LLM agent tuning it.
2. In a single call, the LLM (Claude) reads that data and writes a deterministic Python
   function, `next_config(history, machine, space, workload)`. Given a new machine's public
   specifications and the measurements so far, it returns the next configuration to try.
3. The policy is frozen and run on three unseen AWS machines (two AMD, one Intel) with
   **no further LLM calls**. Generating one costs about **$0.21**.

All methods are compared on the same recorded table for each machine, and we re-ran 63
searches live on fresh instances to check the replay.

## Results

![Measurements to reach 95% of the best GEMM configuration](assets/projects/gemm-tuning-agent/main_gemm.png)

- The policy reached 95% of the best in **4, 11 and 5 measurements** on machines B, D and E,
  fewer than one-factor-at-a-time search (OFAT), Optuna and a cold-start LLM agent.
- Across 10 generated policies × 3 machines it beat every baseline (sign test, p ≤ 0.005):
  about **1.6×** faster than OFAT and **3–4×** faster than Optuna, random search and the
  cold-start agent.
- Replaying machine A's ranking without an LLM was about **4×** slower than the policy. The
  LLM contributes **rules** (block sizes from cache sizes, what to tune first), not a list of
  A's good answers.

**When does it help?** We repeated the study on a stencil and a hash join.

![When rules help](assets/projects/gemm-tuning-agent/transfer_map.png)

The policy's advantage grows as the source machine's answer stops working on the target. On
the hash join the best configuration is identical on every machine, so simply copying it wins.

**Live check.** 57 of 63 live searches agreed with the replay. The one real mismatch (a
stencil policy on machine B) came from a hard-coded 1% acceptance margin that sits inside the
live measurement noise, a limit of replay-based evaluation.

## Lessons learned

- **Transfer rules, not answers.** A's best configuration was a poor guide whenever the
  machines differed in the dimension that mattered (micro-kernel width, SMT or L2 size).
- **A starting point and a search are both needed.** The policy's starting point alone
  reached only 25–62% of the best; its hill-climb fixed the rules that were wrong for the new
  machine.
- **Generations vary.** Two of ten GEMM policies never reached 95% on one machine, and
  machine A cannot tell good policies from bad ones. In practice, generate several and test
  them on at least one other machine.
- **The margin over simple search is small.** The 1.6× gain over OFAT is real but modest; it
  matters most when measurements are expensive.
