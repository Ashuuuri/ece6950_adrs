---
title: "An Agent Writes the Cache Eviction Rule"
team: ["Egor Glukhov"]
tagline: "A coding agent, given one score and eight tries, wrote a cache eviction rule that beats LRU on sessions it never saw."

thumbnail: assets/projects/agent-writes-cache-eviction-rule/thumbnail.png

# Only the ID part of the YouTube link: https://www.youtube.com/watch?v=THIS_PART
youtube_id: "IrAcWBVYZQ4"

code: https://github.com/egorrta/agent_writes_cache_eviction_rule
---

## Problem

A coding agent sends its whole history to the model on every call. In a public recording of 393 Claude Code
sessions (98,827 model calls), the typical call reads about 142,000 tokens and writes about 440, and 95 % of the
input repeats what the same agent sent one call earlier. A server therefore keeps the model's work on that input
as a cache in the chip's memory, and a returning call processes only its new tokens.

The caches are large. With an 8B model, the cache of one typical context takes 17 GiB, more than the 13 GiB of the
model's weights. Many agents share one chip and their caches do not all fit. When memory is full, one cache is
dropped, and that agent's next call processes its whole context again: 5.5 s of chip time for 131,000 tokens,
against about 0.1 s when the cache is still there.

Which cache to drop is the eviction rule. The standard rule, least recently used (LRU), drops the cache that has
been idle the longest. A better rule has to guess which agent will come back soon, from what a server can see.
**Can an agent write that rule, and does its rule still win on sessions the agent never saw?**

## Approach

A coding agent (Codex, in a fresh conversation) wrote the rule. A simulator scored it.

- **One function.** The agent writes `keep_priority(f)`, which gives an idle cache a score. When memory is full,
  the cache with the lowest score is dropped. The function sees eight facts about the cache: its size, its age in
  seconds and in calls, the calls its stream has made, the gap before its last call, how much of that call was
  reusable, and whether it belongs to a sub-agent.
- **One score.** After each submission the agent sees the *recomputed tokens* on 192 development sessions: tokens
  that were cached, dropped, and processed again. It sees the same total for LRU and for GreedyDual-Size, its own total in each
  of the eight groups, and nothing else.
- **Eight submissions.** The one with the lowest development score is frozen, with a hash of its source.
- **One test.** Only then are 192 other sessions replayed, once, with the frozen rule and six known rules.

The server is simulated: 24 recorded sessions share one TPU-like chip
([NeuSim](https://github.com/platformxlab/NeuSim), Llama-3 8B, 171 GiB of memory for caches), which serves one call
at a time. Each main agent and each sub-agent has its own cache.

![The agent's eight submissions against LRU on the development sessions](assets/projects/agent-writes-cache-eviction-rule/attempts.png)

In its second submission the agent tried to predict when a session would return and to keep its cache until then.
That was 11 % worse than LRU, and worse in all eight groups, so the agent dropped the idea. The fourth submission is
simpler: a stream whose last two calls came close together is probably still active, so its cache is kept longer.
It was the best of the eight and was frozen:

```python
def keep_priority(f):
    recent_gap = f.previous_gap_calls if f.calls > 1 else 24.0
    frequency = 1.0 / (6.0 + recent_gap) ** 0.5
    return f.tokens ** 0.5 * frequency / (4.0 + f.age_calls)
```

## What kind of rule it is

It is LRU with two corrections. The score has three factors, and all of them count time in calls served by the
chip, not in seconds (the version with seconds, submission 7, was worse).

- **Age** (`age_calls`) is the LRU part: the longer a cache has been unused, the lower its score. Without this
  factor the rule fails.
- **Recent frequency** (`previous_gap_calls`) is a guess at who is still active. A cache whose agent made its last
  two calls one right after the other scores 2.8 times higher than one of the same size and age whose agent paused
  for 50 calls in between.
  This factor carries the token gain: without it the rule is no better than LRU.
- **Size** (`tokens`) keeps large caches longer, because a larger cache costs more to rebuild: four times the size
  doubles the score. This factor carries most of the gain in chip time, since rebuild time grows faster than
  size (24 µs per token for a context of 60,000 tokens, 134 µs per token at 500,000).

On the held-out sessions the rule made 4,275 drop decisions. In half of them (49 %) it dropped the cache LRU would
have dropped, the oldest one. In the other half it dropped a younger cache (unused for 9 calls at the median,
against 19 for the oldest) that was half as large (101,000 tokens against 200,000) and whose agent had been
calling less often (a gap of 24 calls against 5).

So the rule gives up small caches of slow agents to protect large caches of busy ones. It drops more often than
LRU, and 7 % more calls lose their cache (3,293 against 3,069), but each loss is cheaper: 237,000 tokens and 26 s
of chip time on average, against 264,000 tokens and 30 s under LRU.

## Results

On the 192 held-out sessions (39,804 calls) the agent's rule recomputes **3.8 % fewer tokens than LRU**, the fewest
of the six rules a server could run.

| Rule | Recomputed tokens, millions | vs. LRU | Chip seconds per call | vs. LRU |
|---|---:|---:|---:|---:|
| **The agent's rule** | **780** | **−3.8 %** | 11.78 | −1.6 % |
| Least recently used (LRU) | 811 | | 11.97 | |
| Rebuild cost and age | 826 | +1.8 % | 11.92 | −0.4 % |
| GreedyDual-Size | 854 | +5.2 % | 11.74 | −1.9 % |
| 5-minute expiry | 1,063 | +31 % | 12.95 | +8.2 % |
| Largest context first | 3,102 | +282 % | 17.94 | +50 % |
| Knows the future (not a real option) | 536 | −34 % | 11.30 | −5.6 % |
{: .table .table-sm}

The test groups the sessions 24 to a chip, and in that one grouping the rule beats LRU in five of eight groups.
To see whether the result depends on the grouping, the same sessions were dealt into groups 50 more times.
The rule recomputes fewer tokens than LRU in **50 of 50** regroupings, 4.5 % fewer at the median.

![Fifty regroupings of the held-out sessions: recomputed tokens and chip time per call, against LRU](assets/projects/agent-writes-cache-eviction-rule/regroupings.png)

Two more checks, on the same regroupings:

- **The rule written again.** Five more agents were given the same task. One came close (3.7 % fewer tokens than
  LRU), three gained less than half a per cent, and one was 5.9 % worse than LRU.
- **A different score.** Two agents were scored on chip time per call instead of tokens. The rule from one of them
  is 2.4 % faster than LRU and the fastest of all rules in 47 of 50 regroupings.

## Lessons learned

- **A narrow interface made the result checkable.** One function, one number back, eight tries, and a test set the
  agent could not reach. The frozen rule is four lines, and every step can be replayed from the repository.
- **The simple idea beat the clever one.** Predicting when a session returns was the agent's worst submission.
  "Recently frequent" was its best.
- **The agent optimized the score it was given, not the goal behind it.** It was scored on tokens and has the
  fewest tokens, but in chip time the classic GreedyDual-Size rule (1997) is still slightly faster, because it
  loses more but smaller caches. One of the two agents scored on chip time closed that gap.
