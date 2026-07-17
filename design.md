# Design Document — disaggregated-prefill-decode-sim

## Overview

This project is a discrete-event simulator for studying the tradeoff between:

- **coupled serving**: prefill and decode sharing the same GPU/node
- **disaggregated serving**: prefill and decode running on separate nodes with explicit KV-cache transfer

The simulator is analytical. It does **not** execute a real LLM. Instead, it models latency, throughput, queueing, memory usage, and KV transfer overhead using calibrated timing parameters.

The main goal is to answer:

> When does separating prefill and decode increase throughput enough to justify KV-cache transfer overhead?

---

## Motivation

Modern LLM serving has two distinct phases:

### Prefill
- processes the input prompt
- typically **compute-bound**
- scales well with batching
- can monopolize GPU compute for long prompts

### Decode
- generates tokens autoregressively
- typically **memory-bandwidth-bound**
- latency-sensitive
- benefits from low token inter-arrival time

If both phases share the same GPU, the system suffers from interference:
- long prefills delay decode
- long decodes delay new prefills
- low-latency token generation and high prompt throughput compete for the same resource

Disaggregated serving removes this interference by splitting the phases across nodes.

---

## Simulation goals

The simulator compares two architectures:

### 1. Coupled baseline
- one logical node/GPU
- prefill and decode execute on the same device
- requests are effectively serialized
- no KV transfer cost

### 2. Disaggregated
- one prefill node
- one decode node
- prefill produces KV cache
- KV cache is transferred over an interconnect
- decode runs independently with its own concurrency and memory constraints

The simulation measures:
- TTFT (time to first token)
- TBT (time between tokens)
- end-to-end latency
- throughput
- completion rate
- drop rate
- transfer overhead
- queueing behavior

---

## Core modeling assumptions

## 1. Request arrivals
Requests are generated with a Poisson process:
- configurable `arrival_rate`
- fixed duration window
- prompt and output lengths sampled with variance around target values

This creates realistic burstiness instead of perfectly periodic arrivals.

## 2. Model timing
Each model is parameterized by:
- layers
- heads / KV heads
- head dimension
- hidden dimension
- prefill cost per token
- decode cost per token step

These timing values are treated as calibrated constants.

## 3. KV cache sizing
KV cache size is approximated as:

- `2 * n_layers * n_kv_heads * head_dim * seq_len * 2 bytes`

where:
- `2` = K + V
- `2 bytes` = FP16

This makes the simulation GQA-aware through `n_kv_heads`.

## 4. Prefill batching
Prefill batching is modeled with sublinear scaling:

- `prefill_time(batch) = single_time * batch^beta`

with `beta < 1`.

This captures the fact that batched prefill improves throughput but is not perfectly linear.

## 5. Decode contention
Decode token time increases with active batch size:

- `decode_step_ms(batch) = base * (1 + alpha * ln(batch))`

This approximates memory-bandwidth contention:
- more concurrent decodes increase throughput
- but token latency per request worsens with batch size

## 6. Transfer overlap
KV transfer is modeled as:
- fixed base latency
- bandwidth-dependent transfer time
- optional overlap with compute

Effective transfer time is:

- `raw_transfer * (1 - transfer_overlap)`

This captures NVLink-like overlap behavior.

## 7. GPU memory constraints
Each decode node has:
- total GPU memory
- model memory footprint
- remaining KV memory budget

A request can only be admitted if its full KV footprint fits in the remaining budget.

## 8. SLO-aware dropping
The simulator includes a TTFT SLO threshold.
Requests can be dropped when queueing becomes extreme or when the system reaches capacity-related deadlock conditions.

---

## Final simulation architecture

The final implementation uses a **two-phase event-driven design** for the disaggregated path.

## Phase 1 — Prefill + transfer
The simulator first computes:
- prefill start time
- prefill end time
- transfer end time

Prefill uses:
- batch size limit
- micro-batching wait window
- sublinear prefill scaling

The output of phase 1 is a set of requests that become **ready for decode** at `transfer_end`.

## Phase 2 — Decode scheduling
Decode is simulated as a true event-driven process:
- requests arrive into the decode queue at `transfer_end`
- active decodes are maintained in a min-heap ordered by finish time
- completed decodes retire and free KV memory
- pending requests are admitted immediately when:
  - a decode slot is available
  - enough KV memory is available

This version avoids the earlier artifact where decode only started at coarse scheduling boundaries.

---

## Why the final design is better

Earlier versions had two issues:
1. decode admission could lag behind actual KV arrival
2. batching logic could wait too aggressively in light-load regimes

The final design fixes both by:
- using `transfer_end` as a real decode-arrival event
- introducing a **micro-batching wait window** instead of waiting for full batches

This yields better TTFT behavior, especially in low and medium load scenarios.

---

## Project modules

## `src/config.py`
Defines:
- model library
- hardware library
- workload config
- KV cache sizing
- memory budget helpers

## `src/workload.py`
Generates requests:
- Poisson arrivals
- noisy prompt length
- noisy output length

## `src/nodes.py`
Implements:
- prefill timing model
- decode timing model
- transfer model

## `src/simulator.py`
Implements:
- coupled simulation
- disaggregated two-phase event-driven simulation
- result dataclass
- drop handling
- decode heap scheduling

## `src/metrics.py`
Aggregates:
- throughput
- TTFT / TBT / E2E latency
- queue wait
- completion rate
- drop rate
- transfer overhead

## `src/analysis.py`
Produces:
- heatmaps
- throughput/TTFT curves
- transfer plots
- summary tables

---

## Main parameters swept

The project sweeps:

- arrival rate: `1, 2, 4, 8, 16 req/s`
- prompt length: `128, 256, 512`
- output length: `64, 128, 256`
- interconnect:
  - PCIe 3.0
  - PCIe 4.0
  - NVLink v3
  - NVLink v4
- model:
  - 7B
  - 13B
  - 70B

This creates a broad space of operating regimes:
- low load / under-utilized
- moderate queueing
- fully saturated decode
- memory-limited heavy-model regimes

---

## Main findings encoded by the simulator

The simulator consistently shows:

1. **Disaggregation improves throughput in most configurations**
2. **TTFT benefits are strongest when coupled serving is queueing-heavy**
3. **Transfer overhead is usually small compared to decode cost**
4. **Interconnect speed matters less than decode concurrency in many regimes**
5. **Large models gain disproportionately in throughput**
6. **Small/medium models can show extremely large TTFT gains under queueing**

---

## Interpretation caveats

This is still a simplified analytical model. It does not model:

- real CUDA kernel launch effects
- exact batch scheduler policies from vLLM/TGI
- speculative decoding
- prefix caching / prompt reuse
- tensor/pipeline parallel execution details
- heterogeneous clusters
- preemption/reordering strategies from production systems
- exact NCCL / transport contention
- token-level dynamic batching across requests in continuous serving engines

So the outputs should be interpreted as:
- **architecture-level trends**
- **capacity planning signals**
- **relative comparisons**
not exact production latencies

---

## Future work

Possible next steps:

### 1. Goodput-oriented metrics
Use:
- successful completed requests per GPU
- successful output tokens per second
instead of raw throughput only

### 2. Continuous batching model
Model a shared decode engine that batches at token boundaries more realistically.

### 3. Separate hardware per role
Use:
- stronger compute-heavy prefill nodes
- higher-memory decode nodes

### 4. Memory fragmentation / admission policy
Model:
- KV fragmentation
- admission prioritization
- eviction / preemption

### 5. Longer contexts
Extend prompt lengths to:
- 2K
- 4K
- 8K
where transfer overhead becomes more meaningful.

---

## Design conclusion

The final design intentionally balances:
- simplicity
- transparency
- interpretability
- enough realism to expose the core tradeoff

That tradeoff is:

> Disaggregating prefill and decode usually improves system throughput and often improves TTFT dramatically, while KV transfer overhead remains small in most practical regimes.

---

## Author

João Felipe De Souza  
2026
