import heapq
from dataclasses import dataclass, field
from typing import List, Tuple

from src.config import (
    ModelConfig, HardwareConfig, WorkloadConfig,
    kv_cache_size_mb, max_kv_cache_mb,
)
from src.nodes import PrefillNode, DecodeNode, TransferModel
from src.workload import Request


@dataclass
class RequestResult:
    request_id:       int
    arrival_time:     float
    prefill_start:    float
    prefill_end:      float
    transfer_end:     float
    decode_start:     float
    first_token_time: float
    decode_end:       float
    prompt_len:       int
    output_len:       int
    kv_size_mb:       float
    dropped:          bool = False
    drop_reason:      str = ""

    @property
    def ttft_ms(self) -> float:
        if self.dropped:
            return float("inf")
        return (self.first_token_time - self.arrival_time) * 1000

    @property
    def tbt_ms(self) -> float:
        if self.dropped or self.output_len <= 1:
            return 0.0
        return ((self.decode_end - self.first_token_time) * 1000) / (self.output_len - 1)

    @property
    def e2e_ms(self) -> float:
        if self.dropped:
            return float("inf")
        return (self.decode_end - self.arrival_time) * 1000

    @property
    def queue_wait_ms(self) -> float:
        return (self.prefill_start - self.arrival_time) * 1000

    @property
    def prefill_ms(self) -> float:
        return (self.prefill_end - self.prefill_start) * 1000

    @property
    def transfer_ms(self) -> float:
        return (self.transfer_end - self.prefill_end) * 1000

    @property
    def decode_queue_ms(self) -> float:
        return (self.decode_start - self.transfer_end) * 1000

    @property
    def decode_ms(self) -> float:
        return (self.decode_end - self.decode_start) * 1000


def _dropped(req: Request, reason: str) -> RequestResult:
    t = req.arrival_time
    return RequestResult(
        request_id=req.request_id,
        arrival_time=t,
        prefill_start=t,
        prefill_end=t,
        transfer_end=t,
        decode_start=t,
        first_token_time=t,
        decode_end=t,
        prompt_len=req.prompt_len,
        output_len=req.output_len,
        kv_size_mb=0.0,
        dropped=True,
        drop_reason=reason,
    )


def simulate_coupled(
    requests: list,
    model: ModelConfig,
    hw: HardwareConfig,
    workload: WorkloadConfig,
) -> list:
    prefill_node = PrefillNode(model, hw)
    decode_node  = DecodeNode(model, hw)
    kv_budget_mb = max_kv_cache_mb(hw)

    results = []
    node_free = 0.0

    for req in sorted(requests, key=lambda r: r.arrival_time):
        prefill_start = max(node_free, req.arrival_time)

        if (prefill_start - req.arrival_time) * 1000 > workload.ttft_slo_ms:
            results.append(_dropped(req, "ttft_slo"))
            continue

        full_kv = kv_cache_size_mb(model, req.prompt_len + req.output_len)
        if full_kv > kv_budget_mb:
            results.append(_dropped(req, "oom"))
            continue

        p_ms = prefill_node.prefill_time_ms(req.prompt_len, batch_size=1)
        prefill_end = prefill_start + p_ms / 1000

        decode_start = prefill_end
        step_ms = decode_node.decode_step_ms(active_batch=1)
        first_token_time = decode_start + step_ms / 1000
        decode_end = decode_start + step_ms * req.output_len / 1000

        node_free = decode_end

        results.append(RequestResult(
            request_id=req.request_id,
            arrival_time=req.arrival_time,
            prefill_start=prefill_start,
            prefill_end=prefill_end,
            transfer_end=prefill_end,
            decode_start=decode_start,
            first_token_time=first_token_time,
            decode_end=decode_end,
            prompt_len=req.prompt_len,
            output_len=req.output_len,
            kv_size_mb=full_kv,
        ))

    return results


@dataclass(order=True)
class _ActiveDecode:
    finish_time: float
    kv_mb: float = field(compare=False)
    req_id: int = field(compare=False)


@dataclass
class _ReadyForDecode:
    req: Request
    prefill_start: float
    prefill_end: float
    transfer_end: float
    prompt_kv_mb: float
    full_kv_mb: float


def _simulate_prefill_and_transfer(
    requests: list,
    model: ModelConfig,
    hw: HardwareConfig,
    workload: WorkloadConfig,
) -> Tuple[list, list]:
    """
    Fase 1: simula apenas prefill + transfer.
    Usa micro-batching com janela curta (prefill_batch_wait_ms).
    Retorna:
      - ready_entries: requests prontas para decode
      - dropped_results: drops já decididos no prefill
    """
    prefill_node = PrefillNode(model, hw)
    transfer = TransferModel(hw)

    reqs = sorted(requests, key=lambda r: r.arrival_time)
    ready_entries = []
    dropped = []

    i = 0
    n = len(reqs)
    prefill_free = 0.0
    wait_window_s = hw.prefill_batch_wait_ms / 1000.0

    while i < n:
        first = reqs[i]
        prefill_start = max(prefill_free, first.arrival_time)

        if (prefill_start - first.arrival_time) * 1000 > workload.ttft_slo_ms:
            dropped.append(_dropped(first, "ttft_slo"))
            i += 1
            continue

        batch = [first]
        i += 1
        batch_deadline = prefill_start + wait_window_s

        while i < n and len(batch) < hw.prefill_batch_size and reqs[i].arrival_time <= batch_deadline:
            batch.append(reqs[i])
            i += 1

        valid_batch = []
        for req in batch:
            if (prefill_start - req.arrival_time) * 1000 > workload.ttft_slo_ms:
                dropped.append(_dropped(req, "ttft_slo"))
            else:
                valid_batch.append(req)

        if not valid_batch:
            continue

        max_prompt = max(r.prompt_len for r in valid_batch)
        p_ms = prefill_node.prefill_time_ms(max_prompt, batch_size=len(valid_batch))
        prefill_end = prefill_start + p_ms / 1000
        prefill_free = prefill_end

        for req in valid_batch:
            prompt_kv_mb = kv_cache_size_mb(model, req.prompt_len)
            full_kv_mb = kv_cache_size_mb(model, req.prompt_len + req.output_len)
            transfer_end = prefill_end + transfer.effective_transfer_time_ms(prompt_kv_mb) / 1000

            ready_entries.append(_ReadyForDecode(
                req=req,
                prefill_start=prefill_start,
                prefill_end=prefill_end,
                transfer_end=transfer_end,
                prompt_kv_mb=prompt_kv_mb,
                full_kv_mb=full_kv_mb,
            ))

    ready_entries.sort(key=lambda x: x.transfer_end)
    return ready_entries, dropped


def simulate_disaggregated(
    requests: list,
    model: ModelConfig,
    hw: HardwareConfig,
    workload: WorkloadConfig,
) -> list:
    """
    Fase 1: prefill + transfer
    Fase 2: decode event-driven usando transfer_end como evento real
    """
    decode_node = DecodeNode(model, hw)
    kv_budget_mb = max_kv_cache_mb(hw)

    ready_entries, prefill_drops = _simulate_prefill_and_transfer(
        requests=requests,
        model=model,
        hw=hw,
        workload=workload,
    )

    results = list(prefill_drops)

    active: List[_ActiveDecode] = []
    pending: List[_ReadyForDecode] = []
    decode_kv_used = 0.0

    idx = 0
    n = len(ready_entries)
    t = 0.0

    def retire_until(now: float):
        nonlocal decode_kv_used
        while active and active[0].finish_time <= now:
            slot = heapq.heappop(active)
            decode_kv_used -= slot.kv_mb

    while idx < n or pending or active:
        next_ready = ready_entries[idx].transfer_end if idx < n else float("inf")
        next_finish = active[0].finish_time if active else float("inf")

        t = min(next_ready, next_finish)
        if t == float("inf"):
            break

        retire_until(t)

        while idx < n and ready_entries[idx].transfer_end <= t:
            entry = ready_entries[idx]
            if entry.full_kv_mb > kv_budget_mb:
                results.append(_dropped(entry.req, "oom"))
            else:
                pending.append(entry)
            idx += 1

        admitted_any = True
        while admitted_any:
            admitted_any = False
            if not pending:
                break

            still_pending = []
            for entry in pending:
                if len(active) >= hw.decode_batch_size:
                    still_pending.append(entry)
                    continue

                if decode_kv_used + entry.full_kv_mb > kv_budget_mb:
                    still_pending.append(entry)
                    continue

                if (t - entry.req.arrival_time) * 1000 > workload.ttft_slo_ms:
                    results.append(_dropped(entry.req, "ttft_slo"))
                    admitted_any = True
                    continue

                active_batch = len(active) + 1
                step_ms = decode_node.decode_step_ms(active_batch=active_batch)

                decode_start = t
                first_token_time = decode_start + step_ms / 1000
                decode_end = decode_start + step_ms * entry.req.output_len / 1000

                decode_kv_used += entry.full_kv_mb
                heapq.heappush(active, _ActiveDecode(
                    finish_time=decode_end,
                    kv_mb=entry.full_kv_mb,
                    req_id=entry.req.request_id,
                ))

                results.append(RequestResult(
                    request_id=entry.req.request_id,
                    arrival_time=entry.req.arrival_time,
                    prefill_start=entry.prefill_start,
                    prefill_end=entry.prefill_end,
                    transfer_end=entry.transfer_end,
                    decode_start=decode_start,
                    first_token_time=first_token_time,
                    decode_end=decode_end,
                    prompt_len=entry.req.prompt_len,
                    output_len=entry.req.output_len,
                    kv_size_mb=entry.full_kv_mb,
                ))
                admitted_any = True

            pending = still_pending

        if pending and not active and idx >= n:
            # nada mais vai liberar memória/capacidade
            for entry in pending:
                results.append(_dropped(entry.req, "oom_or_capacity_deadlock"))
            pending.clear()

    return results
