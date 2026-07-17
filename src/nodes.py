import math
from src.config import (
    ModelConfig, HardwareConfig,
    kv_cache_size_mb, max_kv_cache_mb,
    DECODE_BATCH_ALPHA, PREFILL_BATCH_BETA,
)


class PrefillNode:
    def __init__(self, model: ModelConfig, hw: HardwareConfig):
        self.model = model
        self.hw    = hw

    def prefill_time_ms(self, prompt_len: int, batch_size: int = 1) -> float:
        single = self.model.prefill_ms_per_token * prompt_len
        if batch_size <= 1:
            return single
        return single * (batch_size ** PREFILL_BATCH_BETA)

    def kv_size_mb(self, seq_len: int) -> float:
        return kv_cache_size_mb(self.model, seq_len)


class DecodeNode:
    def __init__(self, model: ModelConfig, hw: HardwareConfig):
        self.model     = model
        self.hw        = hw
        self.max_kv_mb = max_kv_cache_mb(hw)

    def decode_step_ms(self, active_batch: int = 1) -> float:
        """
        Time per decode step with memory-bandwidth contention.
        Uses actual batch size at scheduling time, not capacity.
        """
        base = self.model.decode_ms_per_token
        if active_batch <= 1:
            return base
        return base * (1.0 + DECODE_BATCH_ALPHA * math.log(active_batch))

    def can_admit(self, current_kv_mb: float, new_kv_mb: float) -> bool:
        return (current_kv_mb + new_kv_mb) <= self.max_kv_mb


class TransferModel:
    def __init__(self, hw: HardwareConfig):
        self.hw = hw

    def transfer_time_ms(self, kv_size_mb: float) -> float:
        xfer_ms = (kv_size_mb / 1024) / self.hw.bandwidth_gb_s * 1000
        return self.hw.base_latency_ms + xfer_ms

    def effective_transfer_time_ms(self, kv_size_mb: float) -> float:
        return self.transfer_time_ms(kv_size_mb) * (1.0 - self.hw.transfer_overlap)
