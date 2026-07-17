from dataclasses import dataclass

@dataclass
class ModelConfig:
    name:                  str
    n_layers:              int
    n_heads:               int
    n_kv_heads:            int
    head_dim:              int
    hidden_dim:            int
    prefill_ms_per_token:  float
    decode_ms_per_token:   float

@dataclass
class HardwareConfig:
    name:                  str
    bandwidth_gb_s:        float
    base_latency_ms:       float
    prefill_batch_size:    int
    decode_batch_size:     int
    gpu_memory_gb:         float
    model_memory_gb:       float
    transfer_overlap:      float
    prefill_batch_wait_ms: float   # novo: janela de micro-batching

@dataclass
class WorkloadConfig:
    arrival_rate:  float
    prompt_len:    int
    output_len:    int
    duration_s:    float
    ttft_slo_ms:   float = 60_000.0
    tbt_slo_ms:    float = 2_000.0

# decode_step_ms(batch) = base * (1 + alpha * ln(batch))
DECODE_BATCH_ALPHA = 0.24

# prefill_time_ms(batch) = single * batch^beta
PREFILL_BATCH_BETA = 0.7

MODELS = {
    "7B": ModelConfig(
        name="LLaMA-7B",
        n_layers=32, n_heads=32, n_kv_heads=32, head_dim=128, hidden_dim=4096,
        prefill_ms_per_token=0.12,
        decode_ms_per_token=8.5,
    ),
    "13B": ModelConfig(
        name="LLaMA-13B",
        n_layers=40, n_heads=40, n_kv_heads=40, head_dim=128, hidden_dim=5120,
        prefill_ms_per_token=0.22,
        decode_ms_per_token=14.0,
    ),
    "70B": ModelConfig(
        name="LLaMA-70B",
        n_layers=80, n_heads=64, n_kv_heads=8, head_dim=128, hidden_dim=8192,
        prefill_ms_per_token=0.95,
        decode_ms_per_token=58.0,
    ),
}

HARDWARE = {
    "pcie3": HardwareConfig(
        "PCIe 3.0",
        bandwidth_gb_s=16, base_latency_ms=0.5,
        prefill_batch_size=1, decode_batch_size=32,
        gpu_memory_gb=80, model_memory_gb=14,
        transfer_overlap=0.0,
        prefill_batch_wait_ms=0.0,
    ),
    "pcie4": HardwareConfig(
        "PCIe 4.0",
        bandwidth_gb_s=32, base_latency_ms=0.3,
        prefill_batch_size=2, decode_batch_size=32,
        gpu_memory_gb=80, model_memory_gb=14,
        transfer_overlap=0.0,
        prefill_batch_wait_ms=0.5,
    ),
    "nvlink3": HardwareConfig(
        "NVLink v3",
        bandwidth_gb_s=200, base_latency_ms=0.05,
        prefill_batch_size=4, decode_batch_size=64,
        gpu_memory_gb=80, model_memory_gb=14,
        transfer_overlap=0.5,
        prefill_batch_wait_ms=1.0,
    ),
    "nvlink4": HardwareConfig(
        "NVLink v4",
        bandwidth_gb_s=400, base_latency_ms=0.02,
        prefill_batch_size=4, decode_batch_size=64,
        gpu_memory_gb=80, model_memory_gb=14,
        transfer_overlap=0.75,
        prefill_batch_wait_ms=1.0,
    ),
}

def kv_cache_size_mb(model: ModelConfig, seq_len: int) -> float:
    bytes_total = 2 * model.n_layers * model.n_kv_heads * model.head_dim * seq_len * 2
    return bytes_total / (1024 ** 2)

def max_kv_cache_mb(hw: HardwareConfig) -> float:
    return (hw.gpu_memory_gb - hw.model_memory_gb) * 1024
