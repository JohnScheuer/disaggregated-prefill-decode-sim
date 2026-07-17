import numpy as np
from dataclasses import dataclass

@dataclass
class Request:
    request_id:     int
    arrival_time:   float   # seconds
    prompt_len:     int
    output_len:     int

def generate_requests(
    arrival_rate:   float,
    prompt_len:     int,
    output_len:     int,
    duration_s:     float,
    seed:           int = 42,
) -> list:
    rng = np.random.default_rng(seed)
    requests = []
    t = 0.0
    req_id = 0

    while t < duration_s:
        inter_arrival = rng.exponential(1.0 / arrival_rate)
        t += inter_arrival
        if t >= duration_s:
            break

        # Add variance to lengths (±20%)
        p_len = max(16, int(rng.normal(prompt_len,  prompt_len  * 0.2)))
        o_len = max(8,  int(rng.normal(output_len,  output_len  * 0.2)))

        requests.append(Request(
            request_id=req_id,
            arrival_time=t,
            prompt_len=p_len,
            output_len=o_len,
        ))
        req_id += 1

    return requests
