"""Sequential vs pipelined client for sim_server.py."""
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import requests

URL = "http://127.0.0.1:8765/infer"
NUM_BATCHES, BATCH_SIZE, CLIENT_SECONDS = 8, 12, 0.1


def step(batch: int) -> list[int]:
    time.sleep(CLIENT_SECONDS)  # load + decode the batch
    ids = list(range(batch * BATCH_SIZE, (batch + 1) * BATCH_SIZE))
    results = requests.post(URL, json={"ids": ids}, timeout=60).json()["results"]
    time.sleep(CLIENT_SECONDS)  # post-process
    return results


def sequential() -> list[int]:
    return [r for b in range(NUM_BATCHES) for r in step(b)]


def pipelined(in_flight: int = 3) -> list[int]:
    out = []
    with ThreadPoolExecutor(max_workers=in_flight) as pool:
        pending = deque(pool.submit(step, b) for b in range(min(in_flight, NUM_BATCHES)))
        for b in range(NUM_BATCHES):
            out.extend(pending.popleft().result())  # oldest first: keeps order
            nxt = b + len(pending) + 1
            if nxt < NUM_BATCHES:
                pending.append(pool.submit(step, nxt))
    return out


if __name__ == "__main__":
    mode = sys.argv[1]
    t = time.perf_counter()
    res = sequential() if mode == "sequential" else pipelined()
    assert res == list(range(NUM_BATCHES * BATCH_SIZE)), "order broken"
    print(f"{mode}: {time.perf_counter() - t:.2f}s")
