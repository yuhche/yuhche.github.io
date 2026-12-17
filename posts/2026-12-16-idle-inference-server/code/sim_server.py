"""A tiny inference server around a slow, CPU-bound 'simulator' (stand-in for any heavy model)."""
import asyncio
import os
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

from fastapi import FastAPI, Request

SIM_SECONDS = 0.4
BLOCKING = os.environ.get("BLOCKING") == "1"
app = FastAPI()
pool: ProcessPoolExecutor | None = None


def simulate(image_id: int) -> int:
    """Burn SIM_SECONDS of CPU, like a cycle-accurate simulator would."""
    end = time.process_time() + SIM_SECONDS
    x = 0
    while time.process_time() < end:
        x += 1
    return image_id


@app.on_event("startup")
def start_pool():
    global pool
    pool = ProcessPoolExecutor(max_workers=int(os.environ.get("WORKERS", "8")), mp_context=get_context("spawn"))


@app.post("/infer")
async def infer(request: Request):
    ids = (await request.json())["ids"]
    if BLOCKING:
        return {"results": list(pool.map(simulate, ids))}  # freezes the event loop
    loop = asyncio.get_running_loop()
    return {"results": await asyncio.gather(*(loop.run_in_executor(pool, simulate, i) for i in ids))}
