"""Bound concurrent credential work without blocking the API event loop."""

import asyncio

from fastapi import HTTPException


async def run_bounded_hash(executor, slots, busy_detail, operation, *args):
    if not slots.acquire(blocking=False):
        raise HTTPException(503, busy_detail, headers={"Retry-After": "1"})
    try:
        future = executor.submit(operation, *args)
    except RuntimeError:
        slots.release()
        raise
    # A cancelled request can leave a running hash behind until its worker returns.
    future.add_done_callback(lambda _: slots.release())
    return await asyncio.wrap_future(future)
