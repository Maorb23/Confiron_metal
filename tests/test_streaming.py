import asyncio
import json

import aiohttp
import pytest
from aiohttp import web

from confiron_metal.benchmark import stream


def test_real_fragmented_sse_and_incomplete_stream():
    async def run():
        async def handler(request):
            payload = await request.json()
            response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
            await response.prepare(request)
            events = [
                {"choices": [{"delta": {"role": "assistant"}}]},
                {"choices": [{"delta": {"content": "hello"}}]},
                {"choices": [{"delta": {"content": " world"}, "finish_reason": "length"}]},
                {"choices": [], "usage": {"completion_tokens": 2}},
            ]
            for event in events:
                data = ("data: " + json.dumps(event) + "\n\n").encode()
                await response.write(data[:8])
                await asyncio.sleep(0.005)
                await response.write(data[8:])
            if not payload.get("incomplete"):
                await response.write(b"data: [DONE]\n\n")
            await response.write_eof()
            return response

        app = web.Application()
        app.router.add_post("/v1/chat/completions", handler)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]
        async with aiohttp.ClientSession() as session:
            result = await stream(session, f"http://127.0.0.1:{port}", {}, "test")
            assert result["text"] == "hello world"
            assert result["e2e_s"] >= result["ttft_s"] > 0
            assert result["tpot_s"] > 0
            trace = []
            with pytest.raises(RuntimeError, match="Incomplete stream"):
                await stream(
                    session, f"http://127.0.0.1:{port}", {"incomplete": True}, "bad", trace
                )
            assert trace[-1]["event"]["usage"]["completion_tokens"] == 2
        await runner.cleanup()

    asyncio.run(run())
