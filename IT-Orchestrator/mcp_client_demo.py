import asyncio
import os
import httpx
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client

async def main():
    headers = {}
    if os.getenv("ECHOMIND_TUTORIAL_TOKEN"):
        headers["Authorization"] = "Bearer " + os.environ["ECHOMIND_TUTORIAL_TOKEN"]
    async with httpx.AsyncClient(headers=headers, timeout=30, trust_env=False) as http:
        async with streamable_http_client("http://localhost:8000/mcp/", http_client=http) as (read, write, _):
            async with ClientSession(read, write) as session:
                await session.initialize()
                catalog = await session.list_tools()
                print("tools:", [tool.name for tool in catalog.tools])
                result = await session.call_tool("search_local_knowledge", {"query": "HTTP 401 登录规范", "top_k": 3})
                assert not result.isError, result
                print("results:", result.structuredContent)
                stats = await session.read_resource("echomind://knowledge/stats")
                print("stats:", stats.contents[0].text)

asyncio.run(main())