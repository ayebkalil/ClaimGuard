"""Start the ClaimGuard MCP server and call its four tools over stdio."""
import asyncio
import os
import sys

from mcp import ClientSession, StdioServerParameters, stdio_client


async def main():
    server = StdioServerParameters(
        command=sys.executable,
        args=["-m", "src.mcp_server", "--serve"],
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
    )
    calls = {
        "verify_customer_order": {"order_id": "BBY-100001"},
        "check_device_warranty": {"order_id": "BBY-100001"},
        "search_retail_policies": {"query": "return window for open-box laptops"},
        "assess_return_eligibility": {"delivery_date": "2026-11-10", "product_category": "Laptop"},
    }
    async with stdio_client(server) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            available = await session.list_tools()
            print("MCP tools:", [tool.name for tool in available.tools])
            for name, args in calls.items():
                result = await session.call_tool(name, args)
                if result.is_error:
                    raise RuntimeError(f"{name} failed: {result.content}")
                print(name, result.content[0].text.splitlines()[0])


if __name__ == "__main__":
    asyncio.run(main())
