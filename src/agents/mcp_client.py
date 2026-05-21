import asyncio
from contextlib import asynccontextmanager
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
 
PARAMS = StdioServerParameters(
    command="python", args=["-m", "src.mcp_server.server"]
)
 
@asynccontextmanager
async def open_session():
    async with stdio_client(PARAMS) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            yield session
 
async def call_tool(name: str, args: dict):
    async with open_session() as session:
        result = await session.call_tool(name, args)
        return [c.text for c in result.content]
