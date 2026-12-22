import asyncio
import sys
from pathlib import Path

from mcp import Client, StdioServerParameters


# 1. MCP Server 실행 정보 설정
BASE_DIR = Path(__file__).resolve().parent

server_params = StdioServerParameters(
    command=sys.executable,
    args=[str(BASE_DIR / "server.py")]
)


async def main():

    # 2. MCP Server 실행 및 연결
    async with Client(server_params) as mcp_client:

        # 3. 도구 목록 조회
        catalog = await mcp_client.list_tools()

        for tool in catalog.tools:
            print("도구 이름:", tool.name)
            print("도구 설명:", tool.description)

        # 4. 도구 실행 요청
        result = await mcp_client.call_tool(
            "get_sales_change",
            {
                "previous_sales": 10000000,
                "current_sales": 7000000
            }
        )

        # 5. 실행 결과 확인
        if result.is_error or result.structured_content is None:
            print("도구 응답 확인 필요:", result.content)
            return

        print("실행 결과:", result.structured_content)


if __name__ == "__main__":
    asyncio.run(main())