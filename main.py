import asyncio
import math
import json
import os

from io import StringIO
from pathlib import Path

import pandas as pd

from dotenv import load_dotenv
from openai import OpenAI
from mcp import Client, StdioServerParameters
from mcp.types import TextContent


# 1. API 키 및 모델 설정
load_dotenv()

openai_client = OpenAI()
MODEL = "gpt-5.6-luna"


# 2. 실습용 CSV 파일 준비
DATA_DIR = Path.cwd() / "mcp_demo_data"
DATA_DIR.mkdir(exist_ok=True)

CSV_PATH = (DATA_DIR / "sales.csv").resolve()

CSV_PATH.write_text(
    "category,previous,current\n"
    "의류,10000000,7000000\n"
    "전자제품,8000000,8500000\n"
    "생활용품,5000000,4500000\n",
    encoding="utf-8"
)


# 3. 기존 Filesystem MCP Server 연결 설정
def create_server_config():

    package = "@modelcontextprotocol/server-filesystem"

    args = [
        "-y",
        package,
        "--read-only",
        str(DATA_DIR.resolve())
    ]

    if os.name == "nt":
        return StdioServerParameters(
            command="cmd",
            args=["/c", "npx", *args]
        )

    return StdioServerParameters(
        command="npx",
        args=args
    )


# 4. CSV 데이터 분석 함수
def analyze_sales(csv_text: str) -> dict:

    df = pd.read_csv(StringIO(csv_text))

    required = {"category", "previous", "current"}

    if not required.issubset(df.columns):
        raise ValueError("필수 컬럼이 누락되었습니다.")

    if df.empty or df[list(required)].isna().any().any():
        raise ValueError("매출 데이터가 비어 있거나 누락되었습니다.")

    if df["category"].duplicated().any():
        raise ValueError("중복 상품군이 존재합니다.")

    for column in ["previous", "current"]:
        df[column] = pd.to_numeric(
            df[column],
            errors="raise"
        )

    if (df[["previous", "current"]] < 0).any().any():
        raise ValueError("매출에 음수 값이 있습니다.")

    previous = int(df["previous"].sum())
    current = int(df["current"].sum())

    if previous == 0:
        raise ValueError("지난주 매출이 0입니다.")

    growth = (current - previous) / previous * 100

    df["change"] = df["current"] - df["previous"]

    largest = df.sort_values("change").iloc[0]

    largest_decrease = None

    if largest["change"] < 0:
        largest_decrease = {
            "category": str(largest["category"]),
            "change": int(largest["change"])
        }

    return {
        "status": "success",
        "source": "sales.csv / Filesystem MCP Server",
        "previous_sales": previous,
        "current_sales": current,
        "growth_rate": round(growth, 2),
        "largest_decrease": largest_decrease
    }


# 5. MCP Server에서 실제 CSV 읽기
async def load_sales_from_mcp(mcp_client) -> dict:

    result = await mcp_client.call_tool(
        "read_text_file",
        {"path": str(CSV_PATH)}
    )

    if result.is_error:
        raise RuntimeError("MCP 파일 읽기에 실패했습니다.")

    # 구조화된 결과가 있으면 우선 사용
    structured = result.structured_content

    if (
        isinstance(structured, dict)
        and isinstance(structured.get("content"), str)
    ):
        csv_text = structured["content"]

    else:
        # 텍스트 콘텐츠에서 파일 내용 확인
        csv_text = next(
            (
                item.text
                for item in result.content
                if isinstance(item, TextContent)
            ),
            None
        )

    if csv_text is None:
        raise ValueError("CSV 파일 내용을 확인할 수 없습니다.")

    return analyze_sales(csv_text)


# 6. LLM에 제공할 Tool Schema
tools = [
    {
        "type": "function",
        "name": "load_sales_data",
        "description": (
            "허용된 매출 CSV 파일을 MCP로 읽어 "
            "전체 매출 증감률과 매출 감소액이 "
            "가장 큰 상품군을 분석합니다."
        ),
        "parameters": {
            "type": "object",
            "properties": {},
            "required": [],
            "additionalProperties": False
        },
        "strict": True
    }
]


# 7. MCP와 LLM 연결
async def main():

    server_config = create_server_config()

    async with Client(server_config) as mcp_client:

        # MCP Server 제공 도구 확인
        mcp_tools = await mcp_client.list_tools()

        tool_names = {
            tool.name
            for tool in mcp_tools.tools
        }

        print("=== MCP 도구 목록 ===")
        print(sorted(tool_names))

        if "read_text_file" not in tool_names:
            raise RuntimeError(
                "Filesystem MCP의 read_text_file 도구가 없습니다."
            )

        # 8. 사용자 질문
        question = (
            "이번 주 전체 매출은 지난주보다 얼마나 변했고, "
            "가장 많이 감소한 상품군은 무엇인가요?"
        )

        instructions = (
            "당신은 데이터 분석 보조자입니다. "
            "매출 정보가 필요하면 load_sales_data 도구를 사용하세요. "
            "도구의 실제 계산 결과만 이용하여 답변하세요. "
            "매출 변화의 원인을 추측하지 마세요."
        )

        # 9. LLM의 도구 호출 요청
        first_response = openai_client.responses.create(
            model=MODEL,
            instructions=instructions,
            input=question,
            tools=tools,
            tool_choice="required",
            parallel_tool_calls=False
        )

        if first_response.status != "completed":
            raise RuntimeError("첫 번째 LLM 요청이 완료되지 않았습니다.")

        tool_outputs = []

        # 10. LLM이 요청한 도구 확인
        for call in first_response.output:

            if call.type != "function_call":
                continue

            print("\n=== LLM 도구 호출 요청 ===")
            print("도구:", call.name)
            print("매개변수:", call.arguments)

            try:
                if call.name == "load_sales_data":
                    if json.loads(call.arguments) != {}:
                        raise ValueError("이 도구에는 입력값이 필요하지 않습니다.")

                    # 실제 MCP 도구 호출 및 Python 분석
                    result = await load_sales_from_mcp(mcp_client)
                else:
                    raise ValueError("허용되지 않은 도구입니다.")

            except MCPError as e:
                result = {
                    "status": "error",
                    "message": f"MCP 요청 오류: {e.message}"
                }

            except (ValueError, RuntimeError, TypeError) as e:
                result = {
                    "status": "error",
                    "message": str(e)
                }

            print("\n=== MCP 기반 분석 결과 ===")
            print(result)

            # 11. 도구 결과를 LLM에 전달할 형식
            tool_outputs.append({
                "type": "function_call_output",
                "call_id": call.call_id,
                "output": json.dumps(
                    result,
                    ensure_ascii=False
                )
            })

        if not tool_outputs:
            raise RuntimeError("도구 호출 요청이 없습니다.")

        # 12. 결과를 LLM에 다시 전달
        final_response = openai_client.responses.create(
            model=MODEL,
            previous_response_id=first_response.id,
            instructions=(
                "도구 결과에 근거하여 답변하세요. "
                "status가 error이면 수치를 추측하지 마세요."
            ),
            input=tool_outputs
        )

        if final_response.status != "completed":
            raise RuntimeError("최종 LLM 요청이 완료되지 않았습니다.")

        print("\n=== LLM 최종 답변 ===")
        print(final_response.output_text)


# 13. 실행
if __name__ == "__main__":
    asyncio.run(main())