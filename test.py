import asyncio
import os

from io import StringIO
from pathlib import Path

import pandas as pd

from mcp import Client, StdioServerParameters
from mcp.types import TextContent


# 1. 실습 디렉터리와 파일 준비
DATA_DIR = (Path.cwd() / "mcp_validation_data").resolve()
DATA_DIR.mkdir(exist_ok=True)

VALID_PATH = DATA_DIR / "sales_valid.csv"
INVALID_PATH = DATA_DIR / "sales_invalid.csv"
MISSING_PATH = DATA_DIR / "sales_missing.csv"


# 2. 정상 데이터
VALID_PATH.write_text(
    "category,previous,current\n"
    "의류,10000000,7000000\n"
    "전자제품,8000000,8500000\n"
    "생활용품,5000000,4500000\n",
    encoding="utf-8"
)


# 3. 필수 컬럼이 누락된 데이터
INVALID_PATH.write_text(
    "category,previous\n"
    "의류,10000000\n"
    "전자제품,8000000\n",
    encoding="utf-8"
)


# 4. MCP Server 실행 설정
def create_server_config():
    args = [
        "-y",
        "@modelcontextprotocol/server-filesystem",
        "--read-only",
        str(DATA_DIR)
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


# 5. MCP 도구 결과에서 텍스트 추출
def extract_file_text(result):
    # 도구 실행 오류 확인
    if result.is_error:
        raise RuntimeError("MCP 도구 실행에 실패했습니다.")

    # 구조화된 결과가 있는 경우
    structured = result.structured_content

    if (
        isinstance(structured, dict)
        and isinstance(structured.get("content"), str)
    ):
        return structured["content"]

    # 일반 텍스트 콘텐츠 확인
    for item in result.content:
        if isinstance(item, TextContent):
            return item.text

    raise ValueError("파일 내용을 확인할 수 없습니다.")


# 6. CSV 데이터 검증 및 분석
def analyze_sales(csv_text):
    try:
        df = pd.read_csv(StringIO(csv_text))
    except (ValueError, pd.errors.ParserError) as e:
        raise ValueError("CSV 데이터 형식이 올바르지 않습니다.") from e

    required = {"category", "previous", "current"}

    if not required.issubset(df.columns):
        raise ValueError("필수 컬럼이 누락되었습니다.")

    if df.empty:
        raise ValueError("분석할 데이터가 없습니다.")

    if df[list(required)].isna().any().any():
        raise ValueError("결측치가 존재합니다.")

    if df["category"].duplicated().any():
        raise ValueError("상품군이 중복되었습니다.")

    for column in ["previous", "current"]:
        df[column] = pd.to_numeric(
            df[column],
            errors="raise"
        )

        if not df[column].map(math.isfinite).all():
            raise ValueError(
                "매출에 NaN 또는 무한대가 있습니다."
            )

        if (df[column] % 1 != 0).any():
            raise ValueError(
                "매출은 원 단위 정수여야 합니다."
            )

    if (df[["previous", "current"]] < 0).any().any():
        raise ValueError("음수 매출이 존재합니다.")

    previous = int(df["previous"].sum())
    current = int(df["current"].sum())

    if previous <= 0:
        raise ValueError("지난주 매출이 0 이하입니다.")

    growth = (current - previous) / previous * 100

    df["change"] = df["current"] - df["previous"]

    largest = df.sort_values("change").iloc[0]

    return {
        "previous_sales": previous,
        "current_sales": current,
        "growth_rate": round(growth, 2),
        "largest_decrease_category": (
            str(largest["category"])
            if largest["change"] < 0
            else None
        )
    }


# 7. MCP를 통한 파일 조회 및 결과 확인
async def check_file(client, label, path):
    print(f"\n=== {label} ===")

    try:
        result = await client.call_tool(
            "read_text_file",
            {"path": str(path)}
        )

        print("MCP 도구 오류:", result.is_error)

        csv_text = extract_file_text(result)
        analysis = analyze_sales(csv_text)

        print("데이터 검증: 통과")
        print("분석 결과:", analysis)

    except ValueError as e:
        print("데이터 검증 실패:", e)

    except Exception as e:
        print("MCP 조회 또는 실행 실패")
        print("오류 유형:", type(e).__name__)


# 8. MCP 연결 및 테스트
async def main():
    server_config = create_server_config()

    async with Client(server_config) as client:

        # 제공 도구 확인
        result = await client.list_tools()

        tool_names = {
            tool.name
            for tool in result.tools
        }

        print("=== MCP 연결 확인 ===")
        print("read_text_file 제공:", "read_text_file" in tool_names)
        print("write_file 제공:", "write_file" in tool_names)

        if "read_text_file" not in tool_names:
            raise RuntimeError("파일 읽기 도구가 없습니다.")

        write_tools = {
            "write_file",
            "edit_file",
            "append_file",
            "create_directory",
            "move_file",
            "copy_file"
        }

        if tool_names & write_tools:
            raise RuntimeError(
                "파일 변경 도구가 제공되고 있어 실행을 중단합니다."
            )

        # 정상 데이터
        await check_file(
            client,
            "정상 CSV",
            VALID_PATH
        )

        # 필수 컬럼 누락
        await check_file(
            client,
            "필수 컬럼 누락 CSV",
            INVALID_PATH
        )

        # 존재하지 않는 파일
        await check_file(
            client,
            "존재하지 않는 CSV",
            MISSING_PATH
        )


# 9. 실행
if __name__ == "__main__":
    try:
        asyncio.run(main())
    except Exception as e:
        print("MCP 연결 또는 실행 환경을 확인해야 합니다.")
        print("오류 유형:", type(e).__name__)