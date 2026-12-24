import argparse
import asyncio
import json
import os
import sys

from pathlib import Path

from dotenv import load_dotenv
from mcp import Client, StdioServerParameters
from openai import AsyncOpenAI
from sentence_transformers import SentenceTransformer


# ============================================================
# 1. LLM 설정
# ============================================================

load_dotenv()

MODEL = "gpt-5.6-luna"


# ============================================================
# 2. 실습 데이터
# ============================================================

# RAG에서 사용할 업무 규정
POLICIES = [
    {
        "id": "P1",
        "text": (
            "미사용 상품은 수령일로부터 7일 이내에 "
            "반품을 신청할 수 있습니다."
        )
    },
    {
        "id": "P2",
        "text": (
            "상품이 발송되기 전에는 "
            "주문 취소를 신청할 수 있습니다."
        )
    }
]


# Agentic Workflow에서 사용할 매출 데이터
SALES = {
    "의류": {
        "previous": 10000000,
        "current": 7000000
    },
    "전자제품": {
        "previous": 8000000,
        "current": 8500000
    },
    "생활용품": {
        "previous": 5000000,
        "current": 4500000
    }
}


# 테스트할 사용자 질문
CASES = {
    "summary": (
        "다음 문의를 한 문장으로 요약해 주세요: "
        "지난주 산 운동화를 반품하고 싶어요."
    ),
    "rag": (
        "회사 규정상 미사용 상품의 "
        "반품 신청 기한은 며칠인가요?"
    ),
    "price": (
        "25,000원짜리 상품 2개에 5,000원 할인을 적용한 "
        "구매 금액을 계산해 주세요."
    ),
    "order": (
        "주문번호 A100의 배송 상태를 "
        "주문 관리 시스템에서 조회해 주세요."
    ),
    "agent": (
        "지난주 대비 이번 주 전체 매출을 확인하고 "
        "감소했다면 가장 크게 감소한 상품군도 알려주세요."
    ),
    "multi": (
        "다음 고객 문의를 요약하고 "
        "회사의 반품 규정도 안내해 주세요: "
        "지난주 산 운동화를 반품하고 싶어요."
    )
}


# 라우터가 선택할 수 있는 워크플로우
ROUTES = {
    "single_llm",
    "rag",
    "tool_calling",
    "mcp",
    "agentic_workflow"
}


# ============================================================
# 3. 공통 LLM 함수
# ============================================================

def parse_json(text: str) -> dict:
    """LLM의 JSON 응답을 Python 딕셔너리로 변환합니다."""

    raw = text.strip()

    if raw.startswith("```"):
        raw = raw.split("\n", 1)[1].rsplit("```", 1)[0].strip()

    result = json.loads(raw)

    if not isinstance(result, dict):
        raise ValueError("JSON 객체가 필요합니다.")

    return result


async def llm_text(
    llm: AsyncOpenAI,
    instructions: str,
    content: str
) -> str:
    """LLM을 호출하고 텍스트 결과를 반환합니다."""

    response = await llm.responses.create(
        model=MODEL,
        instructions=instructions,
        input=content
    )

    if response.status != "completed" or not response.output_text:
        raise RuntimeError(
            "LLM의 텍스트 응답을 확인할 수 없습니다."
        )

    return response.output_text


# ============================================================
# 4. 라우터
# ============================================================

async def route_workflows(
    llm: AsyncOpenAI,
    question: str
) -> list[str]:
    """사용자 요청에 필요한 워크플로우를 선택합니다."""

    instructions = """
    사용자의 요청에 필요한 워크플로우를 고르세요.

    - single_llm: 고객 문의 분류·요약
    - rag: 회사 규정·문서 질의응답
    - tool_calling: 가격·금액 계산
    - mcp: 주문 관리 시스템의 주문·배송 조회
    - agentic_workflow: 중간 매출 분석 결과를 확인한 후
      추가 분석을 결정하는 작업

    독립적인 작업이 여러 개면 필요한 워크플로우를
    모두 선택하세요.

    전체 매출을 확인하고 그 결과에 따라 상품군별 추가 분석을
    결정하는 요청에는 agentic_workflow를 선택하세요.

    agentic_workflow가 내부에서 사용할 기능을
    별도로 중복 선택하지 마세요.

    설명 없이 JSON 객체만 반환하세요.

    예:
    {"workflows": ["single_llm", "rag"]}
    """

    response = await llm_text(
        llm,
        instructions,
        question
    )

    data = parse_json(response)

    selected = data.get("workflows")

    if not isinstance(selected, list) or not selected:
        raise ValueError(
            "라우팅 결과에 워크플로우 목록이 없습니다."
        )

    if any(
        not isinstance(name, str) or name not in ROUTES
        for name in selected
    ):
        raise ValueError(
            f"허용되지 않은 라우팅 결과: {selected}"
        )

    # 중복된 워크플로우 제거
    return list(dict.fromkeys(selected))


# ============================================================
# 5. 단일 LLM 호출 워크플로우
# ============================================================

async def single_llm_workflow(
    llm: AsyncOpenAI,
    question: str
) -> dict:
    """고객 문의 내용을 요약합니다."""

    answer = await llm_text(
        llm,
        (
            "고객 문의만 한 문장으로 요약하세요. "
            "주문 조회나 규정 안내는 하지 마세요."
        ),
        question
    )

    return {
        "answer": answer
    }


# ============================================================
# 6. RAG 워크플로우
# ============================================================

class PolicyRetriever:
    """Hugging Face 임베딩을 이용한 간단한 문서 검색기."""

    def __init__(self):

        # 임베딩 모델 준비
        self.model = SentenceTransformer(
            "intfloat/multilingual-e5-small"
        )

        # 업무 규정 임베딩
        self.vectors = self.model.encode(
            [
                "passage: " + item["text"]
                for item in POLICIES
            ],
            normalize_embeddings=True
        )

    def search(self, question: str) -> dict:
        """질문과 가장 유사한 규정을 검색합니다."""

        # 질문 임베딩
        vector = self.model.encode(
            "query: " + question,
            normalize_embeddings=True
        )

        # 코사인 유사도 계산
        scores = self.vectors @ vector

        best_index = int(scores.argmax())

        return {
            **POLICIES[best_index],
            "similarity": round(
                float(scores[best_index]), 4
            )
        }


async def rag_workflow(
    llm: AsyncOpenAI,
    retriever: PolicyRetriever,
    question: str
) -> dict:
    """관련 업무 규정을 검색하고 답변을 생성합니다."""

    # 1. 관련 규정 검색
    document = retriever.search(question)

    # 2. 검색된 규정을 이용한 답변 생성
    answer = await llm_text(
        llm,
        (
            "제공된 업무 규정에 근거하여 답변하세요. "
            "규정에 없는 내용은 추측하지 마세요."
        ),
        (
            f"[업무 규정]\n{document['text']}\n\n"
            f"[사용자 요청]\n{question}"
        )
    )

    return {
        "answer": answer,
        "document_id": document["id"],
        "similarity": document["similarity"]
    }


# ============================================================
# 7. 실제 Python 도구
# ============================================================

# 구매 금액 계산
def calculate_total_price(
    price: int,
    quantity: int,
    discount: int
) -> dict:

    if any(
        type(value) is not int
        for value in (price, quantity, discount)
    ):
        raise ValueError(
            "금액과 수량은 정수여야 합니다."
        )

    total = price * quantity

    if price < 0 or quantity <= 0:
        raise ValueError(
            "상품 가격과 수량이 올바르지 않습니다."
        )

    if not (0 <= discount <= total):
        raise ValueError(
            "할인 금액이 올바르지 않습니다."
        )

    return {
        "total_price": total - discount
    }


# 매출 데이터 검증
def validate_sales_data() -> None:

    if not SALES:
        raise ValueError(
            "매출 데이터가 없습니다."
        )

    for category, values in SALES.items():
        previous = values.get("previous")
        current = values.get("current")

        if (
            type(previous) is not int
            or type(current) is not int
            or previous <= 0
            or current < 0
        ):
            raise ValueError(
                f"{category}: 매출 데이터가 올바르지 않습니다."
            )


# 전체 매출 분석
def calculate_sales_growth() -> dict:

    validate_sales_data()

    previous = sum(
        values["previous"]
        for values in SALES.values()
    )

    current = sum(
        values["current"]
        for values in SALES.values()
    )

    change = current - previous

    return {
        "previous_sales": previous,
        "current_sales": current,
        "change": change,
        "growth_rate": round(
            change / previous * 100,
            2
        )
    }


# 상품군별 매출 분석
def analyze_category_sales() -> dict:

    validate_sales_data()

    changes = {
        category: values["current"] - values["previous"]
        for category, values in SALES.items()
    }

    largest_category = min(
        changes,
        key=changes.get
    )

    largest_change = changes[largest_category]

    return {
        "changes": changes,
        "largest_decrease_category": (
            largest_category
            if largest_change < 0
            else None
        ),
        "largest_decrease_amount": (
            largest_change
            if largest_change < 0
            else 0
        )
    }


# ============================================================
# 8. Tool Schema
# ============================================================

def make_tool(
    name: str,
    description: str,
    properties: dict | None = None
) -> dict:
    """LLM에 제공할 Tool Schema를 생성합니다."""

    properties = properties or {}

    return {
        "type": "function",
        "name": name,
        "description": description,
        "parameters": {
            "type": "object",
            "properties": properties,
            "required": list(properties),
            "additionalProperties": False
        },
        "strict": True
    }


# Tool Calling에서 사용할 도구
PRICE_TOOLS = [
    make_tool(
        "calculate_total_price",
        "상품의 최종 구매 금액을 계산합니다.",
        {
            "price": {"type": "integer"},
            "quantity": {"type": "integer"},
            "discount": {"type": "integer"}
        }
    )
]


# MCP에서 사용할 도구
ORDER_TOOLS = [
    make_tool(
        "lookup_order",
        "주문번호로 주문·배송 상태를 조회합니다.",
        {
            "order_id": {"type": "string"}
        }
    )
]


# 단일 Agent에서 사용할 분석 도구
AGENT_TOOLS = [
    make_tool(
        "calculate_sales_growth",
        "전체 매출 합계와 증감률을 계산합니다."
    ),
    make_tool(
        "analyze_category_sales",
        "상품군별 매출 변화와 최대 감소 상품군을 계산합니다."
    )
]


# ============================================================
# 9. 실제 도구 실행 함수
# ============================================================

async def execute_tool(
    name: str,
    args: dict,
    mcp_client: Client
) -> dict:
    """LLM이 선택한 실제 도구를 실행합니다."""

    # 1. 구매 금액 계산
    if name == "calculate_total_price":

        if set(args) != {
            "price",
            "quantity",
            "discount"
        }:
            raise ValueError(
                "구매 금액 도구의 매개변수가 올바르지 않습니다."
            )

        return calculate_total_price(**args)

    # 2. MCP 주문 조회
    if name == "lookup_order":

        if (
            set(args) != {"order_id"}
            or not isinstance(args["order_id"], str)
        ):
            raise ValueError(
                "주문 조회 매개변수가 올바르지 않습니다."
            )

        # MCP Client를 통해 실제 Server 호출
        result = await mcp_client.call_tool(
            "lookup_order",
            args
        )

        if result.is_error:
            raise RuntimeError(
                "MCP 주문 조회에 실패했습니다."
            )

        # 구조화된 반환값 확인
        data = result.structured_content

        if isinstance(data, dict):
            data = data.get("result", data)

        else:
            # 텍스트 반환값 처리
            texts = [
                item.text
                for item in result.content
                if getattr(item, "type", "") == "text"
            ]

            if not texts:
                raise RuntimeError(
                    "MCP 도구의 반환값이 없습니다."
                )

            data = json.loads(texts[0])

        if (
            not isinstance(data, dict)
            or data.get("status") == "error"
        ):
            raise ValueError(
                "주문 정보를 조회하지 못했습니다."
            )

        return data

    # 3. 매출 분석 도구 입력 검증
    if args != {}:
        raise ValueError(
            "매출 분석 도구에는 매개변수가 없습니다."
        )

    # 4. 전체 매출 분석
    if name == "calculate_sales_growth":
        return calculate_sales_growth()

    # 5. 상품군별 분석
    if name == "analyze_category_sales":
        return analyze_category_sales()

    raise ValueError(
        "허용되지 않은 도구입니다."
    )


# ============================================================
# 10. Tool Calling / MCP / Agent Loop
# ============================================================

async def run_tool_loop(
    llm: AsyncOpenAI,
    mcp_client: Client,
    question: str,
    task: str
) -> dict:
    """도구 선택·실행·결과 확인을 반복합니다."""

    # 1. 워크플로우별 사용할 도구 지정
    if task == "tool_calling":

        tools = PRICE_TOOLS

        expected = {
            "calculate_total_price"
        }

        extra = (
            "계산 도구를 사용한 뒤 "
            "결과에 근거하여 답변하세요."
        )

    elif task == "mcp":

        tools = ORDER_TOOLS

        expected = {
            "lookup_order"
        }

        extra = (
            "주문 상태는 MCP 주문 조회 도구로 확인하세요."
        )

    elif task == "agentic_workflow":

        # 데이터 검증은 반드시 수행
        validate_sales_data()

        tools = AGENT_TOOLS

        # 전체 매출 분석은 반드시 수행
        expected = {
            "calculate_sales_growth"
        }

        extra = (
            "먼저 전체 매출 분석 결과를 확인하세요. "
            "전체 매출이 감소했고 사용자가 상품군 분석을 "
            "요청했다면 상품군별 분석 도구를 추가 호출하세요. "
            "매출 감소의 원인은 추측하지 마세요."
        )

    else:
        raise ValueError(
            "알 수 없는 실행 경로입니다."
        )

    # 2. Agent 및 도구 사용 지침
    instructions = (
        "당신은 데이터 분석 보조자입니다. "
        "도구 결과에 없는 정보를 만들지 마세요. "
        + extra
    )

    next_input = question
    previous_id = None

    history = []
    succeeded = set()

    allowed_names = {
        tool["name"]
        for tool in tools
    }

    # 3. 최대 6회의 LLM 호출
    for step in range(1, 7):

        # Agentic Workflow에서는
        # 첫 번째 호출에 전체 매출 도구만 제공
        available = (
            tools[:1]
            if task == "agentic_workflow"
            and previous_id is None
            else tools
        )

        # 4. LLM 요청 구성
        request = {
            "model": MODEL,
            "instructions": instructions,
            "input": next_input,
            "tools": available,
            "tool_choice": (
                "required"
                if previous_id is None
                else "auto"
            ),
            "parallel_tool_calls": False,
            "store": True
        }

        if previous_id is not None:
            request["previous_response_id"] = previous_id

        # 5. LLM이 다음 작업 판단
        response = await llm.responses.create(
            **request
        )

        if response.status != "completed":
            raise RuntimeError(
                "도구 선택을 위한 LLM 요청이 완료되지 않았습니다."
            )

        # 6. 도구 호출 요청 확인
        calls = [
            item
            for item in response.output
            if item.type == "function_call"
        ]

        # 7. 도구 호출이 없으면 최종 답변 반환
        if not calls:

            if not response.output_text:
                raise RuntimeError(
                    "최종 답변이 비어 있습니다."
                )

            missing = sorted(
                expected - succeeded
            )

            return {
                "answer": response.output_text,
                "history": history,
                "completed": len(missing) == 0,
                "missing_tools": missing
            }

        # 8. 도구 호출이 있으면 실제 실행
        outputs = []

        for call in calls:

            try:
                args = json.loads(
                    call.arguments
                )

                if not isinstance(args, dict):
                    raise ValueError(
                        "매개변수는 JSON 객체여야 합니다."
                    )

                if call.name not in allowed_names:
                    raise ValueError(
                        "허용되지 않은 도구입니다."
                    )

                if call.name in succeeded:
                    raise ValueError(
                        "이미 실행된 도구입니다."
                    )

                # 실제 Python / MCP 도구 실행
                data = await execute_tool(
                    call.name,
                    args,
                    mcp_client
                )

                result = {
                    "status": "success",
                    "data": data
                }

                succeeded.add(call.name)

                # 전체 매출이 감소한 경우에만 상품군별 분석 필요
                if (
                    call.name == "calculate_sales_growth"
                    and data["change"] < 0
                ):
                    expected.add("analyze_category_sales")

            except (
                ValueError,
                TypeError,
                KeyError,
                RuntimeError
            ) as error:

                result = {
                    "status": "error",
                    "message": str(error)
                }

            # 9. 실행 이력 기록
            history.append({
                "step": step,
                "tool": call.name,
                "result": result
            })

            print(
                f"    [{step}회차] "
                f"{call.name}: {result['status']}"
            )

            print(
                "    반환값:",
                json.dumps(
                    result,
                    ensure_ascii=False
                )
            )

            # 10. LLM에 전달할 도구 결과 구성
            outputs.append({
                "type": "function_call_output",
                "call_id": call.call_id,
                "output": json.dumps(
                    result,
                    ensure_ascii=False
                )
            })

        # 11. 다음 LLM 호출에 이전 결과 연결
        previous_id = response.id
        next_input = outputs

    raise RuntimeError(
        "최대 LLM 반복 횟수에 도달했습니다."
    )


# ============================================================
# 11. 라우팅 기반 LLM 오케스트레이션
# ============================================================

async def run_orchestration(
    llm: AsyncOpenAI,
    mcp_client: Client,
    retriever: PolicyRetriever,
    question: str
) -> dict:
    """라우팅 → 워크플로우 실행 → 결과 통합."""

    # 1. 라우팅
    selected = await route_workflows(
        llm,
        question
    )

    print("  라우팅:", selected)

    # 2. 선택된 워크플로우 실행
    results = {}

    for name in selected:

        if name == "single_llm":

            results[name] = await single_llm_workflow(
                llm,
                question
            )

        elif name == "rag":

            results[name] = await rag_workflow(
                llm,
                retriever,
                question
            )

        else:

            results[name] = await run_tool_loop(
                llm,
                mcp_client,
                question,
                name
            )

    # 3. 하나의 워크플로우만 실행한 경우
    if len(results) == 1:

        answer = next(
            iter(results.values())
        )["answer"]

    # 4. 여러 워크플로우를 실행한 경우
    else:

        partial_answers = {
            name: item["answer"]
            for name, item in results.items()
        }

        answer = await llm_text(
            llm,
            (
                "다음 워크플로우 결과를 한 답변으로 통합하세요. "
                "없는 사실은 추가하지 마세요."
            ),
            json.dumps(
                partial_answers,
                ensure_ascii=False
            )
        )

    return {
        "routes": selected,
        "results": results,
        "answer": answer
    }


# ============================================================
# 12. 전체 프로그램 실행
# ============================================================

async def main() -> None:

    # 1. 실행할 테스트 유형 선택
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--case",
        choices=["all", *CASES.keys()],
        default="all"
    )

    args = parser.parse_args()

    # 2. API 키 확인
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError(
            ".env 파일에 OPENAI_API_KEY를 설정해야 합니다."
        )

    # 3. MCP Server 파일 경로 확인
    server_path = Path(__file__).with_name(
        "mcp_server.py"
    )

    if not server_path.is_file():
        raise FileNotFoundError(
            "mcp_server.py 파일이 필요합니다."
        )

    # 4. MCP Server 실행 정보 설정
    server = StdioServerParameters(
        command=sys.executable,
        args=["-u", str(server_path)]
    )

    # 5. RAG 문서 검색기 준비
    retriever = PolicyRetriever()

    # 6. LLM 및 MCP Client 연결
    async with (
        AsyncOpenAI() as llm,
        Client(server) as mcp_client
    ):

        # 7. MCP Server의 도구 확인
        tool_list = await mcp_client.list_tools()

        names = {
            tool.name
            for tool in tool_list.tools
        }

        if "lookup_order" not in names:
            raise RuntimeError(
                "MCP Server에 lookup_order 도구가 없습니다."
            )

        # 8. 사용자 질문별 실행
        for key, question in CASES.items():

            if args.case != "all" and key != args.case:
                continue

            print(f"\n=== {key} ===")
            print("질문:", question)

            # 9. 오케스트레이션 실행
            result = await run_orchestration(
                llm,
                mcp_client,
                retriever,
                question
            )

            # 10. 실행 결과 확인
            for name, data in result["results"].items():

                if "document_id" in data:
                    print(
                        "  검색 문서:",
                        data["document_id"]
                    )

                if "history" in data:

                    print(
                        "  실행 도구:",
                        [
                            event["tool"]
                            for event in data["history"]
                        ]
                    )

                    print(
                        "  필수 도구 완료:",
                        data["completed"]
                    )

                    if data["missing_tools"]:
                        print(
                            "  누락 도구:",
                            data["missing_tools"]
                        )

            print(
                "답변:",
                result["answer"]
            )


# ============================================================
# 13. 실행 시작점
# ============================================================

if __name__ == "__main__":
    asyncio.run(main())