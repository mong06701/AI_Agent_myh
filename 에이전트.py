prices = {'라떼': 4500, '모카': 5000}
stocks = {'라떼': 3, '모카': 0}

def get_price(name):
    return f"{name} 한 잔은 {prices[name]:,}원입니다."

def get_stock(name):
    if stocks[name] == 0:
        return f"{name}는 품절입니다."
    return f"{name}는 {stocks[name]}잔 남았습니다."

def find_menu(question):
    for name in prices:
        if name in question:
            return name
    return None

def agent(question):
    name = find_menu(question)
    if name is None:
        return "메뉴를 확인해 주세요. 라떼와 모카가 있습니다."

    if "얼마" in question or "가격" in question:
        return get_price(name)
    if "남" in question or "재고" in question:
        return get_stock(name)
    return "가격과 재고 중 무엇이 궁금하세요?"

def agent_v2(question):
    name = find_menu(question)
    if name is None:
        return "메뉴를 확인해 주세요. 라떼와 모카가 있습니다."

    answers = []
    if "얼마" in question or "가격" in question:
        answers.append(get_price(name))
    if "남" in question or "재고" in question:
        answers.append(get_stock(name))

    if len(answers) == 0:
        return "가격과 재고 중 무엇이 궁금하세요?"
    return " ".join(answers)


if __name__ == "__main__":
    while True:
        question = input("카페에 질문하세요 (종료는 Enter) ").strip()
        if not question:
            break
        print(agent_v2(question))
