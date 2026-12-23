import asyncio


async def main():
    async with asyncio.timeout(2):
        print("작업 시작")

        await asyncio.sleep(3)

        print("작업 완료")


asyncio.run(main())