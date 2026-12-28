"""限制当前 Python 进程中，Agent 和邮件流水线同时发出的模型请求数。"""

from threading import BoundedSemaphore

from cs329z_hw1.types import LMCallable, Message


# 同济 API 的并发上限为 3。单独限制每个线程池的大小还不够：
# 两个会话各启动 3 个分类线程时，合计可能会同时发出 6 个请求。
MAX_CONCURRENT_CALLS = 3
_SLOTS = BoundedSemaphore(MAX_CONCURRENT_CALLS)


def call_model(lm: LMCallable, messages: list[Message]) -> str:
    """每发出一次模型请求占用一个名额。返回或抛出异常时都会自动归还。"""
    # 只在真正调用模型时获取名额。不能用它包住整个 Agent 循环或摘要流水线，
    # 否则外层会占着名额等待内层线程，而内层线程也需要名额才能继续。
    with _SLOTS:
        return lm(messages)
