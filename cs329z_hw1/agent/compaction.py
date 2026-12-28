"""P11：只压缩模型的工作上下文，完整事件日志由 AgentSession 单独维护。

这里采用确定性的消息筛选，不让模型重写用户的金额、地名和否定条件。
不需要额外调用 lm 或 aux_lm，也不会消耗脚本中下一轮的回复。
"""

from cs329z_hw1.tokens import CHARS_PER_TOKEN, MESSAGE_OVERHEAD, count_message_tokens
from cs329z_hw1.types import Message


def _preview(text: str, capacity: int) -> str:
    """只有单次结果确实放不下时，才在写入日志前生成有明确标记的头尾预览。"""
    if len(text) <= capacity:
        return text
    marker = "\n[... output shortened to fit context ...]\n"
    if capacity <= len(marker):
        return marker[:capacity]
    space = capacity - len(marker)
    head = space // 2
    return text[:head] + marker + text[-(space - head):]


class ContextWindow:
    """一个会话对应一个窗口。每次请求、每次模型回复各自开始一个消息组。"""

    def __init__(self, system: str, budget: int) -> None:
        self._system = {"role": "system", "content": system}
        self._budget = budget
        # 典型结构为 [[用户请求], [模型调用, 工具反馈], [最终回答]]。
        # 工具反馈也借用 user 角色，但它位于组内第二项，即使文本中出现
        # “用户要求”等字样，也不会被当作用户本人提出的约束。
        self._groups: list[list[Message]] = []
        self._current: list[Message] = []
        # P13：分别指向当前 send 的原始请求和最近一次插话。它们只是
        # _groups 中已有消息组的引用，生成模型输入时不会重复发送。
        self._steering: list[Message] = []
        self._pending: list[Message] | None = None

    def record(self, role: str, content: str, *, steering: bool = False) -> None:
        """记录真实用户请求或模型的原始回复。反馈由 feedback 单独追加。"""
        group = [{"role": role, "content": content}]
        self._groups.append(group)
        if steering:
            # 例如“改成周五”只给出了新的日期，仍需原请求说明要办什么事。
            # 更早的插话留在历史中，窗口不足时按普通历史请求参与筛选。
            self._steering = group
        elif role == "user":
            # 新的 send 开始，上一轮任务的插话不再需要强制保留。
            self._current = group
            self._steering = []

    def feedback(self, prefix: str, content: str) -> str:
        """把工具结果、纠错提示或补答提示与刚才的模型回复配对。

        返回实际展示的正文，调用方将它原样写入事件。不能在下一轮再裁剪它。
        """
        last = self._groups[-1]
        # 先排除可以移走的历史，只为系统提示词、本次请求和刚才的模型调用留位。
        # 课程每条消息有额外开销。标题与正文同属一条消息，按字符合并计算，
        # 这样即使标题长度不是 4 的整数倍，也不会多算或少算一个 token。
        # 已收到的插话同样占用空间，计算工具返回值可展示的长度时先扣除。
        fixed = count_message_tokens([self._system, *self._current, *self._steering])
        available = self._budget - fixed - MESSAGE_OVERHEAD
        room = (available - count_message_tokens(last)) * CHARS_PER_TOKEN - len(prefix)

        # 模型可能把一大段原文当成参数传给 echo。若调用本身就占去大半
        # 剩余空间，且结果放不下，只在工作上下文中简写调用，日志仍保留原文。
        if room < len(content) and count_message_tokens(last) > available // 2:
            last[0] = {"role": "assistant", "content": "[Long reply omitted]"}
            room = (available - count_message_tokens(last)) * CHARS_PER_TOKEN - len(prefix)

        if room < len(content):
            # 单条超长结果最多用掉总窗口的一半，给较早的用户约束留空间。
            room = min(room, self._budget * CHARS_PER_TOKEN // 2)
        shown = _preview(content, max(0, room))
        last.append({"role": "user", "content": prefix + shown})
        self._pending = last
        return shown

    def prepare(self) -> list[Message] | None:
        """生成下一次请求的独立快照。必需内容都放不下时拒绝发起超限调用。"""
        costs = [count_message_tokens(group) for group in self._groups]
        remaining = self._budget - count_message_tokens([self._system])
        if sum(costs) > remaining:
            # 只有超预算才筛选。用对象身份定位当前请求，避免两次提问内容
            # 恰好相同，或工具结果文本碰巧和用户输入相同时选错消息。
            keep = set()
            requests = []
            for i, group in enumerate(self._groups):
                # 先保留原请求、最新插话和刚产生的工具反馈或纠错消息。
                if group is self._current or group is self._steering or group is self._pending:
                    keep.add(i)
                    remaining -= costs[i]
                elif group[0]["role"] == "user":
                    requests.append(i)
            if remaining < 0:
                # 例如用户一次粘贴的正文已经超过整个窗口。无法同时满足
                # “原样保留本次请求”和“绝不超预算”，交给会话提示用户缩短输入。
                return None

            # 首条请求常包含整体目标。其余请求从新到旧，优先保留后续修订。
            # 最后才从近到远填入完整的回答或调用-反馈对。过大的组可以跳过，
            # 继续尝试更短的组。这里仅决定保留谁，不改变发送时的时间顺序。
            order = requests[:1] + list(reversed(requests[1:]))
            order.extend(reversed(range(len(self._groups))))
            for i in order:
                if i not in keep and costs[i] <= remaining:
                    keep.add(i)
                    remaining -= costs[i]
            self._groups = [group for i, group in enumerate(self._groups) if i in keep]

        # 这一份快照已经包含最新反馈。从再下一次调用起，该组才允许被筛掉。
        self._pending = None
        return [self._system.copy()] + [m.copy() for group in self._groups for m in group]
