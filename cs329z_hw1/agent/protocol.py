"""第 6 题：在只能收发文本的模型接口上，约定如何表示一次工具调用。

普通回答：两个数的和是 42。
工具请求：TOOL_CALL: {"name":"add","args":{"a":17,"b":25}}

这里只负责文本与 ToolCall 之间的转换。检查工具是否存在、参数是否符合
具体工具的 JSON Schema，以及执行 fn(**args)，都由第 5 题的注册表负责。
"""

import json
import math

from cs329z_hw1.types import ParsedResponse, ToolCall


# 只在回复开头识别这个保留前缀。普通回答里举一个 JSON 例子，或在正文中
# 提到 TOOL_CALL:，都不应该触发执行。渲染、格式化和解析共用同一个常量。
_PREFIX = "TOOL_CALL:"


def format_tool_call(text: str, call: ToolCall) -> str:
    """把一次调用写成模型回复。离线测试中的 ScriptedLM 会调用这个函数。"""
    # 新建外层字典，避免修改调用方传入的 ToolCall 或它的参数。
    # 可选的说明文字也放进 JSON。即使说明中出现协议前缀，也只是字符串内容。
    payload = {"name": call.name, "args": call.args}
    if text.strip():
        payload["text"] = text.strip()

    # 交给 JSON 编码器处理引号、换行和反斜杠。尤其不要写 str(call.args)，
    # 那样字典会变成一个字符串，后续也无法区分数字 1、1.0、布尔值和 "1"。
    # ensure_ascii=False 让中文可读，allow_nan=False 禁止输出非标准 JSON 数字。
    body = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return f"{_PREFIX} {body}"


def render_tools(schemas: list[dict]) -> str:
    """把注册表提供的工具清单和调用规则拼成系统提示词，不调用模型。"""
    # 课程在线测试用英文提问，因此也用英文说明规则。示例由上面的格式化器
    # 生成，保证教给模型的格式与离线脚本使用的格式一致。示例中的名称是占位符。
    example = format_tool_call("", ToolCall("tool_name", {"parameter": "value"}))
    # 直接保留每个工具的完整 Schema，包括必填项、类型、枚举值等限制。
    # 每行一个工具，后续换成搜索、读邮件等工具时无需修改这里的提示词。
    catalog = "\n".join(
        json.dumps(schema, ensure_ascii=False, separators=(",", ":")) for schema in schemas
    )
    return (
        "To use a tool, output ONLY this prefix and one JSON object, then stop:\n"
        f"{example}\n"
        "Replace the placeholders with an exact tool name and its arguments. "
        "Follow its parameters schema, including required keys, types and enum values. "
        "Use {} for no arguments. Preserve literal text exactly, escaping quotes, "
        "backslashes and newlines in JSON strings. An optional top-level string "
        '"text" may describe the action. No Markdown, no second call. '
        "Wait for the tool result before continuing. For a final answer use plain text "
        f"without the {_PREFIX} prefix.\nAvailable tools:\n{catalog}"
    )


def _unique_object(pairs: list[tuple]) -> dict:
    """在 JSON 的每一层检查重复键，防止后一个值悄悄覆盖前一个值。"""
    # 默认 json.loads 会把 {"amount":1,"amount":100} 读成 {"amount":100}。
    # object_pairs_hook 让我们在构造字典前拿到所有键值对，还有机会拒绝歧义。
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key")
        result[key] = value
    return result


def _finite_float(token: str) -> float:
    """拒绝 NaN、Infinity，以及 1e999 这类超出浮点数范围的输入。"""
    value = float(token)
    if not math.isfinite(value):
        raise ValueError("Expected a finite JSON number")
    return value


def parse_response(text: str) -> ParsedResponse:
    """把模型回复分成三类：普通回答、单次调用、格式错误。此函数不执行工具。"""
    # 第一步：只有保留前缀才表明调用意图。普通回答只去掉首尾空白，
    # 此时 tool_call 和 error 都使用 ParsedResponse 定义的默认值 None。
    reply = text.strip()
    if not reply.startswith(_PREFIX):
        return ParsedResponse(text=reply)

    # 第二步：对前缀后的全部内容做一次完整解析。不要按右花括号截取，
    # 也不要统计前缀出现次数，因为参数字符串里可能引用另一条完整调用。
    # 若 JSON 被截断，或者后面又跟了一次调用，loads 都会报错。
    # 此时不能返回第一条调用，更不能猜测缺失的参数并执行。
    try:
        payload = json.loads(
            reply[len(_PREFIX):],
            object_pairs_hook=_unique_object,
            parse_float=_finite_float,
            parse_constant=_finite_float,
        )
    except (ValueError, RecursionError, OverflowError):
        # JSONDecodeError 是 ValueError 的子类。嵌套过深还可能触发递归限制。
        # 把错误交给第 7 题的循环反馈给模型，让它有机会重写一次完整调用。
        return ParsedResponse(text="", error=f"Send exactly one complete {_PREFIX} JSON object.")

    # 第三步：合法的 JSON 也可能是数组、数字，或含有多余字段的对象。
    # 严格限制外层结构；具体工具的业务参数由 registry.validate 再检查。
    if not isinstance(payload, dict) or payload.keys() - {"name", "args", "text"}:
        return ParsedResponse(text="", error="Expected only name, args and optional text.")

    name = payload.get("name")
    args = payload.get("args")
    note = payload.get("text", "")
    if not isinstance(name, str) or not name.strip():
        return ParsedResponse(text="", error="Tool name must be a non-empty string.")
    if not isinstance(args, dict):
        return ParsedResponse(text="", error="Tool args must be a JSON object. Use {} for no arguments.")
    if not isinstance(note, str):
        return ParsedResponse(text="", error="Optional text must be a string.")

    # 第四步：只去掉说明文字的首尾空白。工具名要精确匹配，参数字符串
    # 里的空格或换行也可能有意义（例如要原样保存的笔记），因此不修改它们。
    return ParsedResponse(text=note.strip(), tool_call=ToolCall(name=name, args=args))
