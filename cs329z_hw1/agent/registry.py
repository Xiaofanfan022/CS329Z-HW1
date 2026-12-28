"""第 5 题：管理 Agent 可以使用的工具，并统一验证参数、执行函数和返回结果。

以 add 工具为例：
    registry.validate("add", {"a": 2, "b": 3})  # 返回 None，尚未做加法
    registry.execute("add", {"a": 2, "b": 3})   # 返回 ToolResult(status="ok", content="5")
"""

from copy import deepcopy

from jsonschema import Draft202012Validator, ValidationError

from cs329z_hw1.types import ToolResult, ToolSpec


class ToolRegistry:
    """一个会话可以拥有自己的工具集合。只有已注册的工具才能被调用。"""

    def __init__(self, tools: list[ToolSpec]) -> None:
        # 用工具名作键，调用时可直接查找。Python 字典保留插入顺序，
        # 所以之后遍历 values() 就能按注册顺序向模型介绍工具。
        self._tools: dict[str, ToolSpec] = {}
        self._validators: dict[str, Draft202012Validator] = {}

        for tool in tools:
            # 同名工具会让一个名字指向两个不同的实现。在创建注册表时尽早
            # 提示开发者修正配置，避免后注册的函数悄悄覆盖前一个函数。
            if tool.name in self._tools:
                raise ValueError(f"Duplicate tool name: {tool.name!r}")

            self._tools[tool.name] = tool
            # parameters 描述允许传入哪些参数。每个工具只创建一次验证器，
            # 后续多次调用可以复用它，无需为每种工具手写一套 if 判断。
            self._validators[tool.name] = Draft202012Validator(tool.parameters)

    def schemas(self) -> list[dict]:
        """返回模型选工具时需要的三个字段，供第 6 题渲染到系统提示词中。"""
        schemas = []
        for tool in self._tools.values():
            # fn 是实际执行的 Python 函数，read_only 留给交互层判断是否要审批。
            # parameters 可能嵌套多层字典，深拷贝避免调用方修改返回值时影响验证规则。
            schemas.append({
                "name": tool.name,
                "description": tool.description,
                "parameters": deepcopy(tool.parameters),
            })
        return schemas

    def validate(self, name: str, args: dict) -> ToolResult | None:
        """只检查调用是否合法。通过时返回 None，失败时返回具体的错误结果。"""
        # 名称必须完全一致。例如注册了 echo，Echo 和 "echo " 都不匹配。
        if not isinstance(name, str) or name not in self._tools:
            return ToolResult(status="unknown_tool", content=f"Unknown tool: {name!r}")

        # fn(**args) 需要字符串键的映射。先检查外层结构，再验证各字段。
        if not isinstance(args, dict) or not all(isinstance(key, str) for key in args):
            return ToolResult(status="invalid_args", content="Expected an object with string keys.")

        try:
            # 例如 add 要求 a、b 都是数字。缺少 b、传入字符串 "2" 或提供
            # 不允许的额外字段时，验证器会指出具体错误，模型可以据此修正调用。
            self._validators[name].validate(args)
        except ValidationError as exc:
            return ToolResult(status="invalid_args", content=f"Invalid arguments for {name}: {exc.message}")
        except Exception as exc:
            # 验证器自身也可能失败，例如解析不到 Schema 引用。验证未完成时
            # 仍然禁止执行工具，并将错误交给上层循环处理。
            return ToolResult(status="invalid_args", content=f"Cannot validate {name}: {exc}")

        # 到这里还没有调用 fn。第 13 题可以在验证通过后、实际执行前询问用户。
        return None

    def execute(self, name: str, args: dict) -> ToolResult:
        """先验证，再执行一次工具。将成功结果和工具异常都封装为 ToolResult。"""
        # 即使调用方跳过了单独的 validate()，直接调用 execute() 也必须验证。
        error = self.validate(name, args)
        if error is not None:
            return error

        tool = self._tools[name]
        try:
            # ** 将字典展开为关键字参数。若 fn 是 add，args 是 {"a": 2, "b": 3}，
            # 下面这行就相当于 add(a=2, b=3)。只调用一次，避免重复写入等副作用。
            value = tool.fn(**args)
            # 工具可能返回数字、列表甚至 None，按作业约定统一转成字符串。
            return ToolResult(status="ok", content=str(value))
        except Exception as exc:
            # 参数合法也可能执行失败。保留异常信息，方便模型选择下一步。
            # 不自动重试，因为工具可能已经完成部分写入。
            return ToolResult(status="tool_error", content=f"{name} failed: {exc}")
