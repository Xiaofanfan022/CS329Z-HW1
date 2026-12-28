"""第 10 题：把课程沙箱封装成 Cardinal 的 run_terminal 工具。

所有模型生成的命令都必须经过 ``cs329z_hw1.sandbox.run_terminal``，本模块严禁
直接调用 ``subprocess``。对超大输出采用“保留头尾预览 + 完整落盘工作区文件”的
观测策略：既保证单次结果和后续模型调用都满足 ``config.context_budget``，又允许
模型在后续回合用 ``sed``/``grep``/``python3`` 精确回查任意行（例如追问某一行）。
"""

from __future__ import annotations

from pathlib import Path
from threading import Lock

from cs329z_hw1.tokens import CHARS_PER_TOKEN
from cs329z_hw1.types import AgentConfig

# 单条终端工具结果的目标上限（单位：课程 token）。
# 在 context_budget=6000 且尚未实现第 11 题压缩时，即使连续两条命令都打印 600KB，
# 两条结果合计最多约 3000 token，加上约 1100 token 的系统提示词仍有充足余量。
MAX_RESULT_TOKENS = 1500
MIN_RESULT_TOKENS = 64

# 失败时 ToolRegistry.execute 会给异常文本加上 "run_terminal failed: " 前缀，
# 计算字符上限时预留该前缀长度，避免最终 tool_result.content 多出几个 token。
_REGISTRY_ERROR_PREFIX_LEN = len("run_terminal failed: ")

# 落盘大输出的子目录名。以点开头避免干扰普通 ls，相对路径还能在评测更换临时
# 工作区时保持文本一致，避免破坏课程 LM 缓存。
_SPILL_DIR_NAME = ".terminal_outputs"


class TerminalCommandError(RuntimeError):
    """非零退出、超时或沙箱拒绝时抛出，由第 5 题注册表统一转为 tool_error。"""


def _snap_head(text: str, limit: int) -> str:
    """截取开头最多 limit 字符，若后半段存在换行符则回退到完整行边界。"""
    if limit <= 0:
        return ""
    head = text[:limit]
    cut = head.rfind("\n")
    # 仅当换行符位于后半段时才回退，避免超长单行导致头部预览被裁得过短。
    if cut >= limit // 2:
        return head[:cut]
    return head


def _snap_tail(text: str, limit: int) -> str:
    """截取结尾最多 limit 字符，若前半段存在换行符则前移到完整行边界。"""
    if limit <= 0:
        return ""
    tail = text[-limit:]
    cut = tail.find("\n")
    if 0 <= cut <= limit // 2:
        return tail[cut + 1 :]
    return tail


class TerminalRunner:
    """按会话保存工作区、超时、上下文预算与落盘编号，不跨会话共享状态。"""

    def __init__(self, config: AgentConfig) -> None:
        # 初始化阶段绝不创建工作区或触碰邮件档案，满足第 8 题延迟加载要求。
        self._config = config
        self._cmd_seq = 0
        self._lock = Lock()

    def _result_char_limit(self) -> int:
        """按当前会话的 context_budget 计算单条终端结果允许的最大字符数。"""
        # 取预算的四分之一并与固定上限取较小值，兼顾 6000 / 16000 / 4000 等配置。
        token_cap = min(MAX_RESULT_TOKENS, max(MIN_RESULT_TOKENS, self._config.context_budget // 4))
        return max(64, token_cap * CHARS_PER_TOKEN - _REGISTRY_ERROR_PREFIX_LEN)

    def _workspace_dir(self) -> Path:
        """解析本次命令实际运行的工作区目录（仅在落盘大输出时调用）。"""
        if self._config.workspace is not None:
            return Path(self._config.workspace).resolve()
        from cs329z_hw1 import sandbox

        return sandbox.default_workspace()

    def _spill_stream(self, seq: int, stream_name: str, text: str) -> str | None:
        """把超长输出完整写入工作区隐藏目录，并返回给模型使用的相对路径。"""
        rel_path = f"{_SPILL_DIR_NAME}/cmd_{seq:03d}_{stream_name}.txt"
        try:
            target = self._workspace_dir() / _SPILL_DIR_NAME / f"cmd_{seq:03d}_{stream_name}.txt"
            target.parent.mkdir(parents=True, exist_ok=True)
            # 统一使用 UTF-8 和 LF 换行，方便沙箱内的 sed/grep/wc/python3 读取。
            target.write_text(text, encoding="utf-8", newline="\n")
            return rel_path
        except OSError:
            # 极端情况下工作区不可写，降级为纯头尾截断，不中断主循环。
            return None

    def _format_stream(self, seq: int, stream_name: str, text: str, char_budget: int) -> str:
        """短输出原样返回；超长输出落盘并展示总行数、总字符数与头尾预览。"""
        if len(text) <= char_budget:
            return text

        total_chars = len(text)
        total_lines = len(text.splitlines())
        rel_path = self._spill_stream(seq, stream_name, text)
        if rel_path is not None:
            location = f"full {stream_name} saved to {rel_path}; inspect with sed/head/tail/grep/python3"
        else:
            location = f"full {stream_name} could not be saved to workspace"

        # 先构造占位模板计算省略说明长度，再把剩余字符按 6:4 分给头尾。
        def _notice(omitted: int) -> str:
            return (
                f"\n... [{stream_name} truncated: {omitted} chars omitted; "
                f"total {total_lines} lines, {total_chars} chars; {location}] ...\n"
            )

        base_notice = _notice(total_chars)
        preview_budget = char_budget - len(base_notice)
        if preview_budget <= 0:
            return base_notice[:char_budget]

        head_limit = int(preview_budget * 0.6)
        tail_limit = preview_budget - head_limit
        head = _snap_head(text, head_limit)
        tail = _snap_tail(text, tail_limit)
        omitted = max(0, total_chars - len(head) - len(tail))
        notice = _notice(omitted)

        # 再次确认总长度不超过该流预算，防止数字位数变化造成微量超界。
        combined = f"{head}{notice}{tail}"
        if len(combined) > char_budget:
            overflow = len(combined) - char_budget
            head = head[: max(0, len(head) - overflow)]
            omitted = max(0, total_chars - len(head) - len(tail))
            combined = f"{head}{_notice(omitted)}{tail}"
        return combined[:char_budget]

    def _format_streams(self, seq: int, stdout: str, stderr: str, body_budget: int) -> list[str]:
        """按两个流的实际大小分配预算，避免一个空流或短流浪费另一个流的空间。"""
        if not stdout and not stderr:
            return ["Stdout: (empty)"]

        if stdout and not stderr:
            label = "Stdout:\n"
            shown = self._format_stream(seq, "stdout", stdout, max(0, body_budget - len(label)))
            return [f"{label}{shown}"]

        if stderr and not stdout:
            label = "Stderr:\n"
            shown = self._format_stream(seq, "stderr", stderr, max(0, body_budget - len(label)))
            return [f"{label}{shown}"]

        # stdout 和 stderr 同时非空：短的一方先拿实际长度，剩余空间全给长的一方；
        # 若两者都超长，按 7:3 分配，保证既能看到部分输出也能看到错误信息。
        labels_len = len("Stdout:\n") + len("\nStderr:\n")
        avail = max(0, body_budget - labels_len)
        out_share = int(avail * 0.7)
        err_share = avail - out_share

        if len(stdout) <= out_share:
            err_budget = avail - len(stdout)
            out_budget = len(stdout)
        elif len(stderr) <= err_share:
            out_budget = avail - len(stderr)
            err_budget = len(stderr)
        else:
            out_budget = out_share
            err_budget = err_share

        out_shown = self._format_stream(seq, "stdout", stdout, out_budget)
        err_shown = self._format_stream(seq, "stderr", stderr, err_budget)
        return [f"Stdout:\n{out_shown}", f"Stderr:\n{err_shown}"]

    def run(self, cmd: str) -> str:
        """在沙箱中执行一条命令。仅退出码为 0 时正常返回，其余情况抛错转为 tool_error。"""
        with self._lock:
            self._cmd_seq += 1
            seq = self._cmd_seq

        # 严格传递会话配置的 workspace 与 terminal_timeout，不绕过沙箱。
        # 延迟导入 sandbox，避免仅导入 adapters 时就扫描本机 Git/bash 路径。
        from cs329z_hw1 import sandbox

        result = sandbox.run_terminal(
            cmd,
            workspace=self._config.workspace,
            timeout=self._config.terminal_timeout,
        )
        max_chars = self._result_char_limit()

        # 情况 1：白名单检查拒绝或本机缺少 bash，命令未启动。
        if result.rejected:
            reason = result.reason.strip() or "Command rejected by sandbox."
            text = f"Status: rejected\nExit code: none\nReason: {reason}"
            raise TerminalCommandError(text[:max_chars])

        # 情况 2：超时被沙箱强杀。保留超时原因以及超时前已产生的部分输出。
        if result.timed_out:
            reason = (
                result.reason.strip()
                or f"Timed out after {self._config.terminal_timeout:g} seconds; the command was killed."
            )
            header = f"Status: timed_out\nExit code: none\nReason: {reason}"
            body_budget = max(0, max_chars - len(header) - 1)
            parts = [header]
            if result.stdout or result.stderr:
                parts.extend(self._format_streams(seq, result.stdout, result.stderr, body_budget))
            raise TerminalCommandError("\n".join(parts)[:max_chars])

        # 情况 3：命令正常结束（退出码为 0）或异常退出（非零退出码）。
        # 无论退出码是否为 0，都显式输出 Exit code，满足测试可见性要求。
        header = f"Exit code: {result.exit_code}"
        body_budget = max(0, max_chars - len(header) - 1)
        parts = [header, *self._format_streams(seq, result.stdout, result.stderr, body_budget)]
        text = "\n".join(parts)[:max_chars]

        if result.exit_code == 0:
            return text
        raise TerminalCommandError(text)
