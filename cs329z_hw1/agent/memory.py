"""P12：用本地 JSON 文件保存用户事实，让不同会话按需检索。

每次会话有独立的 MemoryStore 对象。相同目录的对象通过同一个文件共享事实，
不会共享聊天记录、模型或上下文窗口。没有调用记忆工具时，不会读写磁盘。
"""

import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock

from cs329z_hw1.pipelines import bm25


# 锁里没有任何用户数据。它让同一进程中的多个会话轮流访问文件，避免两个
# remember 同时读到旧列表、各自添加一条后，后写入的人把先前的修改覆盖掉。
_FILE_LOCK = Lock()
_MAX_RESULTS = 5


class MemoryStore:
    """把记忆工具绑定到本次会话指定的目录，文件中最新的事实排在最前面。"""

    def __init__(self, memory_dir: Path | None) -> None:
        # 文件名由程序固定。模型只能传入事实或查询文本，不能选择文件路径。
        # 默认 Cardinal 工具集即使没有配置目录也要注册两个工具（P8）。
        self._path = Path(memory_dir) / "memory.json" if memory_dir is not None else None

    def _file(self) -> Path:
        """两个工具都先检查路径。未启用时不能偷偷改用共享的默认目录。"""
        if self._path is None:
            raise RuntimeError("Persistent memory is disabled for this session.")
        if self._path.is_symlink():
            raise ValueError("The memory file must not be a symbolic link.")
        return self._path

    @staticmethod
    def _read(path: Path) -> list[str]:
        """在持锁时读取最新快照。只有文件还不存在时，才把它当作空列表。"""
        try:
            text = path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return []

        # 不要把损坏的文件当作空记忆，否则下一次写入会把旧内容全部覆盖。
        # 解析或校验失败时让 P5 的 ToolRegistry 将异常包装为 tool_error。
        facts = json.loads(text)
        if not isinstance(facts, list) or not all(isinstance(fact, str) for fact in facts):
            raise ValueError("Expected a JSON list of saved facts.")
        return facts

    def remember(self, fact: str) -> str:
        """先读旧事实，再将新事实放在开头，最后一次性替换磁盘上的文件。"""
        fact = fact.strip()
        if not fact:
            raise ValueError("Please provide a non-empty fact.")

        with _FILE_LOCK:
            path = self._file()
            facts = self._read(path)
            # 完全相同的事实只留一份。不同编号或不同日期可能有意义，不能
            # 仅因描述相似就删除旧事实。重存一条旧事实会把它移到最前面。
            if fact in facts:
                facts.remove(fact)
            facts.insert(0, fact)

            path.parent.mkdir(parents=True, exist_ok=True)
            # 临时文件也必须在 memory_dir 内。先写完并关闭，再用 replace
            # 替换正式文件，避免写入中断导致原来的 JSON 只剩一半。
            temp = NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
            temp_path = Path(temp.name)
            try:
                with temp as output:
                    json.dump(facts, output, ensure_ascii=False, indent=2)
                temp_path.replace(path)
            finally:
                # 替换成功后原临时路径已经消失。写入或替换失败时清理残留。
                temp_path.unlink(missing_ok=True)
        return "Fact saved for future sessions."

    def recall(self, query: str) -> str:
        """按需取出相关事实。返回的文本经 P7 工具反馈进入下一轮模型输入。"""
        with _FILE_LOCK:
            facts = self._read(self._file())

        # 文件尚未创建或没有命中都属于正常结果。直接返回非空字符串，
        # 注册表会把它封装成 status='ok'，模型可以换关键词或向用户澄清。
        if not facts:
            return "No facts have been saved yet."

        query = query.strip().casefold()
        if not query:
            matches = facts[:_MAX_RESULTS]
        else:
            # 先找完整短语，中文也可以直接做子串匹配。再用 P3 的 BM25
            # 补充英文关键词命中，例如查询中多了疑问词时，仍能找到事实。
            # 记忆量通常很小，按需重建索引就能看到其他会话刚刚写入的内容。
            exact = [i for i, fact in enumerate(facts) if query in fact.casefold()]
            hits = bm25.search(bm25.build_index(facts), query, _MAX_RESULTS)
            # BM25 的 ID 就是 facts 的下标。按插入顺序去重，完整短语优先，
            # 其余按 BM25 分数排列，同分时下标越小（事实越新）越靠前。
            indices = dict.fromkeys(exact + [i for i, _score in hits])
            matches = [facts[i] for i in list(indices)[:_MAX_RESULTS]]

        if not matches:
            return "No matching facts. Try shorter keywords or an empty query for recent facts."
        # 使用 JSON 保留引号、换行、中文和编号原文，不让辅助模型改写事实。
        return json.dumps(matches, ensure_ascii=False)
