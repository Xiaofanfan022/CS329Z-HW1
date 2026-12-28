"""P9：把原文切成可检索的短片段，同时保留按行读取的完整文档。"""

from dataclasses import dataclass
from threading import Lock

from cs329z_hw1 import data
from cs329z_hw1.pipelines import bm25
from cs329z_hw1.tokens import CHARS_PER_TOKEN, count_tokens
from cs329z_hw1.types import DocWindow, SearchResult


@dataclass
class DocIndex:
    # BM25 的整数下标指向 passages 中的同一个位置。每条记录保存文档 ID、
    # 原标题、起始行号和原文片段，模型可据此继续阅读。
    passages: list[dict]
    ranking: bm25.BM25Index
    lines: dict[str, list[str]]


def build_index(docs: list[dict]) -> DocIndex:
    """一次建好段落索引和原文行表。传入什么文档就索引什么，不依赖固定文件名。"""
    passages = []
    lines_by_id = {}
    for doc in docs:
        lines = doc["text"].splitlines()
        lines_by_id[doc["doc_id"]] = lines
        start = 0
        while start < len(lines):
            # 优先拼接完整行，让同一段的标题、条件和结论尽量出现在一起。
            # end 是 Python 切片的右开边界，下一块从这里开始，不漏行。
            end = start + 1
            while end < len(lines) and count_tokens("\n".join(lines[start:end + 1])) <= 150:
                end += 1
            text = "\n".join(lines[start:end])
            # 最后一小段可能只有标题或几个词，向前借用相邻原文补足上下文。
            first = start
            while first > 0 and len(text.split()) < 6:
                expanded = "\n".join(lines[first - 1:end])
                if count_tokens(expanded) > 150:
                    break
                first -= 1
                text = expanded
            # 课程语料的最长行能放进一个片段。对其他语料的超长单行，
            # 使用带重叠的滑窗，降低关键词恰好在片段边界被切开的概率。
            width = 150 * CHARS_PER_TOKEN
            offset = 0
            while offset < len(text):
                snippet = text[offset:offset + width].strip()
                if snippet:
                    passages.append(dict(doc_id=doc["doc_id"], title=doc["title"],
                                         start_line=first + 1, snippet=snippet))
                if offset + width >= len(text):
                    break
                offset += width - 80
            start = end

    # 只索引实际返回的片段，避免某个词只出现在标题时，正文无关的块也命中。
    ranking = bm25.build_index([row["snippet"] for row in passages])
    return DocIndex(passages, ranking, lines_by_id)


def search(index: DocIndex, query: str, k: int = 5) -> list[SearchResult]:
    """先按相关性选不同来源，再用同篇文档的其他片段填补剩余位置。"""
    if k <= 0:
        return []
    # 同一政策可能有原版和后续修订，避免长手册独占全部位置。
    # P3 对同分结果按下标排序，因此相同输入会得到稳定的顺序。
    hits = bm25.search(index.ranking, query, len(index.passages))
    seen = set()
    primary, extra = [], []
    for position, _score in hits:
        row = index.passages[position]
        if row["doc_id"] in seen:
            extra.append(row)
        else:
            seen.add(row["doc_id"])
            primary.append(row)
        if len(primary) == k:
            break
    # 给调用方一份新字典，不能让它修改共享的索引记录。
    return [row.copy() for row in (primary + extra)[:k]]


def read(index: DocIndex, doc_id: str, start_line: int = 1) -> DocWindow:
    """从指定行起读取连续原文。对外行号从 1 开始，首尾行均包含在窗口中。"""
    lines = index.lines[doc_id]  # 未知 ID 抛出 KeyError，属于作业要求的 LookupError。
    if not 1 <= start_line <= len(lines):
        raise ValueError(f"start_line must be between 1 and {len(lines)}")

    # 目标约 700 token，给后续查询留空间。首行若更长，允许它独占
    # 一个窗口，但不能突破 1500 token 的硬上限，也不能把行切成两半。
    begin = start_line - 1
    end = begin
    size = 0
    while end < len(lines):
        # 每两行之间还要计一个换行符。先比较字符总数，避免逐行向上取整。
        new_size = size + len(lines[end]) + (1 if end > begin else 0)
        limit = 1500 if end == begin else 700
        if new_size > limit * CHARS_PER_TOKEN:
            break
        size = new_size
        end += 1
    if end == begin:
        raise ValueError("A single line exceeds the 1500-token window.")
    # 例如读第 3 至 5 行，切片为 lines[2:5]，右开下标 5 正好是结束行号。
    return DocWindow(doc_id=doc_id, start_line=start_line, end_line=end,
                     total_lines=len(lines), text="\n".join(lines[begin:end]))


_shared: DocIndex | None = None
_lock = Lock()


def shared_index() -> DocIndex:
    """工具第一次被调用时才读文件。并发会话只共享只读索引，不共享剩余预算。"""
    global _shared
    with _lock:
        if _shared is None:
            _shared = build_index(data.load_docs())
        return _shared
