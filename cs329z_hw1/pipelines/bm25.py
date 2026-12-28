"""第 3 题：用倒排索引实现 BM25 检索。

建索引时从文档出发，记录每个词出现在哪些文档中。查询时反过来，
从查询词直接找到相关文档。可以用下面的小例子观察索引的结构：

>>> index = build_index(["apple banana apple", "banana", ""])
>>> index.postings["apple"]
[(0, 2)]
>>> index.postings["banana"]
[(0, 1), (1, 1)]
>>> index.doc_lengths
[3, 1, 0]
>>> [doc_id for doc_id, score in search(index, "banana", k=2)]
[1, 0]

两篇文档中 banana 都只出现一次，较短的文档 1 得分更高。
"""

from collections import Counter
from dataclasses import dataclass
from heapq import nsmallest
from math import log1p

from cs329z_hw1.tokenizer import tokenize

# 讲义指定的两个参数。K1 控制词频增加时得分趋于饱和的速度，
# B 控制文档长度的影响程度。若 B 为 0，相同词频的长短文档得分相同。
K1 = 1.5
B = 0.75


@dataclass
class BM25Index:
    """检索所需的统计量。文档 ID 就是输入列表中的下标。"""

    # 词项 -> 倒排表。每个表项是 (文档 ID, 该词在这篇文档中的出现次数)。
    postings: dict[str, list[tuple[int, int]]]
    # doc_lengths[doc_id] 表示文档分词后的总词数，重复词也要计入。
    doc_lengths: list[int]
    avgdl: float  # 全部文档的平均长度，包含长度为 0 的文档


def build_index(docs: list[str]) -> BM25Index:
    """遍历一次语料，建立倒排表，并统计每篇文档的长度。"""
    postings: dict[str, list[tuple[int, int]]] = {}
    doc_lengths: list[int] = []

    for doc_id, text in enumerate(docs):
        tokens = tokenize(text)
        # 空文档也保留一个长度为 0 的位置，后续文档的 ID 才不会错位。
        doc_lengths.append(len(tokens))

        # 先在当前文档内统计词频 tf。例如 "apple banana apple" 得到
        # {"apple": 2, "banana": 1}，所以 apple 只向倒排表写入一条记录。
        for term, tf in Counter(tokens).items():
            if term not in postings:
                postings[term] = []
            postings[term].append((doc_id, tf))

    avgdl = sum(doc_lengths) / len(doc_lengths) if doc_lengths else 0.0
    return BM25Index(postings, doc_lengths, avgdl)


def search(index: BM25Index, query: str, k: int) -> list[tuple[int, float]]:
    """返回得分最高的至多 k 个 (文档 ID, BM25 分数)，只考虑命中的文档。"""
    if k <= 0 or index.avgdl == 0:
        # 语料为空或全部文档都没有词项时，没有可匹配的内容。
        return []

    num_docs = len(index.doc_lengths)  # IDF公式中的N
    scores: dict[int, float] = {}

    # 文档里的重复词影响 tf，查询里的重复词则只计分一次。
    # dict.fromkeys 去重并保留首次出现顺序，使浮点数累加顺序固定。
    for term in dict.fromkeys(tokenize(query)):
        postings = index.postings.get(term)
        if not postings:
            continue

        # 一篇文档在该词的倒排表中最多出现一次，因此表长就是文档频率 df。
        # df 越小，词越稀有，权重越高。log1p(x) 计算 ln(1 + x)，
        # 对应讲义采用的 Lucene IDF，即使所有文档都含有该词，权重仍为正。
        df = len(postings)   # IDF公式中的n_t
        idf = log1p((num_docs - df + 0.5) / (df + 0.5))

        # 只遍历含有当前词的文档。即便语料有 20 万篇，若该词只出现
        # 在 3 篇文档中，这个循环也只执行 3 次。
        for doc_id, tf in postings:
            # 文档越长，分母中的长度惩罚越大。长度等于平均值时，该项为 K1。
            length_ratio = index.doc_lengths[doc_id] / index.avgdl
            length_penalty = K1 * (1 - B + B * length_ratio)

            # tf 同时出现在分子和分母中，所以词频增加带来的收益逐渐减小。
            # 同一篇文档若命中多个查询词，把各词的贡献累加起来。
            contribution = idf * tf * (K1 + 1) / (tf + length_penalty)
            scores[doc_id] = scores.get(doc_id, 0.0) + contribution

    # nsmallest 按排序键从小到大选取前 k 项。分数取负号让高分排在前面，
    # 同分时按原始文档 ID 升序排列。没有匹配时 scores 为空，返回 []。
    return nsmallest(k, scores.items(), key=lambda pair: (-pair[1], pair[0]))
