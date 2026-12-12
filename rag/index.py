"""检索层：切分、索引、召回、重排。

零依赖，所以没有向量库——用 BM25 + 同义扩展 + 规则重排。
这个选择要说清楚：**它不是为了性能，是为了让评测可复现**。
真跑生产时换 pgvector，接口不变，评测集也不变。

反过来讲，如果你连 BM25 的基线都跑不出数，换向量库只是把不可测换了层皮。
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Sequence, Tuple

from .corpus import DOCS

# ────────────────────────────────────────────────────────────
# 切分
# 中文没有空格，按标点切是唯一稳的办法。
# 每段带「文档 id + 段号」，这决定了引用能不能指回原文。
SENT_SPLIT = re.compile(r"(?<=[。；！？])")


@dataclass
class Chunk:
    doc_id: str
    title: str
    idx: int          # 段内序号，即「第几段」
    text: str

    @property
    def ref(self) -> str:
        return f"{self.doc_id}#{self.idx}"


def split_docs(docs: Sequence[Dict[str, str]] = DOCS,
               max_chars: int = 120) -> List[Chunk]:
    """按句切，再合并到不超过 max_chars。

    ★ 不做等长滑窗。等长切分会把「件号是 FB-M0620-SS304」切成两半，
      引用就指不回去，而那正是客户最在意的能力。
    """
    out: List[Chunk] = []
    for d in docs:
        sents = [s for s in SENT_SPLIT.split(d["body"]) if s.strip()]
        buf, n = "", 0
        for s in sents:
            if buf and len(buf) + len(s) > max_chars:
                out.append(Chunk(d["id"], d["title"], n, buf.strip()))
                n += 1
                buf = ""
            buf += s
        if buf.strip():
            out.append(Chunk(d["id"], d["title"], n, buf.strip()))
    return out


# ────────────────────────────────────────────────────────────
# 分词
# 中文用二元组（bigram），英文按词。够用，且完全可解释。
def tokenize(text: str) -> List[str]:
    text = text.lower()
    toks: List[str] = []
    for word in re.findall(r"[a-z0-9][a-z0-9\-\.]*", text):
        toks.append(word)
    chars = re.findall(r"[\u4e00-\u9fff]", text)
    for i in range(len(chars) - 1):
        toks.append(chars[i] + chars[i + 1])
    if len(chars) == 1:
        toks.append(chars[0])
    return toks


# ────────────────────────────────────────────────────────────
# 同义扩展。★ 这是「改动前 vs 改动后」对比的核心变量之一。
# 生产里这份表来自真实查询日志，这里手写一小份示意。
SYNONYMS: Dict[str, List[str]] = {
    "发货": ["交期", "交货", "多久"],
    "交期": ["发货", "交货"],
    "起订": ["moq", "最小起订量"],
    "moq": ["起订", "最小起订量"],
    "件号": ["料号", "编号"],
    "人数": ["员工", "多少人"],
    "多少": ["数量"],
}


def expand(tokens: Iterable[str]) -> List[str]:
    out: List[str] = []
    for t in tokens:
        out.append(t)
        for k, vs in SYNONYMS.items():
            if k in t or t in k:
                out.extend(tokenize(" ".join(vs)))
    return out


# ────────────────────────────────────────────────────────────
@dataclass
class Hit:
    chunk: Chunk
    score: float


class Index:
    def __init__(self, chunks: List[Chunk]) -> None:
        self.chunks = chunks
        self._tf: List[Dict[str, int]] = []
        self._len: List[int] = []
        self._df: Dict[str, int] = {}
        for c in chunks:
            toks = expand(tokenize(c.title + "。" + c.text))
            tf: Dict[str, int] = {}
            for t in toks:
                tf[t] = tf.get(t, 0) + 1
            self._tf.append(tf)
            self._len.append(max(1, len(toks)))
            for t in tf:
                self._df[t] = self._df.get(t, 0) + 1
        self._avg_len = sum(self._len) / max(1, len(self._len))
        self._n = len(chunks)

    # ---------------------------------------------------------- BM25
    def search(self, query: str, k: int = 5,
               use_expansion: bool = True, use_rerank: bool = True) -> List[Hit]:
        q_tokens = tokenize(query)
        if use_expansion:
            q_tokens = expand(q_tokens)
        q_tokens = list(dict.fromkeys(q_tokens))

        k1, b = 1.5, 0.75
        scored: List[Hit] = []
        for i, c in enumerate(self.chunks):
            tf = self._tf[i]
            s = 0.0
            for t in q_tokens:
                f = tf.get(t, 0)
                if not f:
                    continue
                idf = math.log(1 + (self._n - self._df.get(t, 0) + 0.5) / (self._df.get(t, 0) + 0.5))
                denom = f + k1 * (1 - b + b * self._len[i] / self._avg_len)
                s += idf * (f * (k1 + 1)) / denom
            if s > 0:
                scored.append(Hit(c, s))

        scored.sort(key=lambda h: h.score, reverse=True)
        top = scored[:k]
        if use_rerank:
            top = self._rerank(query, top)
        return top

    # ---------------------------------------------------------- 重排
    @staticmethod
    def _rerank(query: str, hits: List[Hit]) -> List[Hit]:
        """三条朴素但有效的规则。每一条都对应一个实际失败。

        ★ 这里的每条规则都来自 eval 里看过的错例，不是拍脑袋加的。
          加完要重跑评测看有没有把别的题搞坏——这就是回归测试的意义。
        """
        q = query.lower()

        def bonus(h: Hit) -> float:
            b = 0.0
            # 1) 标题命中：问题里出现文档标题的词，通常就是那份文档
            for w in re.findall(r"[\u4e00-\u9fff]{2,}", h.chunk.title):
                if w in q:
                    b += 1.5
            # 2) 废止/未定稿/计划的文档降权——它们在语料里长得像答案但不是
            for bad in ("废止", "未定稿", "讨论记录", "尚未实施", "计划在"):
                if bad in h.chunk.text:
                    b -= 2.0
            # 3) 含具体数字或编号的段落，比泛泛而谈的段落更可能是答案
            if re.search(r"[A-Z]{2,}-[A-Z0-9\-]+|\d+", h.chunk.text):
                b += 0.4
            return b

        rescored = [Hit(h.chunk, h.score + bonus(h)) for h in hits]
        rescored.sort(key=lambda h: h.score, reverse=True)
        return rescored
