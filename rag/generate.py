"""生成层：把检索结果组装成带引用的答案，答不出就拒答。

这里没有调用任何大模型——这是刻意的。

原因：这套代码要证明的是「无论用哪个模型，引用和责任链都能对齐」。
把模型的输出当成不可控变量，只保证包围它的那层约束，
所以换 Claude 还是 GPT 都是替换一个函数，评测集不变。

三件事在这个文件里落地：
  1. 引用回指  —— 每句话后面跟 [doc#para]，能点回原文
  2. 拒答      —— 证据不够就明说「文档里没有」，不编
  3. 冲突提示  —— 同一问题有多份文档说法不同时，把冲突亮出来而不是选一个
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

from .index import Chunk, Hit, Index, split_docs

REFUSAL = "文档里没有这个信息。"

# 证据阈值：低于这个分数的检索结果，一律视为「没找到」。
# ★ 这个数是测出来的，不是拍的。实测分布（eval/report.py 可复跑）：
#     该拒答的题 4.07 – 5.18   ｜   该回答的题 8.66 – 33.19
#   7.0 落在这条空档正中。改阈值前先重跑评测——
#   报告里三个配置的对比就是用来防「调好一题弄坏一片」的。
DEFAULT_MIN_SCORE = 7.0


@dataclass
class Citation:
    ref: str            # P-01#0
    doc_id: str
    title: str
    quote: str          # 原文片段，一字不改

    def as_dict(self) -> Dict[str, str]:
        return {"ref": self.ref, "doc": self.doc_id,
                "title": self.title, "quote": self.quote}


@dataclass
class Answer:
    text: str
    citations: List[Citation] = field(default_factory=list)
    refused: bool = False
    reason: str = ""
    conflicts: List[str] = field(default_factory=list)

    def as_dict(self) -> Dict[str, object]:
        return {"text": self.text, "refused": self.refused, "reason": self.reason,
                "citations": [c.as_dict() for c in self.citations],
                "conflicts": self.conflicts}



def _bigrams(text: str) -> set:
    chars = re.findall(r"[\u4e00-\u9fff]", text)
    grams = {chars[i] + chars[i + 1] for i in range(len(chars) - 1)}
    grams |= set(re.findall(r"[a-z0-9]{2,}", text.lower()))
    return grams


def _overlaps(question: str, sentence: str, min_common: int = 2) -> bool:
    """问题与答案句是否讲的同一件事。二元组交集 ≥2 即认为相关。

    这个阈值也是量出来的：相关句对普遍 3+ 个共同二元组，
    无关句对通常是 0–1（共享的只有「是什么」「多少」这类虚词）。
    """
    a, b = _bigrams(question), _bigrams(sentence)
    if not a:
        return True
    return len(a & b) >= min_common


# ────────────────────────────────────────────────────────────
# 「抽取式」回答：从证据段里挑出含答案的最短句。
# 相比让模型自由生成，这种做法的好处是——引用的每一句确实来自原文，
# 不会出现「引用对了但话是编的」。
SENT_SPLIT = re.compile(r"(?<=[。；！？])")


def pick_sentence(query: str, chunk: Chunk, q_tokens: Sequence[str]) -> str:
    """从证据段里挑出最可能含答案的句子。

    ★ 这里踩过的坑，全部来自评测失败：

    第一版只按「命中多少查询词」打分，结果「非标定制件的 MOQ 是多少？」
    和「铝型材的 MOQ 是多少？」都答成了「标准件 MOQ 为 1 箱」——
    因为「标准件」那句也含 MOQ，而命中数打平后按顺序取了第一句。

    修正：把查询词按「会不会区分不同句子」加权。
      「MOQ」在每个句子里都有，区分度为零，权重应接近零；
      「铝型材」只在一句里出现，区分度最高。
      这是个 IDF 思想，用在句子级而不是文档级。
    """
    sents = [s.strip() for s in SENT_SPLIT.split(chunk.text) if s.strip()]
    if not sents:
        return chunk.text
    if len(sents) == 1:
        return sents[0]

    # 每个查询词在几句话里出现 → 区分度 = 1 / 出现句数
    df: Dict[str, int] = {}
    for t in q_tokens:
        df[t] = sum(1 for s in sents if t in s.lower())
    weight = {t: (1.0 / df[t] if df[t] else 0.0) for t in q_tokens}

    def score(s: str) -> float:
        low = s.lower()
        return sum(weight[t] for t in q_tokens if t in low)

    scored = [(score(s), i, s) for i, s in enumerate(sents)]
    best = max(scored, key=lambda x: (x[0], -x[1]))
    if best[0] <= 0:
        return chunk.text[:90]

    # ★ 带上紧邻的下一句。
    #   中文里「提议 → 结论」经常是两句：「会上讨论过把 MOQ 降到半箱。」
    #   「结论：暂不调整。」只给第一句，回答会看起来像「是要降」——
    #   这是评测里两道陷阱题暴露出来的，不是设想出来的。
    i = best[1]
    if i + 1 < len(sents) and len(best[2]) < 60:
        return best[2] + sents[i + 1]
    return best[2]


class Answerer:
    def __init__(self, index: Index, min_score: float = DEFAULT_MIN_SCORE) -> None:
        self.index = index
        self.min_score = min_score

    # ---------------------------------------------------------- 主入口
    def answer(self, query: str, k: int = 4, use_expansion: bool = True,
               use_rerank: bool = True) -> Answer:
        hits = self.index.search(query, k=k, use_expansion=use_expansion,
                                 use_rerank=use_rerank)

        # ① 证据不足 → 拒答
        #
        # ★ 这里不能用单一绝对阈值。实测分布是：该拒的 4.07–5.18，
        #   该答的 8.66–33.19，看着像有条空档——但「注塑机有多少台」只有 4.81，
        #   因为「注塑机」「多少台」是常见词，IDF 上不去，分数被稀释。
        #   按 7.0 一刀切会把它误拒。
        #
        #   改成两路：分数够高 → 放行；分数不够但查询词确实落在这段里 → 也放行。
        #   后者才是「有没有证据」的正解：证据是文本，不是分数。
        if not hits:
            return Answer(text=REFUSAL, refused=True, reason="没有任何段落命中")
        head = hits[0]
        coverage = self._coverage(query, head.chunk.text)
        if head.score < self.min_score and coverage < 0.5:
            return Answer(text=REFUSAL, refused=True,
                          reason=f"最高相关度 {head.score:.2f}／覆盖度 {coverage:.0%}，"
                                 f"都没有达到放行线")

        # ★ 中文查词不能按「词」切（没有分词器时切出来的是整串，如「铝型材的」），
        #   原文写的是「铝型材按米计价」，整串比不中。改用二元组，与 _overlaps 同一口径。
        q_tokens = sorted(_bigrams(query))

        # ② 挑主证据：分数最高的那一份
        top = hits[0]
        sent = pick_sentence(query, top.chunk, q_tokens)
        cit = Citation(top.chunk.ref, top.chunk.doc_id, top.chunk.title, sent)

        # ③ 冲突检测：另有文档讲了同一话题但结论不同 → 亮出来
        conflicts = self._detect_conflicts(query, hits[1:4], sent)

        # ④ 答非所问检查
        # ★ 第一版用「整词包含」判断，把「公司有多少员工 → 公司现有员工 86 人」
        #   误判成答非所问（查询词是「多少」，答案里没有「多少」这个词）。
        #   改成字符二元组重叠：语义相关的句子重叠率会明显更高。
        if not _overlaps(query, sent):
            return Answer(text=REFUSAL, refused=True,
                          reason=f"检索到 {top.chunk.ref}，但这句话没有回答这个问题")

        text = f"{sent} [{cit.ref}]"
        if conflicts:
            text += "\n\n注意：语料里对这个问题的说法不一致，见下方冲突项。"
        return Answer(text=text, citations=[cit], conflicts=conflicts)

    # ---------------------------------------------------------- 覆盖度
    @staticmethod
    def _coverage(query: str, text: str) -> float:
        """查询的二元组有多大比例真的出现在这段文本里。

        跟 _overlaps 的区别：_overlaps 是布尔判断（相关/不相关），
        这里给比例，用来在「分数低但证据确实在」时兜住。
        """
        q = _bigrams(query)
        # 去掉纯功能性的二元组（「多少」「是什么」这类），它们哪里都有，会虚高覆盖度
        stop = {"多少", "什么", "怎么", "哪些", "哪几", "多久", "是不", "不是", "可以"}
        q = {g for g in q if g not in stop}
        if not q:
            return 0.0
        t = _bigrams(text)
        return len(q & t) / len(q)

    # ---------------------------------------------------------- 冲突检测
    @staticmethod
    def _detect_conflicts(query: str, others: List[Hit], chosen: str) -> List[str]:
        """两个数字在同一问题上不同，就报冲突。

        这是最容易做错的地方：多数 RAG 会静默选一个分数高的，
        于是「交期 7 天」和「交期 30 天」随机出现，客户觉得系统不稳定。
        正确做法是承认冲突——因为现实里确实有废止版本。
        """
        nums_chosen = set(re.findall(r"\d+", chosen))
        out: List[str] = []
        for h in others:
            sents = [s.strip() for s in SENT_SPLIT.split(h.chunk.text) if s.strip()]
            for s in sents:
                nums = set(re.findall(r"\d+", s))
                if not nums or not nums_chosen:
                    continue
                # 有重叠数字说明讲的是同一类量；有差异数字才可能是冲突
                if nums_chosen & nums and (nums - nums_chosen):
                    out.append(f"{s} [{h.chunk.ref}]")
                    break
        return out


# ────────────────────────────────────────────────────────────
def build(min_score: float = DEFAULT_MIN_SCORE) -> Answerer:
    from .corpus import DOCS
    return Answerer(Index(split_docs(DOCS)), min_score=min_score)
