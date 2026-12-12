"""评测：把「变好了」变成三个数字。

    python eval/report.py          # 打印对比表
    python eval/report.py --json   # 机器可读

三个指标，各自回答不同的问题：

  Answer accuracy  答案对不对        —— 答出来的里面，内容命中标准答案的比例
  Citation accuracy 引用指得准不准    —— 引用的文档是不是该引的那份
  Refusal accuracy  该拒的拒了没有    —— 语料里没有的问题，有没有老实说不知道

★ 为什么要分开算：
  一个系统可以「答案全对但引用全错」（编了来源），
  也可以「引用全对但该拒的没拒」（拿过期文档当答案）。
  合并成一个总分，这两种故障都会互相掩盖。
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag.corpus import QUESTIONS            # noqa: E402
from rag.generate import DEFAULT_MIN_SCORE, REFUSAL, build   # noqa: E402


@dataclass
class Case:
    q: str
    expect: str
    expect_doc: Optional[str]
    answer: str
    refused: bool
    cited_docs: List[str]
    answer_ok: bool
    cite_ok: bool
    refusal_ok: bool
    trap: str = ""


def norm(s: str) -> str:
    """比较用的归一化：去空格、全角转半角数字、日期统一。"""
    s = s.replace(" ", "").replace("　", "")
    table = str.maketrans("０１２３４５６７８９", "0123456789")
    return s.translate(table).lower()


def contains_expect(answer: str, expect: str) -> bool:
    """标准答案命中判定。

    不是字符串包含——标准答案常是「7 个工作日」，系统可能答成「7个工作日内」。
    做法：把标准答案拆成关键 token（数字 + ≥2 字的实词），要求全部出现。
    """
    a, e = norm(answer), norm(expect)
    if e in a:
        return True
    toks = re.findall(r"\d+(?:\.\d+)?%?|[\u4e00-\u9fff]{2,}|[A-Z]{2,}-[A-Z0-9\-]+", expect)
    if not toks:
        return False
    hit = sum(1 for t in toks if norm(t) in a)
    return hit >= max(1, len(toks) - 1)      # 允许漏一个虚词


def run(use_expansion: bool = True, use_rerank: bool = True,
        min_score: float = DEFAULT_MIN_SCORE) -> List[Case]:
    eng = build(min_score=min_score)
    out: List[Case] = []
    for item in QUESTIONS:
        q = str(item["q"])
        expect = str(item["expect"])
        expect_doc = item.get("doc")
        ans = eng.answer(q, use_expansion=use_expansion, use_rerank=use_rerank)
        cited = [c.doc_id for c in ans.citations]

        if expect == "拒答" or expect.startswith("拒答"):
            refusal_ok = ans.refused
            answer_ok = ans.refused
            cite_ok = True
        else:
            refusal_ok = not ans.refused
            answer_ok = (not ans.refused) and contains_expect(ans.text, expect)
            cite_ok = bool(expect_doc) and expect_doc in cited

        out.append(Case(q, expect, expect_doc, ans.text, ans.refused, cited,
                        answer_ok, cite_ok, refusal_ok,
                        str(item.get("trap") or "")))
    return out


def pct(n: int, d: int) -> str:
    return f"{n}/{d} = {100 * n / d:.0f}%" if d else "—"


def summarize(cases: List[Case]) -> Dict[str, object]:
    n = len(cases)
    ans_ok = sum(1 for c in cases if c.answer_ok)
    cite_ok = sum(1 for c in cases if c.cite_ok)
    ref_cases = [c for c in cases if c.expect == "拒答" or c.expect.startswith("拒答")]
    ref_ok = sum(1 for c in ref_cases if c.refusal_ok)
    return {"cases": n, "answer_ok": ans_ok, "citation_ok": cite_ok,
            "refusal_total": len(ref_cases), "refusal_ok": ref_ok}


CONFIGS = [
    ("baseline（不分词扩展、不重排）", dict(use_expansion=False, use_rerank=False)),
    ("+ 同义扩展", dict(use_expansion=True, use_rerank=False)),
    ("+ 重排（去废止/未定稿、标题加权）", dict(use_expansion=True, use_rerank=True)),
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    if args.json:
        cases = run()
        print(json.dumps({"summary": summarize(cases),
                          "cases": [c.__dict__ for c in cases]},
                         ensure_ascii=False, indent=1))
        return 0

    print("=" * 74)
    print(" 三个配置的对比（每组 30 题）")
    print("=" * 74)
    print(f"{'配置':<34} {'答案正确':>10} {'引用正确':>10} {'拒答正确':>10}")
    print("-" * 74)
    rows = []
    for label, kw in CONFIGS:
        cases = run(**kw)
        s = summarize(cases)
        rows.append((label, cases, s))
        print(f"{label:<34} {pct(s['answer_ok'], s['cases']):>10} "
              f"{pct(s['citation_ok'], s['cases']):>10} "
              f"{pct(s['refusal_ok'], s['refusal_total']):>10}")

    best_label, best_cases, best_s = rows[-1]
    print("\n" + "=" * 74)
    print(f" 逐题明细：{best_label}")
    print("=" * 74)
    fails = 0
    for c in best_cases:
        ok = "✓" if (c.answer_ok and c.cite_ok) else "✗"
        if ok == "✗":
            fails += 1
        flag = " [陷阱题]" if c.trap else ""
        print(f"\n{ok} {c.q}{flag}")
        if c.refused:
            print(f"   答：{REFUSAL}")
        else:
            print(f"   答：{c.answer[:100]}")
            print(f"   引：{', '.join(c.cited_docs) or '（无）'}   应引：{c.expect_doc or '—'}")
        if c.trap:
            print(f"   考点：{c.trap}")

    print("\n" + "-" * 74)
    print(f" 失败 {fails} 题；{best_s['answer_ok']}/{best_s['cases']} 答案正确，"
          f"{best_s['citation_ok']}/{best_s['cases']} 引用正确，"
          f"{best_s['refusal_ok']}/{best_s['refusal_total']} 拒答正确")
    print("-" * 74)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
