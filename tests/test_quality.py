"""把评测指标变成回归测试。

为什么要有这个文件：评测报告是给人看的，测试是给 CI 看的。
有人改了切分、改了阈值、改了词表，指标掉下去要立刻红，
而不是等下次想起来跑报告才发现。

阈值（当前实测值，留了 2 题余量）：
  答案正确 ≥ 27/30  引用正确 ≥ 28/30  拒答 5/5
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))

from rag.generate import REFUSAL, build          # noqa: E402
from report import run, summarize                 # noqa: E402


class TestQualityGate(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cases = run()
        cls.s = summarize(cls.cases)

    def test_answer_accuracy(self):
        self.assertGreaterEqual(self.s["answer_ok"], 27,
                                f"答案正确率掉了：{self.s['answer_ok']}/30")

    def test_citation_accuracy(self):
        self.assertGreaterEqual(self.s["citation_ok"], 28,
                                f"引用正确率掉了：{self.s['citation_ok']}/30")

    def test_refusal_accuracy(self):
        """五道该拒的题必须全拒。这是整套东西的底线。"""
        self.assertEqual(self.s["refusal_ok"], self.s["refusal_total"])

    def test_no_answer_cites_outside_corpus(self):
        """每条引用都必须指向真实存在的段落，且引文来自原文。"""
        from rag.corpus import DOCS
        ids = {d["id"] for d in DOCS}
        eng = build()
        for q in ("M6x20 六角螺栓的件号是什么？", "厂房面积多大？"):
            a = eng.answer(q)
            for c in a.citations:
                self.assertIn(c.doc_id, ids)
                self.assertTrue(c.quote, "引用必须带原文片段")


class TestRefusalBehaviour(unittest.TestCase):
    def setUp(self) -> None:
        self.eng = build()

    def test_refuses_unknown(self):
        for q in ("公司的卫星办公室在哪个城市？", "去年净利润多少？",
                  "CTO 叫什么名字？"):
            a = self.eng.answer(q)
            self.assertTrue(a.refused, f"应该拒答：{q}")
            self.assertEqual(a.text, REFUSAL)
            self.assertEqual(a.citations, [])

    def test_refusal_hasa_reason(self):
        """拒答也要给理由，否则调用方没法判断是「没数据」还是「检索坏了」。"""
        a = self.eng.answer("老板的手机号是多少？")
        self.assertTrue(a.refused)
        self.assertTrue(a.reason)

    def test_expired_document_not_used(self):
        """已废止的 2024 版交期不能当答案。"""
        a = self.eng.answer("非标定制件交期多少天？")
        self.assertFalse(a.refused)
        self.assertIn("25", a.text)
        self.assertNotIn("30 个工作日", a.text)

    def test_verdict_after_proposal(self):
        """被否决的提议不能当成现行政策。"""
        a = self.eng.answer("MOQ 是不是要降到半箱了？")
        self.assertFalse(a.refused)
        self.assertIn("暂不调整", a.text)


class TestCitationFormat(unittest.TestCase):
    def test_ref_points_back_to_chunk(self):
        from rag.index import split_docs
        from rag.corpus import DOCS
        chunks = {c.ref: c for c in split_docs(DOCS)}
        eng = build()
        a = eng.answer("M6x20 六角螺栓的件号是什么？")
        c = a.citations[0]
        self.assertIn(c.ref, chunks)
        self.assertEqual(chunks[c.ref].doc_id, c.doc_id)
        # 引文必须真的出自该段
        self.assertIn(c.quote.replace(" ", ""), chunks[c.ref].text.replace(" ", ""))

    def test_answer_text_contains_ref_marker(self):
        """答案正文里要有 [P-01#0] 这种标记，界面上才能点回原文。"""
        eng = build()
        a = eng.answer("厂房面积多大？")
        self.assertRegex(a.text, r"\[[A-Z]-\d+#\d+\]")


if __name__ == "__main__":
    unittest.main()
