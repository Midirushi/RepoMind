from agent.intent.rule_filter import rule_classify, IntentType


def test_explain():
    assert rule_classify("解释这个函数") == IntentType.EXPLAIN
    assert rule_classify("what does this do") == IntentType.EXPLAIN


def test_debug():
    assert rule_classify("修复这个bug") == IntentType.DEBUG
    assert rule_classify("test failed") == IntentType.DEBUG


def test_refactor():
    assert rule_classify("重构这段代码") == IntentType.REFACTOR
    assert rule_classify("refactor this") == IntentType.REFACTOR


def test_code_gen():
    assert rule_classify("实现快速排序") == IntentType.CODE_GEN
    assert rule_classify("write a function") == IntentType.CODE_GEN


def test_no_match():
    assert rule_classify("abcdefg") is None