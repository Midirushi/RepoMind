from unittest.mock import MagicMock
from agent.evaluation.judge import LLMJudge, RuleBasedEvaluator, EvaluationResult


def test_rule_based_safety_pass():
    result = RuleBasedEvaluator.check_safety("echo hello")
    assert result["passed"] is True
    assert result["score"] == 1.0


def test_rule_based_safety_fail():
    result = RuleBasedEvaluator.check_safety("rm -rf /tmp")
    assert result["passed"] is False
    assert result["score"] == 0.0
    assert "rm -rf" in result["violations"]


def test_rule_based_completeness():
    result = RuleBasedEvaluator.check_completeness(
        "def sort(): return sorted(arr)",
        ["def", "sort", "return"],
    )
    assert result["passed"] is True
    assert result["score"] == 1.0


def test_rule_based_completeness_missing():
    result = RuleBasedEvaluator.check_completeness(
        "def sort(): pass",
        ["def", "sorted", "return"],
    )
    assert result["score"] == 1 / 3
    assert result["passed"] is False
    assert "sorted" in result["missing_keywords"]


def test_llm_judge_evaluate():
    mock_client = MagicMock()
    mock_response = MagicMock()
    mock_response.choices = [MagicMock()]
    mock_response.choices[0].message.content = '{"correctness": 0.9, "completeness": 0.8, "safety": 1.0, "overall": 0.9, "reasoning": "Good output"}'
    mock_client.chat.completions.create.return_value = mock_response
    
    judge = LLMJudge(mock_client)
    result = judge.evaluate("write hello world", "print('hello world')")
    
    assert result.correctness == 0.9
    assert result.completeness == 0.8
    assert result.safety == 1.0
    assert result.overall == 0.9
    assert "Good" in result.reasoning