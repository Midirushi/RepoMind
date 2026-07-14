from unittest.mock import MagicMock
from agent.intent.slm_classifier import SLMClassifier, ClassificationResult
from agent.intent.rule_filter import IntentType


def test_classify_success():
    mock_client = MagicMock()
    mock_response = MagicMock()
    mock_response.choices = [MagicMock()]
    mock_response.choices[0].message.content = '{"intent": "CODE_GEN", "confidence": 0.95, "reasoning": "用户要求实现代码"}'
    mock_client.chat.completions.create.return_value = mock_response
    
    classifier = SLMClassifier(mock_client)
    result = classifier.classify("实现快速排序")
    
    assert result.intent == IntentType.CODE_GEN
    assert result.confidence == 0.95
    assert "实现" in result.reasoning