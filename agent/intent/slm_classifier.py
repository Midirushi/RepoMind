from pydantic import BaseModel
from openai import OpenAI
from agent.intent.rule_filter import IntentType


class ClassificationResult(BaseModel):
    intent: IntentType
    confidence: float
    reasoning: str


class SLMClassifier:
    def __init__(self, client: OpenAI, model: str = "deepseek-chat"):
        self.client = client
        self.model = model
    
    def classify(self, user_input: str) -> ClassificationResult:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[{
                "role": "system",
                "content": """你是一个意图分类器。将用户输入分类为以下之一：
- CODE_GEN：创建新代码、添加功能、构建组件
- REFACTOR：重构代码、优化结构、改进实现
- DEBUG：修复bug、调试错误、解决问题
- EXPLAIN：理解代码、解释逻辑、获取说明

返回JSON：{"intent": "分类", "confidence": 0.95, "reasoning": "理由"}""",
            }, {
                "role": "user",
                "content": user_input,
            }],
            response_format={"type": "json_object"},
            temperature=0.1,
        )
        content = response.choices[0].message.content
        return ClassificationResult.model_validate_json(content)