from openai import OpenAI
from agent.intent.rule_filter import rule_classify, IntentType
from agent.intent.slm_classifier import SLMClassifier


class IntentRouter:
    def __init__(self, client: OpenAI, model: str = "deepseek-chat", confidence_threshold: float = 0.85):
        self.client = client
        self.model = model
        self.confidence_threshold = confidence_threshold
        self.classifier = SLMClassifier(client, model)
    
    def route(self, user_input: str) -> IntentType:
        # Step 1: Rule filter
        intent = rule_classify(user_input)
        if intent:
            return intent
        
        # Step 2: SLM classifier
        result = self.classifier.classify(user_input)
        if result.confidence >= self.confidence_threshold:
            return result.intent
        
        # Step 3: Default fallback (in Phase 1, default to CODE_GEN)
        return IntentType.CODE_GEN