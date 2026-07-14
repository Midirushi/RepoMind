import re
from enum import Enum


class IntentType(str, Enum):
    CODE_GEN = "CODE_GEN"
    REFACTOR = "REFACTOR"
    DEBUG = "DEBUG"
    EXPLAIN = "EXPLAIN"


_RULES = [
    (IntentType.EXPLAIN, [r"解释", r"explain", r"what does", r"how does", r"说明"]),
    (IntentType.DEBUG, [r"修复", r"fix", r"debug", r"bug", r"错误", r"失败", r"test failed"]),
    (IntentType.REFACTOR, [r"重构", r"refactor", r"拆分", r"优化", r"improve", r"clean up"]),
    (IntentType.CODE_GEN, [r"实现", r"创建", r"生成", r"写", r"implement", r"create", r"generate", r"write"]),
]


def rule_classify(user_input: str) -> IntentType | None:
    text = user_input.lower()
    for intent, patterns in _RULES:
        for pattern in patterns:
            if re.search(pattern, text):
                return intent
    return None