from abc import ABC, abstractmethod
from pydantic import BaseModel
from typing import Optional
import jsonschema


class ToolResult(BaseModel):
    success: bool
    output: str
    error: Optional[str] = None


class BaseTool(ABC):
    name: str
    description: str
    parameters_schema: dict
    
    @abstractmethod
    def execute(self, **kwargs) -> ToolResult:
        pass
    
    def validate_params(self, **kwargs) -> bool:
        try:
            jsonschema.validate(kwargs, self.parameters_schema)
            return True
        except jsonschema.ValidationError as e:
            raise ValueError(f"Parameter validation failed: {e.message}")
    
    def to_openai_schema(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters_schema,
            },
        }