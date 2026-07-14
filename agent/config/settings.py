from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
    )
    
    deepseek_api_key: str
    deepseek_model: str = "deepseek-chat"
    token_budget: int = 32000

    @property
    def deepseek_base_url(self) -> str:
        return "https://api.deepseek.com/v1"


settings = Settings()