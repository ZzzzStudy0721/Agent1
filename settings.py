"""通过 pydantic-settings 做集中配置（WBS 1.4）。

模型层的所有可调项都放在这里；环境变量的值会覆盖 .env 里的值。请调用
get_settings()，不要直接读 os.environ。构造开销很小，
所以有意不做缓存——测试会在多次调用之间修改环境变量。
"""
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # 对话后端（解析顺序见 models.py）
    chat_model: str = "deepseek-chat"
    chat_base_url: str = ""  # 任意 OpenAI 兼容端点（GLM / Qwen / Kimi ...）
    chat_api_key: str = ""

    # 默认分支所需的 DeepSeek 凭据
    deepseek_api_key: str = ""

    # 用于 LLM-as-judge 评估的裁判模型（与生成后端分开，
    # 这样打分才能保持中立 / 跨厂商）
    judge_model: str = "deepseek-chat"
    judge_base_url: str = ""
    judge_api_key: str = ""

    # Langfuse 链路追踪（可选；留空 = 关闭）
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = ""

    # FastAPI 生产加固配置（默认值保持本地开发零配置可用）
    api_key: str = ""  # 留空 = 关闭鉴权；非空时 /chat 和 /upload 需传 X-API-Key
    max_upload_bytes: int = 10 * 1024 * 1024  # 单文件上传上限（默认 10MB）
    rate_limit_rpm: int = 60  # 每 IP 每分钟请求上限（0 = 关闭限流）
    checkpoint_db_path: str = ""  # LangGraph SQLite 持久化路径（留空 = 默认 data/checkpoints.sqlite）

    # 超时控制与上游 LLM 熔断保护
    llm_timeout_sec: float = 120.0  # 模型客户端底层单次 HTTP 超时（秒）
    retrieval_timeout_sec: float = 15.0  # /chat 检索与管线初始化超时上限（超限返回 504）
    llm_stream_timeout_sec: float = 45.0  # /chat SSE 流式生成总超时上限（秒）
    cb_failure_threshold: int = 3  # 连续失败触发熔断的阈值（0 = 关闭熔断器）
    cb_recovery_sec: float = 30.0  # 熔断打开后的冷却恢复时间（秒，到期进 half_open 探测）


def get_settings() -> Settings:
    """Settings 实例（环境变量 + .env）。"""
    return Settings()
