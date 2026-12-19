import logging
from typing import Literal, Self

from pydantic import AliasChoices, Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from lankatax_ai.backend.types import LlmProvider, PromptSource


class Settings(BaseSettings):
    # Database (used by docker-compose and backend)
    postgres_db_name: str
    postgres_user: str
    postgres_password: SecretStr
    postgres_host: str
    postgres_port: int

    # LLM Providers
    openai_api_key: SecretStr
    google_api_key: SecretStr
    groq_api_key: SecretStr
    deepseek_api_key: SecretStr | None = None

    # Embedding cost (text-embedding-3-small: $0.02 per 1M tokens)
    embedding_cost_per_token: float = 0.02 / 1_000_000

    # Embedding request batching and client retries.
    embedding_batch_max_tokens: int = Field(8000, gt=0)
    embedding_max_retries: int = Field(3, ge=0)

    # Scraping. Discovered links are kept only on this host and its subdomains,
    # and http is upgraded to https. Set SCRAPE_BASE_HOST for another site.
    scrape_base_host: str = "ird.gov.lk"

    # Logging
    log_level: str = "INFO"

    # Prompt loading. Defaults to versioned YAML files under prompts/.
    # Set LANKATAX_PROMPT_SOURCE=hub to pull from LangSmith Hub instead.
    prompt_source: PromptSource = Field(
        PromptSource.local, validation_alias=AliasChoices("LANKATAX_PROMPT_SOURCE")
    )
    prompt_hub_prefix: str | None = Field(
        None, validation_alias=AliasChoices("LANKATAX_PROMPT_HUB_PREFIX")
    )
    prompts_dir: str | None = Field(None, validation_alias=AliasChoices("LANKATAX_PROMPTS_DIR"))
    prompt_overrides: str | None = Field(
        None, validation_alias=AliasChoices("LANKATAX_PROMPT_OVERRIDES")
    )

    langchain_api_key: SecretStr = Field(
        validation_alias=AliasChoices("LANGSMITH_API_KEY", "LANGCHAIN_API_KEY")
    )
    langchain_project: str = Field(
        validation_alias=AliasChoices("LANGSMITH_PROJECT", "LANGCHAIN_PROJECT")
    )
    langchain_tracing_v2: bool = Field(
        validation_alias=AliasChoices("LANGSMITH_TRACING", "LANGCHAIN_TRACING_V2")
    )
    langchain_endpoint: str = Field(
        validation_alias=AliasChoices("LANGSMITH_ENDPOINT", "LANGCHAIN_ENDPOINT")
    )

    # API authentication. Optional here so the CLI, ingest and tests keep
    # working without them; the API validates them in create_app().
    api_auth_username: str | None = None
    api_auth_password_hash: SecretStr | None = None
    api_auth_secret: SecretStr | None = Field(
        None, validation_alias=AliasChoices("API_AUTH_SECRET", "API_KEY_TOKEN")
    )
    api_auth_token_expire_minutes: int = 30
    api_auth_algorithm: str = "HS256"

    # True = /docs, /redoc and /openapi.json require the bearer token.
    api_docs_require_auth: bool = True

    # Hatchet background jobs. The token is optional here so the CLI, ingest
    # and tests keep working without Hatchet; job wiring validates it later.
    hatchet_client_token: SecretStr | None = None
    hatchet_client_tls_strategy: Literal["tls", "none"] | None = None
    hatchet_client_host_port: str | None = None
    hatchet_client_server_url: str | None = None
    hatchet_dashboard_url: str | None = None
    hatchet_dashboard_tenant: str | None = None
    hatchet_worker_name: str = "lankatax-worker"
    hatchet_worker_slots: int = Field(2, ge=1, le=100)

    # Scheduled jobs. Expressions are UTC and evaluated by Hatchet.
    job_refresh_cron: str = "0 2 * * *"
    job_cache_expire_cron: str = "0 3 * * *"
    job_eval_cron: str = "0 4 * * 1"

    # Per-job execution limits. Hatchet defaults are much shorter than a crawl.
    job_scrape_timeout_seconds: int = Field(1800, gt=0)
    job_ingest_timeout_seconds: int = Field(7200, gt=0)
    job_cache_timeout_seconds: int = Field(300, gt=0)
    job_eval_timeout_seconds: int = Field(3600, gt=0)
    job_schedule_timeout_seconds: int = Field(3600, gt=0)

    # Guardrails for a single run.
    job_max_tokens_per_run: int = Field(1_000_000, gt=0)
    job_max_cost_usd: float = Field(1.0, gt=0, allow_inf_nan=False)
    job_scrape_max_urls: int = Field(1000, gt=0)
    job_ingest_max_documents: int = Field(500, gt=0)
    job_enqueue_rate_limit_per_minute: int = Field(10, gt=0)

    # Ask service (retrieval-augmented answers). Public API; quotas below.
    ask_llm_provider: LlmProvider = LlmProvider.openai
    ask_top_k: int = Field(8, ge=1, le=20)
    ask_min_score: float = Field(0.2, ge=0.0, le=1.0)
    ask_answer_max_tokens: int = Field(800, ge=1)
    ask_memory_turns: int = Field(6, ge=0, le=50)
    ask_max_question_chars: int = Field(2000, ge=1)
    ask_guard_input: bool = True
    ask_guard_output: bool = True
    ask_timeout_seconds: float = Field(90.0, gt=0)
    ask_rate_limit_per_minute: int = Field(5, ge=1)
    ask_rate_limit_per_day: int = Field(50, ge=1)
    ask_global_rate_limit_per_minute: int = Field(60, ge=1)
    ask_global_rate_limit_per_day: int = Field(1000, ge=1)
    ask_max_concurrency: int = Field(8, ge=1)
    ask_trusted_proxies: str = ""
    # Shared with the web app's server. A request carrying it may name the
    # browser's address in X-LankaTax-Client-IP for per-client rate limits.
    ask_proxy_secret: SecretStr | None = None
    # True = /api/v1/ask answers only requests carrying ask_proxy_secret.
    ask_require_proxy_secret: bool = False
    ask_max_body_bytes: int = Field(16_384, ge=1024)

    # Golden-set evaluation (see docs/eval.md). Not used by the API at runtime.
    eval_base_url: str = "http://127.0.0.1:8000"
    # ASK_PROXY_SECRET of the target API, when it requires one.
    eval_proxy_secret: SecretStr | None = None
    eval_ragas_model: str = "gpt-4o-mini"
    eval_ragas_embedding_model: str = "text-embedding-3-small"
    eval_request_timeout_seconds: float = Field(180.0, gt=0)
    eval_concurrency: int = Field(2, ge=1, le=8)
    eval_max_retries: int = Field(3, ge=0, le=10)
    eval_min_pass_rate: float = Field(0.85, ge=0.0, le=1.0)
    eval_min_behavior_accuracy: float = Field(0.95, ge=0.0, le=1.0)
    eval_min_refusal_accuracy: float = Field(0.90, ge=0.0, le=1.0)
    eval_min_citation_validity: float = Field(1.0, ge=0.0, le=1.0)
    eval_min_source_hit_rate: float = Field(0.90, ge=0.0, le=1.0)
    eval_min_fact_coverage: float = Field(0.90, ge=0.0, le=1.0)
    eval_min_ragas_faithfulness: float = Field(0.85, ge=0.0, le=1.0)
    eval_min_ragas_answer_relevancy: float = Field(0.80, ge=0.0, le=1.0)
    eval_min_ragas_factual_correctness: float = Field(0.80, ge=0.0, le=1.0)
    eval_min_ragas_context_precision: float = Field(0.70, ge=0.0, le=1.0)
    eval_min_ragas_context_recall: float = Field(0.80, ge=0.0, le=1.0)
    eval_max_ragas_error_rate: float = Field(0.10, ge=0.0, le=1.0)
    eval_max_p95_latency_ms: int = Field(30_000, gt=0)

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    @model_validator(mode="after")
    def _proxy_secret_present_when_required(self) -> Self:
        secret = self.ask_proxy_secret
        if self.ask_require_proxy_secret and (secret is None or not secret.get_secret_value()):
            raise ValueError("ASK_REQUIRE_PROXY_SECRET=true needs ASK_PROXY_SECRET")
        return self

    @property
    def connection_string(self) -> str:
        postgres_pwd = self.postgres_password.get_secret_value()
        return f"postgresql+asyncpg://{self.postgres_user}:{postgres_pwd}@{self.postgres_host}:{self.postgres_port}/{self.postgres_db_name}"


settings = Settings()  # type: ignore[call-arg]  # required fields come from env/.env

logging.basicConfig(
    level=getattr(logging, settings.log_level.upper(), logging.INFO),
    format="%(asctime)s %(levelname)-8s %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
