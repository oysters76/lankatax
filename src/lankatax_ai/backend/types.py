from enum import Enum


class DocumentKind(Enum):
    pdf = "pdf"
    page = "page"


class ChunkStrategy(Enum):
    structural = "structural"
    semantic = "semantic"
    recursive = "recursive"


class SearchMode(Enum):
    hybrid = "hybrid"
    vector = "vector"
    keyword = "keyword"


class SearchSource(Enum):
    cli = "cli"
    api = "api"


class QueryType(Enum):
    factual = "factual"
    calculation = "calculation"
    procedural = "procedural"


class LlmProvider(Enum):
    gemini = "gemini"
    groq = "groq"
    deepseek = "deepseek"
    openai = "openai"


class PromptSource(Enum):
    local = "local"
    hub = "hub"


MODEL_TOKEN_BUDGETS: dict[LlmProvider, int] = {
    LlmProvider.gemini: 4000,
    LlmProvider.groq: 2500,
    LlmProvider.deepseek: 6000,
    LlmProvider.openai: 8000,
}

# Inclusive temperature bounds each provider's SDK accepts. Validation reads
# these so adding a provider with a tighter cap updates one place.
TEMPERATURE_RANGE: dict[LlmProvider, tuple[float, float]] = {
    LlmProvider.gemini: (0.0, 2.0),
    LlmProvider.groq: (0.0, 2.0),
    LlmProvider.deepseek: (0.0, 2.0),
    LlmProvider.openai: (0.0, 2.0),
}
