"""Typed runtime configuration loaded from the environment and an optional ``.env`` file."""

from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

EDITOR_STAGE_TIMEOUT_SECONDS = 180

type Occasion = Literal["profile", "event", "technical", "personal", "numbered", "lineup"]
type EditorModel = Literal[
    "gemini-3.8-flash", "gemini-4-hydrogen", "gemini-4-neon", "gemini-4-argon", "gemini-4-carbon"
]


class Settings(BaseSettings):
    """Application settings.

    Every field can be set with an ``APP_``-prefixed environment variable (``APP_LOG_LEVEL=DEBUG``)
    or in a ``.env`` file at the working directory. Environment variables win over ``.env``.
    Validation happens once at load time, so a typo in deployment fails fast at startup rather than
    deep inside a request or a pipeline step.

    ``allowed_audiences`` lists the audiences an identity token may carry. Empty leaves that check to Cloud Run
    IAM, which has already made it; set it to narrow further (include gcloud's own client id to keep ``just rewrite``).

    Three fields tie the pipeline to one particular corpus and are empty until you fill them in:
    ``sampled_links`` (long formal documents such as a thesis, of which only ``sampled_link_chunks`` evenly spaced
    passages are used, always for training), ``excluded_links`` (near-duplicates of held-out documents) and
    ``occasion_references`` (``{"event": {"<chunk id>": <leading paragraphs to quote, 0 to only score>}}``).
    """

    model_config = SettingsConfigDict(env_prefix="APP_", env_file=".env", extra="ignore", frozen=True)

    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    seed_links: Path = Path("data/scrape_links.json")
    manual_dir: Path = Path("data/manual")
    artifacts_dir: Path = Path("artifacts")
    user_agent: str = Field(default="Mozilla/5.0 (compatible; voiceify/0.1)", min_length=1)
    chunk_min_chars: int = Field(default=300, gt=0)
    chunk_max_chars: int = Field(default=1200, gt=0)
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    test_fraction: float = Field(default=0.2, ge=0, lt=1)
    meta_api_key: SecretStr | None = Field(default=None, validation_alias="META_API_KEY")
    meta_base_url: str = Field(default="https://api.meta.ai/v1", validation_alias="META_BASE_URL")
    meta_model_id: str = Field(default="muse-ember-1.0", validation_alias="META_MODEL_ID")
    meta_judge_model_id: str = Field(default="muse-spark-1.3", validation_alias="META_JUDGE_MODEL_ID")
    gcp_project_id: str = ""
    gcp_region: str = "us-central1"
    gcs_bucket: str = ""
    candidate_models: tuple[str, ...] = ("google/gemma-4-E4B-it", "google/gemma-4-12B-it")
    sampled_links: frozenset[str] = frozenset()
    sampled_link_chunks: int = Field(default=12, gt=1)
    excluded_links: frozenset[str] = frozenset()
    gpu_machine_type: str = "g2-standard-12"
    gpu_image_family: str = "common-cu129-ubuntu-2204-nvidia-580"
    gpu_zones: tuple[str, ...] = (
        "us-central1-a",
        "us-central1-b",
        "us-central1-c",
        "us-east4-a",
        "us-east4-c",
        "us-east1-b",
        "us-east1-c",
        "us-east1-d",
        "us-west1-a",
        "us-west1-b",
        "us-west1-c",
        "us-west4-a",
        "us-west4-c",
        "northamerica-northeast1-b",
        "northamerica-northeast1-c",
        "northamerica-northeast2-a",
        "northamerica-northeast2-b",
        "europe-west4-a",
        "europe-west4-b",
        "europe-west4-c",
        "europe-west1-b",
        "europe-west1-c",
        "europe-west2-a",
        "europe-west2-b",
        "europe-west3-a",
        "europe-west3-b",
        "europe-west6-b",
        "europe-west6-c",
        "asia-east1-a",
        "asia-east1-b",
        "asia-east1-c",
        "asia-northeast1-a",
        "asia-northeast1-b",
        "asia-northeast1-c",
        "asia-northeast3-a",
        "asia-northeast3-b",
        "asia-south1-a",
        "asia-south1-b",
        "asia-south1-c",
        "asia-southeast1-a",
        "asia-southeast1-b",
        "asia-southeast1-c",
        "me-central2-a",
        "me-central2-c",
    )
    gpu_max_run_hours: int = Field(default=3, gt=0)
    auth_mode: Literal["key", "iam"] = "key"
    api_keys: SecretStr | None = None
    allowed_callers: tuple[str, ...] = ()
    allowed_audiences: tuple[str, ...] = ()
    model_url: str | None = None
    model_name: str = "voiceify"
    model_api_key: SecretStr | None = None
    max_input_chars: int = Field(default=6000, gt=0)
    rate_per_minute: int = Field(default=120, gt=0)
    rate_per_day: int = Field(default=5000, gt=0)
    upstream_concurrency: int = Field(default=4, gt=0)
    upstream_timeout_seconds: float = Field(default=900, gt=0)
    serve_exemplars: int = Field(default=2, ge=0)
    serve_temperature: float = Field(default=0.7, ge=0, le=2)
    serve_drafts: int = Field(default=1, ge=1, le=3)
    source_editor_model: EditorModel | None = None
    source_editor_fallback_model: EditorModel | None = None
    source_editor_demonstrations: tuple[str, ...] = ()
    source_editor_primary_timeout_seconds: float = Field(default=EDITOR_STAGE_TIMEOUT_SECONDS, gt=0)
    serve_wake_writer: bool = False
    serve_voice_pass: bool = True
    serve_quoted_narration: bool = False
    serve_promotion_claims: bool = False
    serve_expressive_emoji: bool = False
    serve_occasions: frozenset[Occasion] = frozenset()
    occasion_references: dict[Occasion, dict[str, int]] = Field(default_factory=dict)
    serve_technical_router: Literal["lexical", "planner"] = "lexical"
    serving_manifest_sha256: str | None = Field(default=None, pattern=r"^[a-f0-9]{64}$")

    @model_validator(mode="after")
    def _chunk_bounds_are_ordered(self) -> Settings:
        if self.chunk_min_chars >= self.chunk_max_chars:
            raise ValueError("chunk_min_chars must be smaller than chunk_max_chars")
        return self

    def require_cloud(self) -> None:
        """Fail before any paid or slow work when a Google Cloud command has no project or bucket to use."""
        if not self.gcp_project_id or not self.gcs_bucket:
            raise ValueError("set APP_GCP_PROJECT_ID and APP_GCS_BUCKET in .env (see .env.example)")

    @property
    def documents_path(self) -> Path:
        """Where scraped documents live; every later stage reads from here."""
        return self.artifacts_dir / "documents.jsonl"

    @property
    def chunks_path(self) -> Path:
        """Cleaned, chunked passages (stage 2)."""
        return self.artifacts_dir / "chunks.jsonl"

    @property
    def index_dir(self) -> Path:
        """The retrieval index: chunks, vectors and the embedding model's name (stage 3)."""
        return self.artifacts_dir / "index"

    @property
    def pairs_path(self) -> Path:
        """Neutral-to-original training pairs (stage 4)."""
        return self.artifacts_dir / "pairs.jsonl"

    @property
    def datasets_dir(self) -> Path:
        """Chat-format train/test sets with retrieved exemplars (stage 5)."""
        return self.artifacts_dir / "datasets"

    @property
    def eval_dir(self) -> Path:
        """Judge scores and the blind test: items, the hidden key and the author's votes (stage 7)."""
        return self.artifacts_dir / "eval"

    @property
    def runs_dir(self) -> Path:
        """Outputs downloaded from GPU jobs: generations and adapters, one folder per model (stage 6)."""
        return self.artifacts_dir / "runs"
