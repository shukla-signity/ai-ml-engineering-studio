"""Application settings, read from environment variables (see .env.example)."""

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="STUDIO_", env_file=".env", extra="ignore")

    database_url: str = "postgresql://studio:studio@localhost:5434/studio"
    storage_dir: str = "storage_data"
    # Owner of jobs enqueued without a tenant (internal/diagnostic jobs, pre-Phase-4 data).
    # API requests always carry the tenant of the authenticated API key.
    default_tenant: str = "default"

    # Limits given to tenants created with `python -m studio.admin create-tenant`.
    # max_concurrent_jobs: how many of a tenant's jobs may run at once, so one busy
    # tenant cannot take every worker. max_queued_jobs: queued + running cap (HTTP 429).
    tenant_max_concurrent_jobs: int = 2
    tenant_max_queued_jobs: int = 50

    # Queue a dataset quality report (no target needed) as soon as a dataset is uploaded.
    quality_on_upload: bool = True

    # Retraining (Phase 5D). Retrain when the new dataset has grown by this many percent over the
    # one the production model was trained on, or its time column reaches this many percent
    # further than before (of the old data's time span).
    retrain_new_rows_pct: float = 20.0
    retrain_new_time_pct: float = 20.0
    # A challenger replaces the production model only if its primary metric is at least this
    # much better on the same test rows (0 = "not worse"), in the metric's own units.
    promotion_min_improvement: float = 0.0

    # Live monitoring (Phase 5E). Predictions are logged for drift checks; the worker queues a
    # monitor job per production model at most every ``monitor_interval_s`` seconds (0 = never).
    prediction_log_sample_rate: float = 1.0  # share of served rows that are logged, 0 to 1
    prediction_log_retention_days: float = 30.0
    monitor_interval_s: float = 3600.0
    monitor_window_days: float = 7.0
    monitor_max_rows: int = 5000  # newest logged rows a monitor run looks at
    monitor_min_rows: int = 100  # fewer than this and a run reports "not enough data"
    monitor_min_actuals: int = 30
    monitor_psi_warn: float = 0.10
    monitor_psi_drift: float = 0.25

    # AI provider credentials (Phase 5G). Tenants bring their own provider keys; they are stored
    # encrypted with this master key, which must never be put in the database or in git.
    # Create one with `python -m studio.admin new-secrets-key`. Without it the AI provider
    # settings are unavailable (everything else works).
    secrets_key: SecretStr | None = None
    secrets_key_version: int = 1
    # Master keys that were current before a rotation, "1:<key>,2:<key>". They stay valid for
    # reading until `python -m studio.admin reencrypt-secrets` moves rows to the current one.
    secrets_old_keys: SecretStr = SecretStr("")
    # Where a local Ollama listens. Operator-controlled: tenants cannot set provider URLs.
    ollama_url: str = "http://localhost:11434/v1"
    # An optional provider shared by every tenant that has not configured its own. Off by
    # default, because it sends tenants' schema information to a third party they did not pick.
    llm_platform_default_enabled: bool = False
    llm_platform_default_provider: str = ""
    llm_platform_default_api_key: SecretStr = SecretStr("")
    llm_platform_default_model: str = ""
    llm_timeout_seconds: float = 60
    llm_max_attempts: int = 3  # per provider, for rate limits, timeouts and outages

    # Sign-in (Phase 6B). The browser keeps a session cookie; API keys keep working as before.
    # Cookies are Secure by default, so they are only sent over https: set this false for local
    # development over plain http (.env.example does).
    cookie_secure: bool = True
    session_cookie_name: str = "studio_session"
    session_cookie_path: str = "/"
    session_idle_hours: float = 12
    session_absolute_days: float = 7
    invite_days: float = 7
    # The platform owner's console is stricter: shorter sessions.
    platform_session_idle_minutes: float = 60
    platform_session_absolute_hours: float = 12
    # Where the web app lives, to build invite links ("<public_url>/invite/<token>").
    public_url: str = "http://localhost:3000"
    # After this many failed sign-ins for one email (or from one address) in the window, further
    # attempts are refused until the oldest failures age out.
    login_window_minutes: float = 15
    login_max_failures_email: int = 10
    login_max_failures_ip: int = 50
    # Behind a reverse proxy (Caddy), take the client address from X-Forwarded-For.
    trust_forwarded_for: bool = False

    # Worker timing (seconds). Keep stale_seconds comfortably above heartbeat_interval.
    worker_heartbeat_interval: float = 5
    worker_stale_seconds: float = 30
    worker_sweep_interval: float = 15
    worker_poll_interval: float = 1
    worker_cancel_grace: float = 10


def get_settings() -> Settings:
    return Settings()
