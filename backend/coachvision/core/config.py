"""Runtime configuration for backend service."""

from pydantic import field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

INSECURE_JWT_SECRETS = {"", "change-me"}


class Settings(BaseSettings):
    app_name: str = "CoachVision Backend"
    app_version: str = "0.1.0"
    environment: str = "development"
    api_prefix: str = "/v1"
    database_url: str = "postgresql+psycopg://postgres:postgres@localhost:5432/coachvision"
    jwt_secret_key: str = "change-me"
    jwt_algorithm: str = "HS256"
    access_token_exp_minutes: int = 30
    refresh_token_exp_days: int = 7
    # Outgoing email, used for password reset codes. EMAIL_PROVIDER is one of
    # console (development only: prints emails to the server log), resend or
    # brevo. Both providers are called over HTTPS.
    email_provider: str = "console"
    email_from: str = ""
    resend_api_key: str = ""
    brevo_api_key: str = ""
    support_email: str = "ahmaisma555@gmail.com"
    # Seeded admin account. Outside development the account is only created
    # when BOTH values are explicitly provided via environment variables.
    admin_seed_email: str = "admin@coachvision.test"
    admin_seed_password: str = "Admin1234"
    # While on, no account is locked or limited, so plan limits exist in code
    # but change nothing. Turn off (EARLY_ACCESS=false) when paid plans launch.
    early_access: bool = True

    @model_validator(mode="after")
    def require_secure_jwt_secret(self) -> "Settings":
        if self.environment != "development" and self.jwt_secret_key in INSECURE_JWT_SECRETS:
            raise ValueError(
                "JWT_SECRET_KEY must be set to a strong random value when "
                f"ENVIRONMENT is {self.environment!r}. Generate one with: "
                "python -c \"import secrets; print(secrets.token_urlsafe(48))\""
            )
        return self

    @field_validator("database_url")
    @classmethod
    def normalize_database_url(cls, value: str) -> str:
        if value.startswith("postgresql://"):
            return value.replace("postgresql://", "postgresql+psycopg://", 1)
        if value.startswith("postgres://"):
            return value.replace("postgres://", "postgresql+psycopg://", 1)
        return value

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )


settings = Settings()

