"""All settings, read from environment variables. No other file may read os.environ.

Values are read when used, so each function only needs the variables it really uses.
A missing required variable raises KeyError.
"""
import os


class Settings:
    # ---------- Google Cloud ----------
    @property
    def project(self) -> str:
        return os.environ["PROJECT"]

    @property
    def dataset(self) -> str:
        return f"{self.project}.fundmatch"

    @property
    def bucket(self) -> str:
        return os.environ["BUCKET"]

    # ---------- LLM ----------
    @property
    def llm_backend(self) -> str:
        return os.environ.get("LLM_BACKEND", "gemini")

    @property
    def llm_region(self) -> str:
        return os.environ.get("LLM_REGION", "global")

    @property
    def gemini_model(self) -> str:
        return os.environ["GEMINI_MODEL"]

    @property
    def claude_model(self) -> str:
        return os.environ["CLAUDE_MODEL"]

    # ---------- search and ranking ----------
    @property
    def search_backend(self) -> str:
        return os.environ.get("SEARCH", "bigquery")

    @property
    def top_k(self) -> int:
        return int(os.environ.get("TOP_K", "15"))

    @property
    def min_fit(self) -> int:
        return int(os.environ.get("MIN_FIT", "5"))

    # ---------- web app ----------
    @property
    def app_version(self) -> str:
        return os.environ.get("APP_VERSION", "dev")

    @property
    def demo_code(self) -> str | None:
        return os.environ.get("DEMO_CODE")

    # ---------- nightly jobs ----------
    @property
    def max_details(self) -> int:
        return int(os.environ.get("MAX_DETAILS", "300"))

    @property
    def max_calls(self) -> int:
        return int(os.environ.get("MAX_CALLS", "700"))


settings = Settings()
