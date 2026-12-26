"""Talking to a language model. Use make_llm(); do not create a model client directly.

Provider libraries are imported only when used, so each function installs only what it needs.
"""
from collections.abc import Callable
from typing import Protocol, TypeVar

from pydantic import BaseModel

from fundmatch.config import settings
from fundmatch.fakes import FakeLLM

Form = TypeVar("Form", bound=BaseModel)
AskJson = Callable[[str], tuple[str, int, int]]  # prompt -> (answer, input tokens, output tokens)


class LLM(Protocol):
    """The interface every model provider must offer."""

    async def fill_form(self, form: type[Form], prompt: str) -> Form:
        """Answer the prompt by filling in a Pydantic form."""
        ...

    def json_asker(self) -> AskJson:
        """Return a function that sends prompts asking for JSON. It reuses one client, also across threads."""
        ...


class GeminiLLM:
    def __init__(self, project: str, region: str, model: str) -> None:
        self._project, self._region, self._model = project, region, model

    async def fill_form(self, form: type[Form], prompt: str) -> Form:
        from langchain_google_vertexai import ChatVertexAI
        chat = ChatVertexAI(model=self._model, project=self._project, location=self._region, temperature=0)
        return await chat.with_structured_output(form).ainvoke(prompt)

    def json_asker(self) -> AskJson:
        from google import genai
        from google.genai import types
        client = genai.Client(vertexai=True, project=self._project, location=self._region)
        config = types.GenerateContentConfig(temperature=0, max_output_tokens=2048,
                                             response_mime_type="application/json")

        def ask(prompt: str) -> tuple[str, int, int]:
            r = client.models.generate_content(model=self._model, contents=prompt, config=config)
            u = r.usage_metadata
            return r.text or "", u.prompt_token_count or 0, u.candidates_token_count or 0
        return ask


class ClaudeLLM:
    def __init__(self, project: str, region: str, model: str) -> None:
        self._project, self._region, self._model = project, region, model

    async def fill_form(self, form: type[Form], prompt: str) -> Form:
        from langchain_google_vertexai.model_garden import ChatAnthropicVertex
        chat = ChatAnthropicVertex(model=self._model, project=self._project, location=self._region, temperature=0)
        return await chat.with_structured_output(form).ainvoke(prompt)

    def json_asker(self) -> AskJson:
        from anthropic import AnthropicVertex
        client = AnthropicVertex(project_id=self._project, region=self._region)

        def ask(prompt: str) -> tuple[str, int, int]:
            m = client.messages.create(model=self._model, max_tokens=800, temperature=0,
                                       messages=[{"role": "user", "content": prompt}])
            return m.content[0].text, m.usage.input_tokens, m.usage.output_tokens
        return ask


def make_llm() -> LLM:
    """Factory: LLM_BACKEND picks the provider: claude, fake (no real model) or gemini (default)."""
    if settings.llm_backend == "fake":
        return FakeLLM()
    if settings.llm_backend == "claude":
        return ClaudeLLM(settings.project, settings.llm_region, settings.claude_model)
    return GeminiLLM(settings.project, settings.llm_region, settings.gemini_model)
