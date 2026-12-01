"""Model families: the timeout each model is sent, and which prefixed settings it reads (ADR-0037)."""

from __future__ import annotations

import httpx
import pytest

pytest.importorskip("pydantic_ai")

from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart
from pydantic_ai.models import Model
from pydantic_ai.models.fallback import FallbackModel
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.deepseek import DeepSeekProvider
from pydantic_ai.providers.ollama import OllamaProvider
from pydantic_ai.providers.openai import OpenAIProvider

from llm_ports.adapters.pydantic_ai._core import call_settings
from llm_ports.adapters.pydantic_ai._result import families, takes_timeout_object, unsupported
from llm_ports.ports import Deadline


def _reply(_m: list[ModelMessage], _i: AgentInfo) -> ModelResponse:
    return ModelResponse(parts=[TextPart("ok")])


def _family(module: str) -> Model:
    """A model whose class lives in `module`, as a vendor model class the extra may not install."""
    cls = type("Vendor", (FunctionModel,), {"__module__": module})
    return cls(_reply)


GOOGLE = "pydantic_ai.models.google"
MISTRAL = "pydantic_ai.models.mistral"
ANTHROPIC = "pydantic_ai.models.anthropic"


def _openai(provider: object) -> OpenAIChatModel:
    return OpenAIChatModel("m", provider=provider)  # type: ignore[arg-type]  # each provider is a Provider[AsyncOpenAI]


CLOCKS = Deadline(total_s=60, attempt_s=20)


def _timeout(model: Model) -> object:
    return call_settings({}, CLOCKS, streamed=False, cache=False, model=model)["timeout"]


class TestTheTimeoutEachModelIsSent:
    @pytest.mark.parametrize("module", [GOOGLE, MISTRAL])
    def test_a_model_that_refuses_a_timeout_object_is_sent_seconds(self, module: str) -> None:
        assert _timeout(_family(module)) == 20

    def test_an_openai_compatible_model_is_sent_the_connect_bound(self) -> None:
        got = _timeout(_openai(OpenAIProvider(api_key="k")))
        assert isinstance(got, httpx.Timeout)
        assert (got.connect, got.read) == (5.0, 20)

    def test_an_anthropic_model_is_sent_the_connect_bound(self) -> None:
        assert isinstance(_timeout(_family(ANTHROPIC)), httpx.Timeout)

    def test_a_fallback_chain_with_one_refusing_member_is_sent_seconds(self) -> None:
        chain = FallbackModel(_openai(OpenAIProvider(api_key="k")), _family(GOOGLE))
        assert _timeout(chain) == 20
        assert takes_timeout_object(FallbackModel(_openai(OpenAIProvider(api_key="k")), _family(ANTHROPIC)))

    def test_an_unknown_model_is_sent_seconds(self) -> None:
        assert _timeout(FunctionModel(_reply)) == 20


class TestAProviderSettingIsKnownByFamilyNotProvider:
    @pytest.mark.parametrize(
        "provider",
        [
            OllamaProvider(base_url="http://127.0.0.1:1/v1"),
            DeepSeekProvider(api_key="k"),
            OpenAIProvider(api_key="k"),
        ],
        ids=["ollama", "deepseek", "openai"],
    )
    def test_openai_settings_on_any_openai_compatible_provider(self, provider: object) -> None:
        model = _openai(provider)
        assert unsupported(model, {"openai_logprobs": True, "openai_reasoning_effort": "low"}) == ()
        assert [w.setting for w in unsupported(model, {"anthropic_x": 1})] == ["anthropic_x"]

    def test_a_subclass_reads_its_parents_settings(self) -> None:
        pytest.importorskip("pydantic_ai.models.openrouter")
        from pydantic_ai.models.openrouter import OpenRouterModel
        from pydantic_ai.providers.openrouter import OpenRouterProvider

        model = OpenRouterModel("openai/m", provider=OpenRouterProvider(api_key="k"))
        assert {"openai", "openrouter"} <= families(model)
        assert unsupported(model, {"openai_logprobs": True, "openrouter_models": ["a"]}) == ()

    def test_a_fallback_chain_knows_every_members_settings(self) -> None:
        chain = FallbackModel(_openai(DeepSeekProvider(api_key="k")), FunctionModel(_reply))
        assert unsupported(chain, {"openai_logprobs": True}) == ()

    @pytest.mark.parametrize(("module", "key"), [(GOOGLE, "google_thinking_config"), (MISTRAL, "mistral_x")])
    def test_each_vendor_reads_its_own_prefix(self, module: str, key: str) -> None:
        assert unsupported(_family(module), {key: 1}) == ()
        assert [w.setting for w in unsupported(_family(module), {"openai_logprobs": 1})] == ["openai_logprobs"]

    @pytest.mark.parametrize(
        ("module", "key"),
        [("pydantic_ai.models.google_interactions", "google_labels"), ("pydantic_ai.models.mcp_sampling", "mcp_x")],
    )
    def test_a_two_word_family_reads_its_first_words_prefix(self, module: str, key: str) -> None:
        assert unsupported(_family(module), {key: 1}) == ()

    def test_an_unknown_top_level_key_still_warns(self) -> None:
        assert [w.setting for w in unsupported(_openai(OpenAIProvider(api_key="k")), {"min_p": 0.1})] == ["min_p"]
