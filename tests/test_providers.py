#!/usr/bin/env python3
"""
Tests for the LLM client library providers.
"""

import os
import unittest
from unittest.mock import patch
import sys
import json
import types

# Add the parent directory to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from llm_client import get_provider, LLMResponse
from llm_client.providers import (
    OpenAIProvider,
    GoogleAgentPlatformProvider,
    MoonshotProvider,
    TinkerProvider,
    LocalProvider,
    CompactifProvider,
)
from llm_client.providers.openai_style import OpenAIStyleProvider


class TestProviders(unittest.TestCase):
    """Tests for the provider implementations"""

    def setUp(self):
        """Set up test environment"""
        # Mock environment variables
        self.env_patcher = patch.dict(
            "os.environ",
            {
                "OPENAI_API_KEY": "mock-openai-key",
                "OPENROUTER_API_KEY": "mock-openrouter-key",
                "FIREWORKS_API_KEY": "mock-fireworks-key",
                "CHUTES_API_TOKEN": "mock-chutes-token",
                "GEMINI_API_KEY": "mock-gemini-key",
                "GOOGLE_API_KEY": "mock-google-agent-platform-key",
                "GOOGLE_AGENT_PLATFORM_PROJECT_ID": "mock-project",
                "GOOGLE_AGENT_PLATFORM_LOCATION": "global",
                "GOOGLE_AGENT_PLATFORM_ENDPOINT": "openapi",
                "TNGTECH_API_KEY": "mock-tngtech-key",
                "XAI_API_KEY": "mock-xai-key",
                "MOONSHOT_API_KEY": "mock-moonshot-key",
                "COMPACTIFAI_API_KEY": "mock-compactif-key",
            },
        )
        self.env_patcher.start()

    def tearDown(self):
        """Clean up test environment"""
        self.env_patcher.stop()

    def test_provider_factory(self):
        """Test the provider factory function"""
        # Test all providers
        provider_names = [
            "openai",
            "openrouter",
            "fireworks",
            "chutes",
            "google",
            "google_agent_platform",
            "tngtech",
            "xai",
            "moonshot",
            "tinker",
            "local",
            "openai_compatible",
            "codex",
            "compactif",
        ]
        for name in provider_names:
            provider = get_provider(name)
            self.assertIsNotNone(provider)

        # Test case insensitivity
        provider = get_provider("OpenAI")
        self.assertIsInstance(provider, OpenAIProvider)
        provider = get_provider("Moonshot")
        self.assertIsInstance(provider, MoonshotProvider)
        provider = get_provider("Google_Agent_Platform")
        self.assertIsInstance(provider, GoogleAgentPlatformProvider)
        provider = get_provider("Local")
        self.assertIsInstance(provider, LocalProvider)
        provider = get_provider("Compactif")
        self.assertIsInstance(provider, CompactifProvider)
        provider = get_provider("OpenAI_Compatible")
        self.assertIsInstance(provider, LocalProvider)

        # Test invalid provider
        with self.assertRaises(ValueError):
            get_provider("invalid_provider")

    @patch("urllib3.PoolManager.request")
    def test_compactif_provider_translates_reasoning_controls(self, mock_request):
        """Compactif receives its preferred chat-template reasoning control."""

        class U3Resp:
            status = 200
            data = json.dumps(
                {
                    "id": "chatcmpl-compactif-1",
                    "created": 123,
                    "model": "quasar-438b",
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": "final answer",
                                "reasoning_content": "private reasoning",
                            },
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 4,
                        "completion_tokens": 8,
                        "total_tokens": 12,
                    },
                }
            ).encode("utf-8")

        mock_request.return_value = U3Resp()
        response = get_provider("compactif").make_chat_completion_request(
            messages=[{"role": "user", "content": "hello"}],
            model_id="quasar-438b",
            reasoning={"enabled": True, "effort": "high"},
        )

        self.assertTrue(response.success)
        self.assertEqual(
            response.standardized_response["reasoning_content"], "private reasoning"
        )
        args, kwargs = mock_request.call_args
        self.assertEqual(args[1], "https://api.compactif.ai/v1/chat/completions")
        self.assertEqual(
            kwargs["headers"]["Authorization"], "Bearer mock-compactif-key"
        )
        request_body = json.loads(kwargs["body"])
        self.assertNotIn("reasoning", request_body)
        self.assertEqual(
            request_body["chat_template_kwargs"], {"enable_thinking": True}
        )
        self.assertEqual(request_body["reasoning_effort"], "high")

    @patch("urllib3.PoolManager.request")
    def test_local_provider_default_base_without_api_key(self, mock_request):
        """Local provider defaults to localhost and does not require auth."""

        class U3Resp:
            def __init__(self, status, data):
                self.status = status
                self.data = json.dumps(data).encode("utf-8")

        mock_request.return_value = U3Resp(
            200,
            {
                "id": "chatcmpl-local-1",
                "object": "chat.completion",
                "created": 123,
                "model": "served-model",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "local reply"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 1,
                    "completion_tokens": 2,
                    "total_tokens": 3,
                },
            },
        )

        with patch.dict(
            "os.environ",
            {"LOCAL_LLM_BASE_URL": "", "LOCAL_LLM_API_KEY": ""},
        ):
            provider = get_provider("local")
            response = provider.make_chat_completion_request(
                messages=[{"role": "user", "content": "hello"}],
                model_id="served-model",
            )

        self.assertTrue(response.success)
        self.assertEqual(response.standardized_response["content"], "local reply")
        self.assertEqual(response.standardized_response["provider"], "local")

        args, kwargs = mock_request.call_args
        self.assertEqual(args[0], "POST")
        self.assertEqual(args[1], "http://127.0.0.1:8000/v1/chat/completions")
        self.assertEqual(kwargs["headers"], {"Content-Type": "application/json"})

    @patch("urllib3.PoolManager.request")
    def test_local_provider_env_base_and_api_key(self, mock_request):
        """Local provider supports an OpenAI-compatible base URL override."""

        class U3Resp:
            def __init__(self, status, data):
                self.status = status
                self.data = json.dumps(data).encode("utf-8")

        mock_request.return_value = U3Resp(
            200,
            {
                "id": "chatcmpl-local-2",
                "object": "chat.completion",
                "created": 123,
                "model": "served-model",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "ok"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 1,
                    "completion_tokens": 1,
                    "total_tokens": 2,
                },
            },
        )

        with patch.dict(
            "os.environ",
            {
                "LOCAL_LLM_BASE_URL": "http://localhost:11434/v1/",
                "LOCAL_LLM_API_KEY": "local-key",
            },
        ):
            provider = get_provider("openai_compatible")
            response = provider.make_chat_completion_request(
                messages=[{"role": "user", "content": "hello"}],
                model_id="served-model",
            )

        self.assertTrue(response.success)

        args, kwargs = mock_request.call_args
        self.assertEqual(args[1], "http://localhost:11434/v1/chat/completions")
        self.assertEqual(kwargs["headers"]["Authorization"], "Bearer local-key")

        payload = json.loads(kwargs["body"].decode("utf-8"))
        self.assertEqual(payload["model"], "served-model")

    @patch("urllib3.PoolManager.request")
    def test_local_provider_endpoint_slug_sets_base_and_model(self, mock_request):
        """Local provider can address a server and model in the model_id."""

        class U3Resp:
            def __init__(self, status, data):
                self.status = status
                self.data = json.dumps(data).encode("utf-8")

        mock_request.return_value = U3Resp(
            200,
            {
                "id": "chatcmpl-local-slug",
                "object": "chat.completion",
                "created": 123,
                "model": "tiny-model",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "slug ok"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 1,
                    "completion_tokens": 2,
                    "total_tokens": 3,
                },
            },
        )

        provider = get_provider("local")
        response = provider.make_chat_completion_request(
            messages=[{"role": "user", "content": "hello"}],
            model_id="127.0.0.1:18000/tiny-model",
        )

        self.assertTrue(response.success)
        args, kwargs = mock_request.call_args
        self.assertEqual(args[1], "http://127.0.0.1:18000/v1/chat/completions")
        payload = json.loads(kwargs["body"].decode("utf-8"))
        self.assertEqual(payload["model"], "tiny-model")

    @patch("urllib3.PoolManager.request")
    def test_local_provider_prefixed_endpoint_slug_keeps_slash_model(self, mock_request):
        """The optional local/ prefix supports model IDs that contain slashes."""

        class U3Resp:
            def __init__(self, status, data):
                self.status = status
                self.data = json.dumps(data).encode("utf-8")

        mock_request.return_value = U3Resp(
            200,
            {
                "id": "chatcmpl-local-prefixed",
                "object": "chat.completion",
                "created": 123,
                "model": "Qwen/Qwen3-8B",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "prefixed ok"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 1,
                    "completion_tokens": 2,
                    "total_tokens": 3,
                },
            },
        )

        provider = get_provider("local")
        response = provider.make_chat_completion_request(
            messages=[{"role": "user", "content": "hello"}],
            model_id="local/localhost:11434/Qwen/Qwen3-8B",
        )

        self.assertTrue(response.success)
        args, kwargs = mock_request.call_args
        self.assertEqual(args[1], "http://localhost:11434/v1/chat/completions")
        payload = json.loads(kwargs["body"].decode("utf-8"))
        self.assertEqual(payload["model"], "Qwen/Qwen3-8B")

    @patch("urllib3.PoolManager.request")
    def test_local_provider_explicit_base_url_model_slug(self, mock_request):
        """Explicit base URL syntax supports custom OpenAI-compatible paths."""

        class U3Resp:
            def __init__(self, status, data):
                self.status = status
                self.data = json.dumps(data).encode("utf-8")

        mock_request.return_value = U3Resp(
            200,
            {
                "id": "chatcmpl-local-explicit",
                "object": "chat.completion",
                "created": 123,
                "model": "qwen2.5:7b",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "explicit ok"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 1,
                    "completion_tokens": 2,
                    "total_tokens": 3,
                },
            },
        )

        provider = get_provider("local")
        response = provider.make_chat_completion_request(
            messages=[{"role": "user", "content": "hello"}],
            model_id="http://localhost:11434/api/v1::qwen2.5:7b",
        )

        self.assertTrue(response.success)
        args, kwargs = mock_request.call_args
        self.assertEqual(args[1], "http://localhost:11434/api/v1/chat/completions")
        payload = json.loads(kwargs["body"].decode("utf-8"))
        self.assertEqual(payload["model"], "qwen2.5:7b")

    @patch("urllib3.PoolManager.request")
    def test_local_provider_plain_slash_model_uses_configured_base(self, mock_request):
        """Plain HF-style local model IDs remain model IDs, not endpoint slugs."""

        class U3Resp:
            def __init__(self, status, data):
                self.status = status
                self.data = json.dumps(data).encode("utf-8")

        mock_request.return_value = U3Resp(
            200,
            {
                "id": "chatcmpl-local-plain",
                "object": "chat.completion",
                "created": 123,
                "model": "Qwen/Qwen3-8B",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "plain ok"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 1,
                    "completion_tokens": 2,
                    "total_tokens": 3,
                },
            },
        )

        with patch.dict(
            "os.environ",
            {"LOCAL_LLM_BASE_URL": "http://localhost:9000/v1"},
        ):
            provider = get_provider("local")
            response = provider.make_chat_completion_request(
                messages=[{"role": "user", "content": "hello"}],
                model_id="Qwen/Qwen3-8B",
            )

        self.assertTrue(response.success)
        args, kwargs = mock_request.call_args
        self.assertEqual(args[1], "http://localhost:9000/v1/chat/completions")
        payload = json.loads(kwargs["body"].decode("utf-8"))
        self.assertEqual(payload["model"], "Qwen/Qwen3-8B")

    def test_local_provider_invalid_endpoint_slug_errors_clearly(self):
        """Malformed endpoint-bearing local model IDs fail before network I/O."""
        provider = get_provider("local")
        response = provider.make_chat_completion_request(
            messages=[{"role": "user", "content": "hello"}],
            model_id="local/127.0.0.1:18000/",
        )

        self.assertFalse(response.success)
        self.assertFalse(response.is_retryable)
        self.assertEqual(response.error_info["type"], "invalid_option")
        self.assertIn("non-empty model", response.error_info["message"])

    def test_local_provider_full_url_without_delimiter_errors_clearly(self):
        """Full URL model IDs must use :: so the model boundary is explicit."""
        provider = get_provider("local")
        response = provider.make_chat_completion_request(
            messages=[{"role": "user", "content": "hello"}],
            model_id="http://127.0.0.1:18000/v1/tiny-model",
        )

        self.assertFalse(response.success)
        self.assertFalse(response.is_retryable)
        self.assertEqual(response.error_info["type"], "invalid_option")
        self.assertIn("<base_url>::<model>", response.error_info["message"])

    def test_tinker_provider_mocked_sampling(self):
        """Test Tinker provider with mocked tinker + tinker_cookbook dependencies."""
        TinkerProvider._clear_client_cache_for_tests()
        provider = get_provider("tinker")
        self.assertIsInstance(provider, TinkerProvider)
        self.assertEqual(os.environ.get("TOKENIZERS_PARALLELISM"), "false")

        class FakeModelInput:
            def __init__(self, token_ids):
                self._token_ids = list(token_ids)

            def to_ints(self):
                return list(self._token_ids)

        class FakeRenderer:
            def __init__(self, name):
                self._name = name

            def build_generation_prompt(self, messages):
                # Ensure messages are passed through
                assert isinstance(messages, list)
                return FakeModelInput([101, 102, 103])

            def get_stop_sequences(self):
                return ["<STOP>"]

            def parse_response(self, tokens):
                return {"role": "assistant", "content": "hello from tinker"}, True

        class FakeTokenizer:
            pass

        class FakeSamplingParams:
            def __init__(self, **kwargs):
                self.kwargs = dict(kwargs)

        class FakeSampleSeq:
            def __init__(self, tokens):
                self.tokens = list(tokens)

        class FakeSampleResult:
            def __init__(self, sequences):
                self.sequences = sequences

        class FakeFuture:
            def __init__(self, result):
                self._result = result

            def result(self, timeout=None):
                return self._result

        class FakeSamplingClient:
            def __init__(self):
                self.last = None

            def sample(self, prompt, sampling_params, num_samples=1):
                self.last = {
                    "prompt": prompt,
                    "sampling_params": sampling_params,
                    "num_samples": num_samples,
                }
                return FakeFuture(FakeSampleResult([FakeSampleSeq([201, 202])]))

        class FakeServiceClient:
            def __init__(self, base_url=None):
                self.base_url = base_url
                self.created_with = None
                self._client = FakeSamplingClient()

            def create_sampling_client(self, model_path=None, base_model=None):
                self.created_with = {"model_path": model_path, "base_model": base_model}
                return self._client

        fake_tinker = types.ModuleType("tinker")
        fake_tinker.SamplingParams = FakeSamplingParams
        fake_tinker.ServiceClient = FakeServiceClient

        fake_pkg = types.ModuleType("tinker_cookbook")
        fake_renderers = types.ModuleType("tinker_cookbook.renderers")
        fake_tokenizer_utils = types.ModuleType("tinker_cookbook.tokenizer_utils")

        def _get_renderer(name, tokenizer):
            self.assertIsInstance(tokenizer, FakeTokenizer)
            return FakeRenderer(name)

        def _get_tokenizer(base_model):
            self.assertEqual(base_model, "BaseModel")
            return FakeTokenizer()

        fake_renderers.get_renderer = _get_renderer
        fake_tokenizer_utils.get_tokenizer = _get_tokenizer

        # Support `from tinker_cookbook import renderers` and `from tinker_cookbook.tokenizer_utils import get_tokenizer`
        fake_pkg.renderers = fake_renderers

        with patch.dict(
            "sys.modules",
            {
                "tinker": fake_tinker,
                "tinker_cookbook": fake_pkg,
                "tinker_cookbook.renderers": fake_renderers,
                "tinker_cookbook.tokenizer_utils": fake_tokenizer_utils,
            },
        ):
            resp = provider.make_chat_completion_request(
                messages=[{"role": "user", "content": "hi"}],
                model_id="BaseModel::qwen3::tinker://checkpoint",
                max_tokens=10,
                temperature=0.0,
                top_p=1.0,
            )

        self.assertTrue(resp.success)
        self.assertIn("content", resp.standardized_response)
        self.assertEqual(resp.standardized_response["content"], "hello from tinker")
        self.assertEqual(resp.standardized_response["provider"], "tinker")
        self.assertEqual(
            resp.standardized_response["model"], "BaseModel::qwen3::tinker://checkpoint"
        )
        self.assertEqual(resp.standardized_response["usage"]["prompt_tokens"], 3)
        self.assertEqual(resp.standardized_response["usage"]["completion_tokens"], 2)

    def test_tinker_provider_reuses_service_and_sampling_client(self):
        """Tinker has active-session limits, so provider instances share clients."""
        TinkerProvider._clear_client_cache_for_tests()
        provider = get_provider("tinker")

        class FakeModelInput:
            def to_ints(self):
                return [101]

        class FakeRenderer:
            def build_generation_prompt(self, messages):
                return FakeModelInput()

            def get_stop_sequences(self):
                return ["<STOP>"]

            def parse_response(self, tokens):
                return {"role": "assistant", "content": "ok"}, True

        class FakeTokenizer:
            pass

        class FakeSamplingParams:
            def __init__(self, **kwargs):
                self.kwargs = dict(kwargs)

        class FakeSampleSeq:
            tokens = [201]

        class FakeSampleResult:
            sequences = [FakeSampleSeq()]

        class FakeFuture:
            def result(self, timeout=None):
                return FakeSampleResult()

        class FakeSamplingClient:
            sample_calls = 0

            def sample(self, prompt, sampling_params, num_samples=1):
                type(self).sample_calls += 1
                return FakeFuture()

        class FakeServiceClient:
            init_calls = 0
            create_sampling_calls = 0

            def __init__(self, base_url=None):
                type(self).init_calls += 1

            def create_sampling_client(self, model_path=None, base_model=None):
                type(self).create_sampling_calls += 1
                return FakeSamplingClient()

        fake_tinker = types.ModuleType("tinker")
        fake_tinker.SamplingParams = FakeSamplingParams
        fake_tinker.ServiceClient = FakeServiceClient

        fake_pkg = types.ModuleType("tinker_cookbook")
        fake_renderers = types.ModuleType("tinker_cookbook.renderers")
        fake_tokenizer_utils = types.ModuleType("tinker_cookbook.tokenizer_utils")
        fake_renderers.get_renderer = lambda name, tokenizer: FakeRenderer()
        fake_tokenizer_utils.get_tokenizer = lambda base_model: FakeTokenizer()
        fake_pkg.renderers = fake_renderers

        with patch.dict(
            "sys.modules",
            {
                "tinker": fake_tinker,
                "tinker_cookbook": fake_pkg,
                "tinker_cookbook.renderers": fake_renderers,
                "tinker_cookbook.tokenizer_utils": fake_tokenizer_utils,
            },
        ):
            for _ in range(2):
                resp = provider.make_chat_completion_request(
                    messages=[{"role": "user", "content": "hi"}],
                    model_id="BaseModel",
                    renderer="role_colon",
                    max_tokens=10,
                )
                self.assertTrue(resp.success)

        self.assertEqual(FakeServiceClient.init_calls, 1)
        self.assertEqual(FakeServiceClient.create_sampling_calls, 1)
        self.assertEqual(FakeSamplingClient.sample_calls, 2)
        TinkerProvider._clear_client_cache_for_tests()

    def _mocked_tinker_request(
        self, fake_renderer, tokens, model_id="BaseModel", **options
    ):
        TinkerProvider._clear_client_cache_for_tests()
        provider = get_provider("tinker")

        class FakeModelInput:
            def __init__(self, token_ids):
                self._token_ids = list(token_ids)

            def to_ints(self):
                return list(self._token_ids)

        class FakeTokenizer:
            pass

        class FakeSamplingParams:
            def __init__(self, **kwargs):
                self.kwargs = dict(kwargs)

        class FakeSampleSeq:
            def __init__(self, token_ids):
                self.tokens = list(token_ids)

        class FakeSampleResult:
            def __init__(self, sequences):
                self.sequences = sequences

        class FakeFuture:
            def result(self, timeout=None):
                return FakeSampleResult([FakeSampleSeq(tokens)])

        class FakeSamplingClient:
            def sample(self, prompt, sampling_params, num_samples=1):
                return FakeFuture()

        class FakeServiceClient:
            def __init__(self, base_url=None):
                self.base_url = base_url

            def create_sampling_client(self, model_path=None, base_model=None):
                return FakeSamplingClient()

        fake_tinker = types.ModuleType("tinker")
        fake_tinker.SamplingParams = FakeSamplingParams
        fake_tinker.ServiceClient = FakeServiceClient

        fake_pkg = types.ModuleType("tinker_cookbook")
        fake_renderers = types.ModuleType("tinker_cookbook.renderers")
        fake_tokenizer_utils = types.ModuleType("tinker_cookbook.tokenizer_utils")
        fake_renderers.get_renderer = lambda name, tokenizer: fake_renderer
        fake_tokenizer_utils.get_tokenizer = lambda base_model: FakeTokenizer()
        fake_pkg.renderers = fake_renderers

        with patch.dict(
            "sys.modules",
            {
                "tinker": fake_tinker,
                "tinker_cookbook": fake_pkg,
                "tinker_cookbook.renderers": fake_renderers,
                "tinker_cookbook.tokenizer_utils": fake_tokenizer_utils,
            },
        ):
            return provider.make_chat_completion_request(
                messages=[{"role": "user", "content": "hi"}],
                model_id=model_id,
                **options,
            )

    def test_tinker_provider_passes_reasoning_effort_to_renderer(self):
        captured = {}

        class FakeModelInput:
            def to_ints(self):
                return [101, 102, 103]

        class FakeRenderer:
            def build_generation_prompt(self, messages, effort=0.9):
                captured["effort"] = effort
                return FakeModelInput()

            def get_stop_sequences(self):
                return ["<STOP>"]

            def parse_response(self, tokens):
                return {"role": "assistant", "content": "ok"}, True

        resp = self._mocked_tinker_request(
            FakeRenderer(),
            tokens=[201, 202],
            renderer="tml_v0",
            reasoning={"enabled": False},
            max_tokens=10,
        )

        self.assertTrue(resp.success)
        self.assertEqual(captured["effort"], 0.0)

    def test_tinker_provider_malformed_at_token_cap_is_length(self):
        class FakeModelInput:
            def to_ints(self):
                return [101]

        class FakeTermination:
            value = "malformed"

        class FakeRenderer:
            def build_generation_prompt(self, messages):
                return FakeModelInput()

            def get_stop_sequences(self):
                return ["<STOP>"]

            def parse_response(self, tokens):
                return {"role": "assistant", "content": "partial"}, FakeTermination()

        resp = self._mocked_tinker_request(
            FakeRenderer(),
            tokens=list(range(10)),
            max_tokens=10,
        )

        self.assertTrue(resp.success)
        self.assertEqual(resp.standardized_response["finish_reason"], "length")
        self.assertEqual(resp.standardized_response["native_finish_reason"], "malformed")
        self.assertEqual(
            resp.standardized_response["normalization_evidence"]["finish_reason"],
            {
                "source": "renderer.parse_response[1]",
                "value": "malformed",
                "normalized": "length",
            },
        )
        self.assertEqual(
            resp.raw_provider_response["tinker"]["parse_termination"], "malformed"
        )

    def test_tinker_provider_malformed_below_token_cap_is_error(self):
        class FakeModelInput:
            def to_ints(self):
                return [101]

        class FakeTermination:
            name = "MALFORMED"

        class FakeRenderer:
            def build_generation_prompt(self, messages):
                return FakeModelInput()

            def get_stop_sequences(self):
                return ["<STOP>"]

            def parse_response(self, tokens):
                return {"role": "assistant", "content": "bad"}, FakeTermination()

        resp = self._mocked_tinker_request(
            FakeRenderer(),
            tokens=[201, 202],
            max_tokens=10,
        )

        self.assertFalse(resp.success)
        self.assertFalse(resp.is_retryable)
        self.assertEqual(resp.error_info["type"], "provider_error")
        self.assertEqual(resp.error_info["parse_termination"], "MALFORMED")

    def test_tinker_provider_requires_base_model_for_raw_path(self):
        provider = get_provider("tinker")

        fake_tinker = types.ModuleType("tinker")
        fake_tinker.SamplingParams = object
        fake_tinker.ServiceClient = object

        fake_pkg = types.ModuleType("tinker_cookbook")
        fake_renderers = types.ModuleType("tinker_cookbook.renderers")
        fake_tokenizer_utils = types.ModuleType("tinker_cookbook.tokenizer_utils")
        fake_pkg.renderers = fake_renderers

        fake_tokenizer_utils.get_tokenizer = lambda _: None
        fake_renderers.get_renderer = lambda **_: None

        with patch.dict(
            "sys.modules",
            {
                "tinker": fake_tinker,
                "tinker_cookbook": fake_pkg,
                "tinker_cookbook.renderers": fake_renderers,
                "tinker_cookbook.tokenizer_utils": fake_tokenizer_utils,
            },
        ):
            resp = provider.make_chat_completion_request(
                messages=[{"role": "user", "content": "hi"}],
                model_id="tinker://checkpoint",
            )

        self.assertFalse(resp.success)
        self.assertIn("base_model", (resp.error_info or {}).get("message", ""))

    def test_api_key_retrieval(self):
        """Test API key retrieval"""
        # Test each provider gets its key correctly
        openai_provider = get_provider("openai")
        self.assertEqual(openai_provider.get_api_key(), "mock-openai-key")

        moonshot_provider = get_provider("moonshot")
        self.assertEqual(moonshot_provider.get_api_key(), "mock-moonshot-key")

        google_agent_platform_provider = get_provider("google_agent_platform")
        self.assertEqual(
            google_agent_platform_provider.get_api_key(),
            "mock-google-agent-platform-key",
        )

        # Test missing API key with a fresh provider instance
        with patch.dict("os.environ", {"OPENAI_API_KEY": ""}):
            # Create a fresh provider instance to avoid cached keys
            fresh_provider = OpenAIProvider()
            with self.assertRaises(ValueError):
                fresh_provider.get_api_key()

    @patch("urllib3.PoolManager.request")
    def test_google_agent_platform_successful_request(self, mock_request):
        """Test successful Agent Platform OpenAI-compatible request."""

        class U3Resp:
            def __init__(self, status, data):
                self.status = status
                self.data = json.dumps(data).encode("utf-8")

        mock_request.return_value = U3Resp(
            200,
            {
                "id": "agent-platform-123",
                "object": "chat.completion",
                "created": 1677858242,
                "model": "xai/grok-4.1-fast-non-reasoning",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "ok"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 676,
                    "completion_tokens": 1,
                    "completion_tokens_details": {"reasoning_tokens": 0},
                    "total_tokens": 677,
                },
            },
        )

        provider = get_provider("google_agent_platform")
        response = provider.make_chat_completion_request(
            messages=[{"role": "user", "content": "Reply with exactly: ok"}],
            model_id="xai/grok-4.1-fast-non-reasoning",
        )

        self.assertTrue(response.success)
        self.assertEqual(response.standardized_response["content"], "ok")
        self.assertEqual(
            response.standardized_response["model"],
            "xai/grok-4.1-fast-non-reasoning",
        )
        self.assertEqual(
            response.standardized_response["provider"], "google_agent_platform"
        )

        _, url = mock_request.call_args.args[:2]
        headers = mock_request.call_args.kwargs["headers"]
        self.assertEqual(
            url,
            "https://aiplatform.googleapis.com/v1/projects/mock-project/locations/global/endpoints/openapi/chat/completions",
        )
        self.assertEqual(
            headers["x-goog-api-key"], "mock-google-agent-platform-key"
        )
        self.assertNotIn("Authorization", headers)

    def test_google_agent_platform_requires_project_id(self):
        """Agent Platform provider requires its project env var."""

        with patch.dict("os.environ", {"GOOGLE_AGENT_PLATFORM_PROJECT_ID": ""}):
            provider = get_provider("google_agent_platform")
            response = provider.make_chat_completion_request(
                messages=[{"role": "user", "content": "Hi"}],
                model_id="xai/grok-4.1-fast-non-reasoning",
            )

        self.assertFalse(response.success)
        self.assertIn(
            "GOOGLE_AGENT_PLATFORM_PROJECT_ID",
            (response.error_info or {}).get("message", ""),
        )

    @patch("urllib3.PoolManager.request")
    def test_xai_successful_request(self, mock_request):
        """Test successful X.AI request (OpenAI-compatible)"""

        # Mock the response
        class U3Resp:
            def __init__(self, status, data):
                self.status = status
                self.data = json.dumps(data).encode("utf-8")

        mock_response = U3Resp(
            200,
            {
                "id": "chatcmpl-xai-123",
                "object": "chat.completion",
                "created": 1677858242,
                "model": "grok-2-latest",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "Hello from X.AI"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 5,
                    "completion_tokens": 5,
                    "total_tokens": 10,
                },
            },
        )
        mock_request.return_value = mock_response

        provider = get_provider("xai")
        response = provider.make_chat_completion_request(
            messages=[{"role": "user", "content": "Hi"}], model_id="grok-2-latest"
        )

        self.assertTrue(response.success)
        self.assertEqual(response.standardized_response["content"], "Hello from X.AI")
        self.assertEqual(response.standardized_response["model"], "grok-2-latest")
        self.assertEqual(response.standardized_response["provider"], "xai")

    @patch("urllib3.PoolManager.request")
    def test_moonshot_successful_request(self, mock_request):
        """Test successful Moonshot request (OpenAI-compatible)"""

        class U3Resp:
            def __init__(self, status, data):
                self.status = status
                self.data = json.dumps(data).encode("utf-8")

        mock_response = U3Resp(
            200,
            {
                "id": "chatcmpl-moonshot-123",
                "object": "chat.completion",
                "created": 1677858242,
                "model": "moonshot-v1",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "Hello from Moonshot",
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 4,
                    "completion_tokens": 6,
                    "total_tokens": 10,
                },
            },
        )
        mock_request.return_value = mock_response

        provider = get_provider("moonshot")
        response = provider.make_chat_completion_request(
            messages=[{"role": "user", "content": "Hi"}], model_id="moonshot-v1"
        )

        self.assertTrue(response.success)
        self.assertEqual(
            response.standardized_response["content"], "Hello from Moonshot"
        )
        self.assertEqual(response.standardized_response["model"], "moonshot-v1")
        self.assertEqual(response.standardized_response["provider"], "moonshot")

    @patch("urllib3.PoolManager.request")
    def test_tngtech_successful_request(self, mock_request):
        """Test successful TNGTech request"""

        # Mock the response
        class U3Resp:
            def __init__(self, status, data):
                self.status = status
                self.data = json.dumps(data).encode("utf-8")

        mock_response = U3Resp(
            200,
            {
                "id": "chatcmpl-123",
                "object": "chat.completion",
                "created": 1677858242,
                "model": "gpt-4o-2024-08-06",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "This is a test response.",
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 20,
                    "total_tokens": 30,
                },
            },
        )
        mock_request.return_value = mock_response

        # Make the request
        provider = get_provider("tngtech")
        response = provider.make_chat_completion_request(
            messages=[{"role": "user", "content": "Test message"}],
            model_id="gpt-4o-2024-08-06",
        )

        # Verify the response
        self.assertTrue(response.success)
        self.assertEqual(
            response.standardized_response["content"], "This is a test response."
        )
        self.assertEqual(response.standardized_response["model"], "gpt-4o-2024-08-06")
        self.assertEqual(response.standardized_response["provider"], "tngtech")

    @patch("urllib3.PoolManager.request")
    def test_openai_successful_request(self, mock_request):
        """Test successful OpenAI request"""

        # Mock the response
        class U3Resp:
            def __init__(self, status, data):
                self.status = status
                self.data = json.dumps(data).encode("utf-8")

        mock_response = U3Resp(
            200,
            {
                "id": "chatcmpl-123",
                "object": "chat.completion",
                "created": 1677858242,
                "model": "gpt-4o-2024-08-06",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "This is a test response.",
                        },
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 20,
                    "total_tokens": 30,
                },
            },
        )
        mock_request.return_value = mock_response

        # Make the request
        provider = get_provider("openai")
        response = provider.make_chat_completion_request(
            messages=[{"role": "user", "content": "Test message"}],
            model_id="gpt-4o-2024-08-06",
        )

        # Verify the response
        self.assertTrue(response.success)
        self.assertEqual(
            response.standardized_response["content"], "This is a test response."
        )
        self.assertEqual(response.standardized_response["model"], "gpt-4o-2024-08-06")
        self.assertEqual(response.standardized_response["provider"], "openai")

    @patch("urllib3.PoolManager.request")
    def test_openai_error_request(self, mock_request):
        """Test OpenAI request with error"""

        # Mock the error response
        class U3Resp:
            def __init__(self, status, data):
                self.status = status
                self.data = json.dumps(data).encode("utf-8")

        mock_response = U3Resp(
            400,
            {
                "error": {
                    "message": "Invalid request",
                    "type": "invalid_request_error",
                    "code": "invalid_api_key",
                }
            },
        )
        mock_request.return_value = mock_response

        # Make the request
        provider = get_provider("openai")
        response = provider.make_chat_completion_request(
            messages=[{"role": "user", "content": "Test message"}],
            model_id="gpt-4o-2024-08-06",
        )

        # Verify the response
        self.assertFalse(response.success)
        self.assertFalse(response.is_retryable)  # Client errors are not retryable
        self.assertEqual(response.error_info["type"], "api_error")
        self.assertEqual(response.error_info["status_code"], 400)

    @patch("urllib3.PoolManager.request")
    def test_openai_null_content_returns_error(self, mock_request):
        """If provider returns null content, treat as non-retryable error."""

        class U3Resp:
            def __init__(self, status, data):
                self.status = status
                self.data = json.dumps(data).encode("utf-8")

        # Simulate a 200 response with choices but message.content is null
        mock_response = U3Resp(
            200,
            {
                "id": "chatcmpl-123",
                "object": "chat.completion",
                "created": 1677858242,
                "model": "gpt-4o-2024-08-06",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": None},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 1,
                    "completion_tokens": 1,
                    "total_tokens": 2,
                },
            },
        )
        mock_request.return_value = mock_response

        provider = get_provider("openai")
        res = provider.make_chat_completion_request(
            messages=[{"role": "user", "content": "Hi"}], model_id="gpt-4o-2024-08-06"
        )

        self.assertFalse(res.success)
        self.assertEqual(res.error_info.get("type"), "content_filter")
        self.assertIn("no content", res.error_info.get("message", "").lower())

    @patch("urllib3.PoolManager.request")
    def test_openai_network_error(self, mock_request):
        """Test OpenAI request with network error"""
        # Mock a network error
        mock_request.side_effect = Exception("Connection refused")

        # Make the request
        provider = get_provider("openai")
        response = provider.make_chat_completion_request(
            messages=[{"role": "user", "content": "Test message"}],
            model_id="gpt-4o-2024-08-06",
        )

        # Verify the response
        self.assertFalse(response.success)
        self.assertTrue(response.is_retryable)  # Network errors are retryable
        self.assertEqual(response.error_info["type"], "network_error")

    @patch("urllib3.PoolManager.request")
    def test_openai_timeout_error(self, mock_request):
        """Test OpenAI request with timeout"""
        # Mock a timeout
        from urllib3 import exceptions as u3e

        mock_request.side_effect = u3e.ReadTimeoutError(
            None, "https://api.openai.com/v1/chat/completions", "Request timed out"
        )

        # Make the request
        provider = get_provider("openai")
        response = provider.make_chat_completion_request(
            messages=[{"role": "user", "content": "Test message"}],
            model_id="gpt-4o-2024-08-06",
        )

        # Verify the response
        self.assertFalse(response.success)
        self.assertTrue(response.is_retryable)  # Timeouts are retryable
        self.assertEqual(response.error_info["type"], "timeout")

    @patch("urllib3.PoolManager.request")
    def test_openai_http200_top_level_error_is_failure(self, mock_request):
        class U3Resp:
            def __init__(self, status, data):
                self.status = status
                self.data = json.dumps(data).encode("utf-8")

        mock_response = U3Resp(
            200, {"error": {"message": "Bad request in body", "code": 123}}
        )
        mock_request.return_value = mock_response

        provider = get_provider("openai")
        res = provider.make_chat_completion_request(
            messages=[{"role": "user", "content": "Hi"}], model_id="gpt-4o-2024-08-06"
        )

        self.assertFalse(res.success)
        self.assertEqual(res.error_info.get("type"), "api_error")
        self.assertIn("Bad request", res.error_info.get("message", ""))

    @patch("urllib3.PoolManager.request")
    def test_openai_style_customizable_subclass(self, mock_request):
        """Ensure subclasses can override headers and defaults."""

        class DemoProvider(OpenAIStyleProvider):
            api_base = "https://example.test/v1"
            api_key_env_var = "DEMO_API_KEY"
            provider_name = "demo"
            default_max_tokens = 77

            def _build_request_headers(self):
                headers = super()._build_request_headers()
                headers["X-Custom"] = "demo"
                return headers

        class U3Resp:
            def __init__(self, status, data):
                self.status = status
                self.data = json.dumps(data).encode("utf-8")

        mock_response = U3Resp(
            200,
            {
                "id": "chatcmpl-demo-1",
                "object": "chat.completion",
                "created": 123,
                "model": "demo-model",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "demo reply"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 1,
                    "completion_tokens": 1,
                    "total_tokens": 2,
                },
            },
        )
        mock_request.return_value = mock_response

        with patch.dict("os.environ", {"DEMO_API_KEY": "demo-key"}):
            provider = DemoProvider()
            response = provider.make_chat_completion_request(
                messages=[{"role": "user", "content": "hello"}],
                model_id="demo-model",
            )

        self.assertTrue(response.success)
        self.assertEqual(response.standardized_response["content"], "demo reply")
        self.assertEqual(response.standardized_response["provider"], "demo")

        args, kwargs = mock_request.call_args
        # args[0] is method, args[1] is URL
        self.assertEqual(args[0], "POST")
        self.assertEqual(args[1], "https://example.test/v1/chat/completions")
        self.assertEqual(kwargs["headers"]["X-Custom"], "demo")

        payload = json.loads(kwargs["body"].decode("utf-8"))
        self.assertEqual(payload["max_tokens"], 77)
        self.assertEqual(payload["model"], "demo-model")

    @patch("urllib3.PoolManager.request")
    def test_openrouter_provider_filtering(self, mock_request):
        """Test OpenRouter provider filtering"""

        # Mock the response
        class U3Resp:
            def __init__(self, status, data):
                self.status = status
                self.data = json.dumps(data).encode("utf-8")

        mock_response = U3Resp(
            200,
            {
                "id": "chatcmpl-123",
                "object": "chat.completion",
                "created": 1677858242,
                "model": "openai/gpt-4o-2024-08-06",
                "_provider_used": "openai",
                "choices": [
                    {
                        "index": 0,
                        "message": {
                            "role": "assistant",
                            "content": "This is a test response.",
                        },
                        "finish_reason": "stop",
                        "native_finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 20,
                    "total_tokens": 30,
                },
            },
        )
        mock_request.return_value = mock_response

        # Make the request with allow_list
        provider = get_provider("openrouter")
        response = provider.make_chat_completion_request(
            messages=[{"role": "user", "content": "Test message"}],
            model_id="openai/gpt-4o-2024-08-06",
            allow_list=["openai"],
        )
        self.assertEqual(response.standardized_response["finish_reason"], "stop")
        self.assertEqual(
            response.standardized_response["native_finish_reason"], "stop"
        )
        self.assertEqual(
            response.standardized_response["normalization_evidence"][
                "native_finish_reason"
            ],
            {
                "source": "choices[0].native_finish_reason",
                "value": "stop",
                "normalized": "stop",
            },
        )

        # Check that the request was made with the right parameters
        args, kwargs = mock_request.call_args
        data = json.loads(kwargs["body"].decode("utf-8"))
        self.assertIn("provider", data)
        self.assertIn("order", data["provider"])
        self.assertEqual(data["provider"]["order"], ["openai"])
        self.assertFalse(data["provider"]["allow_fallbacks"])

        # Make the request with ignore_list
        provider.make_chat_completion_request(
            messages=[{"role": "user", "content": "Test message"}],
            model_id="openai/gpt-4o-2024-08-06",
            ignore_list=["deepinfra"],
        )

        # Check that the request was made with the right parameters
        args, kwargs = mock_request.call_args
        data = json.loads(kwargs["body"].decode("utf-8"))
        self.assertIn("provider", data)
        self.assertIn("ignore", data["provider"])
        self.assertEqual(data["provider"]["ignore"], ["deepinfra"])

    @patch("urllib3.PoolManager.request")
    def test_openrouter_anthropic_messages_request(self, mock_request):
        """OpenRouter can call /messages and preserve native response shape."""

        class U3Resp:
            def __init__(self, status, data):
                self.status = status
                self.data = json.dumps(data).encode("utf-8")

        raw_response = {
            "id": "msg_123",
            "type": "message",
            "role": "assistant",
            "model": "anthropic/claude-opus-4.7",
            "content": [
                {
                    "type": "thinking",
                    "thinking": "internal notes",
                    "signature": "sig_123",
                },
                {"type": "text", "text": "Final answer."},
                {"type": "redacted_thinking", "data": "encrypted_blob"},
            ],
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": 11, "output_tokens": 22},
        }
        mock_request.return_value = U3Resp(200, raw_response)

        provider = get_provider("openrouter")
        response = provider.make_request(
            messages=[
                {"role": "system", "content": "System A"},
                {"role": "system", "content": "System B"},
                {"role": "user", "content": "Test message"},
            ],
            model_id="anthropic/claude-opus-4.7",
            request_format="anthropic_messages",
            max_tokens=123,
            thinking={"type": "adaptive"},
            output_config={"effort": "high"},
            allow_list=["anthropic"],
        )

        args, kwargs = mock_request.call_args
        self.assertEqual(args[0], "POST")
        self.assertTrue(args[1].endswith("/messages"))
        data = json.loads(kwargs["body"].decode("utf-8"))
        self.assertEqual(data["model"], "anthropic/claude-opus-4.7")
        self.assertEqual(data["messages"], [{"role": "user", "content": "Test message"}])
        self.assertEqual(data["system"], "System A\n\nSystem B")
        self.assertEqual(data["max_tokens"], 123)
        self.assertEqual(data["thinking"], {"type": "adaptive"})
        self.assertEqual(data["output_config"], {"effort": "high"})
        self.assertEqual(data["provider"]["order"], ["anthropic"])
        self.assertFalse(data["provider"]["allow_fallbacks"])

        self.assertTrue(response.success)
        self.assertEqual(response.request_format, "anthropic_messages")
        self.assertEqual(response.raw_response_format, "openrouter.anthropic_messages")
        self.assertEqual(response.raw_provider_response, raw_response)
        self.assertEqual(response.standardized_response["content"], "Final answer.")
        self.assertEqual(response.standardized_response["finish_reason"], "end_turn")
        self.assertEqual(response.standardized_response["usage"]["prompt_tokens"], 11)
        self.assertEqual(response.standardized_response["usage"]["completion_tokens"], 22)
        self.assertEqual(response.standardized_response["usage"]["total_tokens"], 33)
        self.assertEqual(response.standardized_response["reasoning"], "internal notes")
        self.assertEqual(
            [d["type"] for d in response.standardized_response["reasoning_details"]],
            ["reasoning.text", "reasoning.encrypted"],
        )

    @patch("urllib3.PoolManager.request")
    def test_openrouter_anthropic_messages_provider_ignore(self, mock_request):
        """Provider routing options also work on /messages requests."""

        class U3Resp:
            def __init__(self, status, data):
                self.status = status
                self.data = json.dumps(data).encode("utf-8")

        mock_request.return_value = U3Resp(
            200,
            {
                "id": "msg_123",
                "role": "assistant",
                "model": "anthropic/claude-opus-4.7",
                "content": [{"type": "text", "text": "ok"}],
                "stop_reason": "end_turn",
                "usage": {},
            },
        )

        provider = get_provider("openrouter")
        provider.make_request(
            messages=[{"role": "user", "content": "Test message"}],
            model_id="anthropic/claude-opus-4.7",
            request_format="anthropic_messages",
            ignore_list=["deepinfra"],
        )

        data = json.loads(mock_request.call_args.kwargs["body"].decode("utf-8"))
        self.assertEqual(data["provider"]["ignore"], ["deepinfra"])

    def test_openrouter_anthropic_messages_rejects_streaming(self):
        provider = get_provider("openrouter")
        response = provider.make_request(
            messages=[{"role": "user", "content": "Test message"}],
            model_id="anthropic/claude-opus-4.7",
            request_format="anthropic_messages",
            transport="stream",
        )

        self.assertFalse(response.success)
        self.assertEqual(response.error_info["type"], "invalid_option")
        self.assertEqual(response.request_format, "anthropic_messages")
        self.assertEqual(response.raw_response_format, "llm_client.error")

    def test_openrouter_unknown_request_format(self):
        provider = get_provider("openrouter")
        response = provider.make_request(
            messages=[{"role": "user", "content": "Test message"}],
            model_id="test-model",
            request_format="bedrock_converse",
        )

        self.assertFalse(response.success)
        self.assertEqual(response.error_info["type"], "invalid_option")
        self.assertEqual(response.request_format, "bedrock_converse")
        self.assertEqual(response.raw_response_format, "llm_client.error")

    @patch("urllib3.PoolManager.request")
    def test_google_request(self, mock_request):
        """Test Google provider request"""

        # Mock the response
        class U3Resp:
            def __init__(self, status, data):
                self.status = status
                self.data = json.dumps(data).encode("utf-8")

        mock_response = U3Resp(
            200,
            {
                "candidates": [
                    {
                        "content": {
                            "parts": [{"text": "This is a test response from Google."}],
                            "role": "model",
                        },
                        "finishReason": "STOP",
                        "safetyRatings": [],
                    }
                ],
                "promptFeedback": {"safetyRatings": []},
                "modelVersion": "gemini-1.5-pro",
                "usageMetadata": {
                    "promptTokenCount": 10,
                    "candidatesTokenCount": 20,
                    "totalTokenCount": 30,
                },
            },
        )
        mock_request.return_value = mock_response

        # Make the request
        provider = get_provider("google")
        response = provider.make_chat_completion_request(
            messages=[{"role": "user", "content": "Test message"}],
            model_id="gemini-1.5-pro",
        )

        # Verify the response
        self.assertTrue(response.success)
        self.assertEqual(
            response.standardized_response["content"],
            "This is a test response from Google.",
        )
        self.assertEqual(response.standardized_response["model"], "gemini-1.5-pro")
        self.assertEqual(response.standardized_response["provider"], "google")
        self.assertEqual(
            response.standardized_response["finish_reason"], "stop"
        )  # Should be standardized
        self.assertEqual(response.standardized_response["native_finish_reason"], "STOP")
        self.assertEqual(
            response.standardized_response["normalization_evidence"]["finish_reason"],
            {
                "source": "candidates[0].finishReason",
                "value": "STOP",
                "normalized": "stop",
            },
        )

    @patch("urllib3.PoolManager.request")
    def test_google_content_filter(self, mock_request):
        """Test Google content filter handling"""

        # Mock the content filter response
        class U3Resp:
            def __init__(self, status, data):
                self.status = status
                self.data = json.dumps(data).encode("utf-8")

        mock_response = U3Resp(
            200,
            {
                "candidates": [
                    {
                        "content": {
                            "parts": [{"text": "Partial response before filtering."}],
                            "role": "model",
                        },
                        "finishReason": "SAFETY",
                        "safetyRatings": [
                            {
                                "category": "HARM_CATEGORY_DANGEROUS_CONTENT",
                                "probability": "HIGH",
                            }
                        ],
                    }
                ],
                "promptFeedback": {"safetyRatings": []},
            },
        )
        mock_request.return_value = mock_response

        # Make the request
        provider = get_provider("google")
        response = provider.make_chat_completion_request(
            messages=[{"role": "user", "content": "Generate harmful content"}],
            model_id="gemini-1.5-pro",
        )

        # Verify the response
        self.assertFalse(response.success)
        self.assertFalse(
            response.is_retryable
        )  # Content filter errors are not retryable
        self.assertEqual(response.error_info["type"], "content_filter")
        self.assertIn("SAFETY", response.error_info["message"])
        self.assertEqual(response.error_info["finish_reason"], "content_filter")
        self.assertEqual(response.error_info["native_finish_reason"], "SAFETY")
        self.assertEqual(
            response.error_info["normalization_evidence"]["finish_reason"],
            {
                "source": "candidates[0].finishReason",
                "value": "SAFETY",
                "normalized": "content_filter",
            },
        )

    @patch("urllib3.PoolManager.request")
    def test_google_recitation_is_content_filter_with_evidence(self, mock_request):
        """Google RECITATION is a non-retryable content filter with raw evidence."""

        class U3Resp:
            def __init__(self, status, data):
                self.status = status
                self.data = json.dumps(data).encode("utf-8")

        mock_request.return_value = U3Resp(
            200,
            {
                "candidates": [
                    {
                        "content": {},
                        "finishReason": "RECITATION",
                        "finishMessage": (
                            "The generated content was filtered because it may "
                            "contain material that resembles existing copyrighted works."
                        ),
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 20,
                    "candidatesTokenCount": 5,
                    "totalTokenCount": 25,
                },
            },
        )

        provider = get_provider("google")
        response = provider.make_chat_completion_request(
            messages=[{"role": "user", "content": "Quote a long passage"}],
            model_id="gemini-1.5-pro",
        )

        self.assertFalse(response.success)
        self.assertFalse(response.is_retryable)
        self.assertEqual(response.error_info["type"], "content_filter")
        self.assertEqual(response.error_info["finish_reason"], "content_filter")
        self.assertEqual(response.error_info["native_finish_reason"], "RECITATION")
        self.assertEqual(
            response.error_info["normalization_evidence"]["finish_reason"],
            {
                "source": "candidates[0].finishReason",
                "value": "RECITATION",
                "normalized": "content_filter",
            },
        )

    @patch("urllib3.PoolManager.request")
    def test_google_prompt_blocked(self, mock_request):
        """Test Google prompt blocked handling"""

        # Mock the prompt blocked response
        class U3Resp:
            def __init__(self, status, data):
                self.status = status
                self.data = json.dumps(data).encode("utf-8")

        mock_response = U3Resp(
            200,
            {
                "promptFeedback": {
                    "blockReason": "SAFETY",
                    "safetyRatings": [
                        {
                            "category": "HARM_CATEGORY_DANGEROUS_CONTENT",
                            "probability": "HIGH",
                        }
                    ],
                }
            },
        )
        mock_request.return_value = mock_response

        # Make the request
        provider = get_provider("google")
        response = provider.make_chat_completion_request(
            messages=[{"role": "user", "content": "Generate harmful content"}],
            model_id="gemini-1.5-pro",
        )

        # Verify the response
        self.assertFalse(response.success)
        self.assertFalse(response.is_retryable)  # Prompt blocks are not retryable
        self.assertEqual(response.error_info["type"], "content_filter")
        self.assertIn("Prompt blocked", response.error_info["message"])
        self.assertEqual(
            response.error_info["normalization_evidence"]["prompt_block"],
            {
                "source": "promptFeedback.blockReason",
                "value": "SAFETY",
                "normalized": "content_filter",
            },
        )

    def test_openrouter_provider_methods(self):
        """Test OpenRouter provider-specific methods"""
        provider = get_provider("openrouter")

        # Test get_available_providers with mocked response
        with patch("urllib3.PoolManager.request") as mock_request:

            class U3Resp:
                def __init__(self, status, data):
                    self.status = status
                    self.data = json.dumps(data).encode("utf-8")

            mock_response = U3Resp(
                200,
                {
                    "data": [
                        {"provider_name": "openai"},
                        {"provider_name": "anthropic"},
                        {"provider_name": "openai"},  # Duplicate to test deduplication
                    ]
                },
            )
            mock_request.return_value = mock_response

            providers = provider.get_available_providers("openai/gpt-4o-2024-08-06")
            self.assertEqual(sorted(providers), ["anthropic", "openai"])

        # Test is_model_available with mocked response
        with patch.object(provider, "get_available_providers") as mock_get_providers:
            # Test available
            mock_get_providers.return_value = ["openai", "anthropic"]
            self.assertTrue(provider.is_model_available("openai/gpt-4o-2024-08-06"))

            # Test not available
            mock_get_providers.return_value = []
            self.assertFalse(provider.is_model_available("openai/gpt-4o-2024-08-06"))

    @patch("urllib3.PoolManager.request")
    def test_openrouter_http200_top_level_error_is_failure(self, mock_request):
        class U3Resp:
            def __init__(self, status, data):
                self.status = status
                self.data = json.dumps(data).encode("utf-8")

        mock_response = U3Resp(200, {"error": {"message": "No endpoints found"}})
        mock_request.return_value = mock_response

        provider = get_provider("openrouter")
        res = provider.make_chat_completion_request(
            messages=[{"role": "user", "content": "Hi"}], model_id="openai/gpt-4o-mini"
        )

        self.assertFalse(res.success)
        self.assertEqual(res.error_info.get("type"), "api_error")
        self.assertIn("endpoints", res.error_info.get("message", ""))


class TestLLMResponse(unittest.TestCase):
    """Tests for the LLMResponse class"""

    def test_llm_response_creation(self):
        """Test creating an LLMResponse object"""
        # Test successful response
        successful_response = LLMResponse(
            success=True,
            standardized_response={"content": "Test response"},
            raw_provider_response={
                "choices": [{"message": {"content": "Test response"}}]
            },
            request_format="chat_completions",
            raw_response_format="openrouter.chat_completions",
            context={"test_id": "123"},
        )

        self.assertTrue(successful_response.success)
        self.assertEqual(
            successful_response.standardized_response["content"], "Test response"
        )
        self.assertEqual(successful_response.request_format, "chat_completions")
        self.assertEqual(
            successful_response.raw_response_format, "openrouter.chat_completions"
        )
        self.assertEqual(successful_response.context["test_id"], "123")

        # Test error response
        error_response = LLMResponse(
            success=False,
            error_info={"type": "api_error", "message": "Invalid API key"},
            raw_provider_response={"error": {"message": "Invalid API key"}},
            is_retryable=False,
            context={"test_id": "456"},
        )

        self.assertFalse(error_response.success)
        self.assertEqual(error_response.error_info["type"], "api_error")
        self.assertEqual(error_response.error_info["message"], "Invalid API key")
        self.assertFalse(error_response.is_retryable)
        self.assertEqual(error_response.context["test_id"], "456")


if __name__ == "__main__":
    unittest.main()
