import httpx
import pytest

from src.clients import OllamaEmbedder, OllamaError, OllamaLLM


def _client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_embedder_sends_prefixed_batch_and_parses_vectors():
    seen = {}

    def handler(request):
        seen["body"] = request.read().decode()
        seen["path"] = request.url.path
        return httpx.Response(200, json={"embeddings": [[1.0, 0.0], [0.0, 1.0]]})

    emb = OllamaEmbedder("nomic-embed-text", client=_client(handler))
    vectors = emb.embed_documents(["one", "two"])
    assert seen["path"] == "/api/embed" and vectors.shape == (2, 2)
    assert "nomic-embed-text" in seen["body"]


def test_llm_strips_thinking_blocks_and_sets_options():
    seen = {}

    def handler(request):
        seen["body"] = request.read().decode()
        return httpx.Response(200, json={"message": {"content": "<think>hmm</think>The answer."}})

    llm = OllamaLLM("llama3.2:3b", client=_client(handler))
    assert llm.generate("sys", "user") == "The answer."
    assert '"num_ctx"' in seen["body"] and '"temperature":0' in seen["body"].replace(" ", "")


def test_missing_model_gives_a_helpful_message():
    llm = OllamaLLM("nope:1b", client=_client(lambda r: httpx.Response(404, json={"error": "x"})))
    with pytest.raises(OllamaError, match="ollama pull nope:1b"):
        llm.generate("s", "u")


def test_ollama_not_running_gives_a_helpful_message():
    def handler(request):
        raise httpx.ConnectError("refused")
    with pytest.raises(OllamaError, match="Is the Ollama app running"):
        OllamaLLM("m", client=_client(handler)).generate("s", "u")
