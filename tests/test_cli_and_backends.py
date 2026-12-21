import json

import httpx
import pytest

from autocontext import cli
from autocontext.evaluation import run as eval_run
from autocontext.generation.llm import LLMError, OllamaBackend
from autocontext.runtime import make_llm


def test_cli_ask_prints_answers_and_sources(monkeypatch, capsys, assistant):
    monkeypatch.setattr("autocontext.runtime.build_assistant", lambda settings: assistant)
    assert cli.main(["ask", "What limits battery charging speed?", "How does summer heat change it?"]) == 0
    out = capsys.readouterr().out
    assert "A [answered, extractive" in out and "retrieval query:" in out and "[1]" in out


def test_cli_rejects_unknown_command():
    with pytest.raises(SystemExit):
        cli.main(["fly"])


def test_cli_build_index_writes_files(monkeypatch, tmp_path, kb_dir, capsys):
    from autocontext.config import Settings
    from autocontext.index.embeddings import HashingEmbedder

    monkeypatch.setattr(
        "autocontext.cli.load_settings", lambda **kw: Settings(knowledge_base_dir=kb_dir, index_dir=tmp_path / "idx")
    )
    monkeypatch.setattr("autocontext.index.embeddings.SentenceTransformerEmbedder", lambda name: HashingEmbedder(64))
    assert cli.main(["build-index"]) == 0
    assert json.loads(capsys.readouterr().out)["documents"] == 4
    assert (tmp_path / "idx" / "manifest.json").exists()


def test_ollama_backend_success_and_failure(monkeypatch):
    sent = {}

    def ok(url, json, timeout):
        sent.update(url=url, json=json)
        return httpx.Response(200, json={"message": {"content": " Answer [1] "}}, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "post", ok)
    backend = OllamaBackend("http://127.0.0.1:11434/", "qwen2.5:1.5b")
    assert backend.generate("sys", "user") == "Answer [1]"
    assert sent["url"] == "http://127.0.0.1:11434/api/chat" and sent["json"]["options"]["temperature"] == 0

    def down(url, json, timeout):
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(httpx, "post", down)
    with pytest.raises(LLMError, match="ConnectError"):
        backend.generate("sys", "user")


def test_make_llm_selects_backend(settings):
    assert make_llm(settings) is None
    assert make_llm(settings.model_copy(update={"generator": "ollama"})).name.startswith("ollama:")


def test_full_evaluation_report_on_small_index(assistant, tmp_path, monkeypatch):
    rows = [
        {
            "id": "c1",
            "category": "multi_turn",
            "turns": [
                {"q": "What limits battery charging speed?", "relevant": ["charging-speed"], "expect": "answer"},
                {
                    "q": "How does it change in summer heat?",
                    "relevant": ["hot-weather"],
                    "expect": "answer",
                    "follow_up": True,
                },
            ],
        },
        {
            "id": "c2",
            "category": "single_turn",
            "turns": [{"q": "What does lane centring do?", "relevant": ["lane-assist"], "expect": "answer"}],
        },
    ]
    (tmp_path / "tiny.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    monkeypatch.setattr(eval_run, "EVAL_DIR", tmp_path)
    report = eval_run.evaluate(assistant, "tiny")
    assert report["turns"] == 3 and set(report["retrieval"]) == {"bm25", "dense", "hybrid"}
    assert report["context_retention_hybrid"]["n_follow_up_turns"] == 1
    assert "hybrid_minus_bm25_mrr" in report["method_comparisons"]
    with pytest.raises(FileNotFoundError):
        eval_run.load_split("missing")
