import worker


def test_default_llm_is_3b(monkeypatch):
    monkeypatch.delenv('LLM_MODEL', raising=False)
    s = worker.llm_settings()
    assert s['key'] == '3b'
    assert s['repo_id'] == 'Qwen/Qwen2.5-3B-Instruct-GGUF'
    assert s['filename'] == 'qwen2.5-3b-instruct-q4_k_m.gguf'


def test_llm_override(monkeypatch):
    monkeypatch.setenv('LLM_MODEL', '1.5B')
    assert worker.llm_settings()['filename'] == 'qwen2.5-1.5b-instruct-q4_k_m.gguf'


def test_invalid_llm_falls_back(monkeypatch):
    monkeypatch.setenv('LLM_MODEL', 'huge')
    assert worker.llm_settings()['key'] == '3b'


def test_prompt_and_answer_fit_context():
    s = worker.llm_settings()
    assert 850 + s['max_tokens'] <= s['n_ctx']
