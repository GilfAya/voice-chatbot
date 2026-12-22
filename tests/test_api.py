import io
import json
import urllib.error
import pytest
import worker


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


def configure(monkeypatch):
    monkeypatch.setenv('LLM_API_KEY', 'secret-key')
    monkeypatch.setenv('LLM_API_URL', 'https://api.example.com/v1/')
    monkeypatch.setenv('LLM_API_MODEL', 'big-model')


def test_api_disabled_without_key(monkeypatch):
    monkeypatch.delenv('LLM_API_KEY', raising=False)
    assert worker.api_settings() is None


def test_api_requires_https_and_model(monkeypatch):
    configure(monkeypatch)
    monkeypatch.setenv('LLM_API_URL', 'http://api.example.com/v1')
    with pytest.raises(worker.UserInputError):
        worker.api_settings()
    configure(monkeypatch)
    monkeypatch.delenv('LLM_API_MODEL')
    with pytest.raises(worker.UserInputError):
        worker.api_settings()


def test_api_request_and_response(monkeypatch):
    configure(monkeypatch)
    seen = {}

    def fake_urlopen(request, timeout):
        seen['url'] = request.full_url
        seen['auth'] = request.get_header('Authorization')
        seen['body'] = json.loads(request.data.decode('utf-8'))
        return FakeResponse(json.dumps({'choices': [{'message': {'content': ' Ответ '}}]}).encode('utf-8'))

    monkeypatch.setattr('urllib.request.urlopen', fake_urlopen)
    result = worker.answer_api(worker.api_settings(), 'Вопрос', [{'role': 'user', 'content': 'a'}])
    assert result == 'Ответ'
    assert seen['url'] == 'https://api.example.com/v1/chat/completions'
    assert seen['auth'] == 'Bearer secret-key'
    assert seen['body']['model'] == 'big-model'
    assert seen['body']['messages'][-1] == {'role': 'user', 'content': 'Вопрос'}


@pytest.mark.parametrize('code,text', [(401, 'LLM_API_KEY'), (429, 'Лимит'), (500, '500')])
def test_api_http_errors(monkeypatch, code, text):
    configure(monkeypatch)

    def fake_urlopen(request, timeout):
        raise urllib.error.HTTPError(request.full_url, code, 'err', {}, None)

    monkeypatch.setattr('urllib.request.urlopen', fake_urlopen)
    with pytest.raises(worker.UserInputError) as info:
        worker.answer_api(worker.api_settings(), 'q', [])
    assert text in str(info.value)
    assert 'secret-key' not in str(info.value)


def test_api_bad_payload(monkeypatch):
    configure(monkeypatch)
    monkeypatch.setattr('urllib.request.urlopen', lambda request, timeout: FakeResponse(b'{"x": 1}'))
    with pytest.raises(worker.UserInputError):
        worker.answer_api(worker.api_settings(), 'q', [])


def test_answer_uses_api_when_configured(monkeypatch):
    configure(monkeypatch)
    monkeypatch.setattr(worker, 'answer_api', lambda settings, text, history: 'из API')
    assert worker.answer('q', []) == 'из API'
