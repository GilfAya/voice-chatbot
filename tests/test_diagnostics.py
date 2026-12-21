import io
import json
import logging
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock
import pytest
from core import VoiceBot
import worker


def test_failed_worker_logs_details_not_in_ui(monkeypatch, caplog):
    result = SimpleNamespace(returncode=0, stdout=json.dumps({'ok': False, 'stage': 'llm_download', 'error': 'Не удалось скачать модель'}), stderr='ConnectionError: detail hf_Secret123 token=secret')
    monkeypatch.setattr(subprocess, 'run', Mock(return_value=result))
    with caplog.at_level(logging.ERROR), pytest.raises(ValueError) as error:
        VoiceBot()._run({'task': 'answer'})
    assert str(error.value) == 'Не удалось скачать модель'
    assert 'ConnectionError' in caplog.text
    assert 'llm_download' in caplog.text
    assert 'hf_Secret123' not in caplog.text
    assert 'token=secret' not in caplog.text


def test_nonzero_exit_logged(monkeypatch, caplog):
    monkeypatch.setattr(subprocess, 'run', Mock(return_value=SimpleNamespace(returncode=-9, stderr='worker killed')))
    with caplog.at_level(logging.ERROR), pytest.raises(RuntimeError):
        VoiceBot()._run({'task': 'answer'})
    assert 'exit=-9' in caplog.text


def test_timeout_stderr_logged(monkeypatch, caplog):
    monkeypatch.setattr(subprocess, 'run', Mock(side_effect=subprocess.TimeoutExpired('worker', 300, stderr=b'download stalled')))
    with caplog.at_level(logging.ERROR), pytest.raises(ValueError):
        VoiceBot()._run({'task': 'answer'})
    assert 'download stalled' in caplog.text


def test_worker_reports_download_stage_without_details(monkeypatch, capsys):
    def fail(**kwargs):
        raise RuntimeError('private technical detail')
    monkeypatch.setitem(sys.modules, 'huggingface_hub', SimpleNamespace(hf_hub_download=fail))
    monkeypatch.setitem(sys.modules, 'llama_cpp', SimpleNamespace(Llama=Mock()))
    monkeypatch.setattr(sys, 'stdin', io.StringIO(json.dumps({'task': 'answer', 'text': 'Привет', 'history': []})))
    worker.main()
    captured = capsys.readouterr()
    response = json.loads(captured.out)
    assert response['stage'] == 'llm_download'
    assert 'private technical detail' not in response['error']
    assert 'private technical detail' in captured.err


def test_library_valueerror_not_shown_to_visitor(monkeypatch, capsys):
    def fail(**kwargs):
        raise ValueError('internal library value')
    monkeypatch.setitem(sys.modules, 'huggingface_hub', SimpleNamespace(hf_hub_download=Mock(return_value='/tmp/model.gguf')))
    monkeypatch.setitem(sys.modules, 'llama_cpp', SimpleNamespace(Llama=fail))
    monkeypatch.setattr(sys, 'stdin', io.StringIO(json.dumps({'task': 'answer', 'text': 'Привет', 'history': []})))
    worker.main()
    captured = capsys.readouterr()
    response = json.loads(captured.out)
    assert response['stage'] == 'llm_load'
    assert 'internal library value' not in response['error']
    assert 'internal library value' in captured.err
