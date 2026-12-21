import json
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import pytest
from core import VoiceBot, process_voice, validate_audio, validate_text, MAX_AUDIO_BYTES

@pytest.mark.parametrize('name', ['q.wav', 'q.MP3', 'q.ogg', 'q.m4a', 'q.flac', 'q.webm'])
def test_valid_audio(name):
    validate_audio(b'audio', name)

@pytest.mark.parametrize('data,name', [(b'', 'q.wav'), (b'text', 'q.txt'), (b'a' * (MAX_AUDIO_BYTES + 1), 'q.wav')])
def test_invalid_audio(data, name):
    with pytest.raises(ValueError):
        validate_audio(data, name)

@pytest.mark.parametrize('text', ['', '   ', 'x' * 2001])
def test_invalid_text(text):
    with pytest.raises(ValueError):
        validate_text(text)

def test_text_normalization():
    assert validate_text('  Привет  ') == 'Привет'

def test_voice_pipeline_passes_transcript_to_chat():
    bot = Mock()
    bot.transcribe.return_value = 'Что такое Docker?'
    bot.answer.return_value = 'Платформа контейнеризации.'
    history = []
    assert process_voice(bot, b'audio', 'q.wav', history)['answer'] == 'Платформа контейнеризации.'
    bot.answer.assert_called_once_with('Что такое Docker?', history)

def test_failed_asr_does_not_call_chat():
    bot = Mock()
    bot.transcribe.side_effect = ValueError('No speech')
    with pytest.raises(ValueError):
        process_voice(bot, b'audio', 'q.wav', [])
    bot.answer.assert_not_called()

def test_audio_temp_file_removed(monkeypatch):
    paths = []
    def run(self, payload):
        path = Path(payload['path'])
        assert path.read_bytes() == b'audio'
        paths.append(path)
        return 'Привет'
    monkeypatch.setattr(VoiceBot, '_run', run)
    assert VoiceBot().transcribe(b'audio', 'q.wav') == 'Привет'
    assert not paths[0].exists()

def test_history_bounded(monkeypatch):
    run = Mock(return_value='Ответ')
    monkeypatch.setattr(VoiceBot, '_run', run)
    VoiceBot().answer('Вопрос', [{'role': 'user', 'content': 'x' * 2000}] * 10)
    payload = run.call_args.args[0]
    assert len(payload['history']) == 2
    assert len(payload['history'][0]['content']) == 500

def test_worker_success(monkeypatch):
    run = Mock(return_value=SimpleNamespace(returncode=0, stdout=json.dumps({'ok': True, 'text': 'Ответ'})))
    monkeypatch.setattr(subprocess, 'run', run)
    assert VoiceBot()._run({'task': 'answer'}) == 'Ответ'
    assert run.call_args.kwargs['timeout'] == 300

def test_worker_crash(monkeypatch):
    monkeypatch.setattr(subprocess, 'run', Mock(return_value=SimpleNamespace(returncode=-9)))
    with pytest.raises(RuntimeError):
        VoiceBot()._run({})

def test_worker_timeout(monkeypatch):
    monkeypatch.setattr(subprocess, 'run', Mock(side_effect=subprocess.TimeoutExpired('worker', 300)))
    with pytest.raises(ValueError):
        VoiceBot()._run({})

def test_worker_validation_error(monkeypatch):
    monkeypatch.setattr(subprocess, 'run', Mock(return_value=SimpleNamespace(returncode=0, stdout=json.dumps({'ok': False, 'error': 'Запись слишком длинная'}))))
    with pytest.raises(ValueError, match='Запись слишком длинная'):
        VoiceBot()._run({})
