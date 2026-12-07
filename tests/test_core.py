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

def test_models_are_lazy():
    bot = VoiceBot()
    assert bot._asr is None
    assert bot._model is None

def test_voice_pipeline_passes_transcript_to_chat():
    bot = Mock()
    bot.transcribe.return_value = 'Что такое Docker?'
    bot.answer.return_value = 'Платформа контейнеризации.'
    history = [{'role': 'user', 'content': 'Привет'}]
    result = process_voice(bot, b'audio', 'q.wav', history)
    bot.transcribe.assert_called_once_with(b'audio', 'q.wav')
    bot.answer.assert_called_once_with('Что такое Docker?', history)
    assert result == {'transcript': 'Что такое Docker?', 'answer': 'Платформа контейнеризации.'}

def test_failed_asr_does_not_call_chat():
    bot = Mock()
    bot.transcribe.side_effect = ValueError('No speech')
    with pytest.raises(ValueError):
        process_voice(bot, b'audio', 'q.wav', [])
    bot.answer.assert_not_called()
