from types import SimpleNamespace
import pytest
import worker


def test_default_asr_settings(monkeypatch):
    monkeypatch.delenv('WHISPER_MODEL', raising=False)
    assert worker.asr_settings() == {'model': 'small', 'language': 'ru', 'beam_size': 5}


def test_asr_model_override(monkeypatch):
    monkeypatch.setenv('WHISPER_MODEL', 'base')
    assert worker.asr_settings()['model'] == 'base'


def test_invalid_asr_model_falls_back(monkeypatch):
    monkeypatch.setenv('WHISPER_MODEL', '../unknown')
    assert worker.asr_settings()['model'] == 'small'


def test_transcribe_forces_russian(monkeypatch):
    np = pytest.importorskip('numpy')
    calls = {}

    class Out:
        def to_ndarray(self):
            return np.zeros((1, 16000), dtype=np.int16)

    class Resampler:
        def __init__(self, **kwargs):
            pass

        def resample(self, frame):
            return [] if frame is None else [Out()]

    class Container:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def decode(self, audio=0):
            return [object()]

    class Model:
        def __init__(self, name, **kwargs):
            calls['model'] = name

        def transcribe(self, audio, **kwargs):
            calls['kwargs'] = kwargs
            return [SimpleNamespace(text=' Привет ')], None

    monkeypatch.setenv('WHISPER_MODEL', 'base')
    monkeypatch.setitem(__import__('sys').modules, 'av', SimpleNamespace(AudioResampler=Resampler, open=lambda path: Container()))
    monkeypatch.setitem(__import__('sys').modules, 'faster_whisper', SimpleNamespace(WhisperModel=Model))
    assert worker.transcribe('audio.wav') == 'Привет'
    assert calls['model'] == 'base'
    assert calls['kwargs']['language'] == 'ru'
    assert calls['kwargs']['beam_size'] == 5
