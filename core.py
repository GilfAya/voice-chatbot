import json
import logging
import re
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from threading import Lock

MAX_AUDIO_BYTES = 20 * 1024 * 1024
MAX_TEXT = 2000
_WORKER_LOCK = Lock()
_LOG = logging.getLogger(__name__)


def log_worker_error(task, code, stderr):
    details = stderr or '(stderr empty)'
    if isinstance(details, bytes):
        details = details.decode('utf-8', errors='replace')
    details = re.sub(r'hf_[A-Za-z0-9]+', '[REDACTED]', details)
    details = re.sub(r'(?i)(authorization: bearer |token=)[^\s&]+', r'\1[REDACTED]', details)
    _LOG.error('Model worker failed: task=%s exit=%s\n%s', task, code, details[-8000:])


def validate_audio(data, name):
    if not name.lower().endswith(('.wav', '.mp3', '.ogg', '.m4a', '.flac', '.webm')):
        raise ValueError('Неподдерживаемый формат аудио')
    if not data or len(data) > MAX_AUDIO_BYTES:
        raise ValueError('Аудиофайл должен иметь размер от 1 байта до 20 МБ')


def validate_text(text):
    text = text.strip()
    if not text or len(text) > MAX_TEXT:
        raise ValueError('Введите вопрос длиной от 1 до 2000 символов')
    return text


class VoiceBot:
    def _run(self, payload):
        env = dict(os.environ, OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1', HF_HUB_DISABLE_XET='1')
        try:
            result = subprocess.run(
                [sys.executable, str(Path(__file__).with_name('worker.py'))],
                input=json.dumps(payload, ensure_ascii=False), text=True,
                capture_output=True, timeout=300, env=env, check=False,
            )
        except subprocess.TimeoutExpired as exc:
            log_worker_error(payload.get('task', 'unknown'), 'timeout', exc.stderr)
            raise ValueError('Обработка заняла больше 5 минут. Попробуйте короткий запрос.') from exc
        if result.returncode:
            log_worker_error(payload.get('task', 'unknown'), result.returncode, getattr(result, 'stderr', ''))
            raise RuntimeError('Процесс модели завершился с ошибкой. Проверьте память и журнал облака.')
        try:
            response = json.loads(result.stdout)
        except json.JSONDecodeError as exc:
            log_worker_error(payload.get('task', 'unknown'), 'invalid-json', getattr(result, 'stderr', ''))
            raise RuntimeError('Некорректный ответ процесса модели') from exc
        if not response.get('ok'):
            log_worker_error(payload.get('task', 'unknown'), response.get('stage', 'validation'), getattr(result, 'stderr', ''))
            raise ValueError(response.get('error', 'Ошибка обработки'))
        return response['text']

    def transcribe(self, data, name):
        validate_audio(data, name)
        with _WORKER_LOCK:
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / ('audio' + Path(name).suffix.lower())
                path.write_bytes(data)
                return self._run({'task': 'transcribe', 'path': str(path)})

    def answer(self, text, history):
        text = validate_text(text)
        messages = [{'role': item['role'], 'content': str(item['content'])[:500]}
                    for item in history[-2:] if item.get('role') in ('user', 'assistant')]
        with _WORKER_LOCK:
            return self._run({'task': 'answer', 'text': text, 'history': messages})


def process_voice(bot, data, name, history):
    text = bot.transcribe(data, name)
    return {'transcript': text, 'answer': bot.answer(text, history)}
