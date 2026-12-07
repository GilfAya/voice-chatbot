import io
from threading import Lock

MAX_AUDIO_BYTES = 20 * 1024 * 1024
MAX_TEXT = 2000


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
    def __init__(self):
        self._asr = None
        self._tokenizer = None
        self._model = None
        self._lock = Lock()

    def transcribe(self, data, name):
        validate_audio(data, name)
        with self._lock:
            if self._asr is None:
                from faster_whisper import WhisperModel
                self._asr = WhisperModel('tiny', device='cpu', compute_type='int8')
            segments, _ = self._asr.transcribe(io.BytesIO(data), beam_size=1)
            text = ' '.join(segment.text.strip() for segment in segments).strip()
        if not text:
            raise ValueError('Речь не обнаружена. Попробуйте другую запись.')
        return text

    def answer(self, text, history):
        text = validate_text(text)
        with self._lock:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
            if self._model is None:
                name = 'Qwen/Qwen2.5-0.5B-Instruct'
                self._tokenizer = AutoTokenizer.from_pretrained(name)
                self._model = AutoModelForCausalLM.from_pretrained(name)
                self._model.eval()
            messages = [{'role': 'system', 'content': 'Ты полезный помощник. Отвечай кратко на языке пользователя. Если не знаешь ответ, скажи об этом.'}]
            messages += [{'role': item['role'], 'content': item['content'][:MAX_TEXT]} for item in history[-6:] if item.get('role') in ('user', 'assistant')]
            messages.append({'role': 'user', 'content': text})
            prompt = self._tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = self._tokenizer(prompt, return_tensors='pt', truncation=True, max_length=4096)
            with torch.inference_mode():
                output = self._model.generate(**inputs, max_new_tokens=256, do_sample=False, pad_token_id=self._tokenizer.eos_token_id)
            return self._tokenizer.decode(output[0, inputs['input_ids'].shape[1]:], skip_special_tokens=True).strip()


def process_voice(bot, data, name, history):
    text = bot.transcribe(data, name)
    return {'transcript': text, 'answer': bot.answer(text, history)}
