import json
import os
import sys

_STAGE = 'startup'
_STAGE_ERRORS = {
    'startup': 'Не удалось запустить обработчик модели.',
    'asr_import': 'Не удалось загрузить библиотеки распознавания речи.',
    'audio_decode': 'Не удалось декодировать аудио. Попробуйте другую запись.',
    'asr_load': 'Не удалось скачать или загрузить модель распознавания речи.',
    'asr_inference': 'Ошибка распознавания речи.',
    'llm_import': 'Не удалось загрузить библиотеку чат-бота.',
    'llm_download': 'Не удалось скачать веса чат-бота с Hugging Face.',
    'llm_load': 'Не удалось открыть GGUF-модель чат-бота.',
    'llm_inference': 'Не удалось сформировать ответ чат-бота.',
}


class UserInputError(ValueError):
    pass


ALLOWED_WHISPER_MODELS = ('tiny', 'base', 'small')


def asr_settings():
    model = os.environ.get('WHISPER_MODEL', 'small')
    if model not in ALLOWED_WHISPER_MODELS:
        model = 'small'
    return {'model': model, 'language': 'ru', 'beam_size': 5}


LLM_MODELS = {
    '0.5b': ('Qwen/Qwen2.5-0.5B-Instruct-GGUF', 'qwen2.5-0.5b-instruct-q4_k_m.gguf'),
    '1.5b': ('Qwen/Qwen2.5-1.5B-Instruct-GGUF', 'qwen2.5-1.5b-instruct-q4_k_m.gguf'),
    '3b': ('Qwen/Qwen2.5-3B-Instruct-GGUF', 'qwen2.5-3b-instruct-q4_k_m.gguf'),
}


def llm_settings():
    key = os.environ.get('LLM_MODEL', '3b').lower()
    if key not in LLM_MODELS:
        key = '3b'
    repo_id, filename = LLM_MODELS[key]
    return {'key': key, 'repo_id': repo_id, 'filename': filename, 'n_ctx': 2048, 'max_tokens': 256}


def transcribe(path):
    global _STAGE
    _STAGE = 'asr_import'
    import av
    import numpy as np
    from faster_whisper import WhisperModel
    _STAGE = 'audio_decode'
    parts = []
    count = 0
    resampler = av.AudioResampler(format='s16', layout='mono', rate=16000)
    with av.open(path) as container:
        for frame in container.decode(audio=0):
            for converted in resampler.resample(frame):
                part = converted.to_ndarray().reshape(-1)
                count += part.size
                if count > 30 * 16000:
                    raise UserInputError('Для бесплатного режима используйте запись не длиннее 30 секунд.')
                parts.append(part)
        for converted in resampler.resample(None):
            part = converted.to_ndarray().reshape(-1)
            count += part.size
            if count > 30 * 16000:
                raise UserInputError('Запись должна быть не длиннее 30 секунд.')
            parts.append(part)
    if not count:
        raise UserInputError('Аудиозапись пустая.')
    audio = np.concatenate(parts).astype(np.float32) / 32768.0
    del parts
    _STAGE = 'asr_load'
    settings = asr_settings()
    threads = max(2, min(4, os.cpu_count() or 2))
    model = WhisperModel(settings['model'], device='cpu', compute_type='int8', cpu_threads=threads, num_workers=1)
    _STAGE = 'asr_inference'
    segments, _ = model.transcribe(audio, language=settings['language'], beam_size=settings['beam_size'], condition_on_previous_text=False)
    text = ' '.join(segment.text.strip() for segment in segments).strip()
    if not text:
        raise UserInputError('Речь не обнаружена.')
    return text


def answer(text, history):
    global _STAGE
    _STAGE = 'llm_import'
    from huggingface_hub import hf_hub_download
    from llama_cpp import Llama
    _STAGE = 'llm_download'
    settings = llm_settings()
    path = hf_hub_download(repo_id=settings['repo_id'], filename=settings['filename'])
    _STAGE = 'llm_load'
    threads = max(2, min(8, os.cpu_count() or 2))
    model = Llama(model_path=path, n_ctx=settings['n_ctx'], n_batch=64, n_ubatch=32,
                  n_threads=threads, n_gpu_layers=0, use_mmap=True, use_mlock=False,
                  chat_format='chatml', verbose=False)
    _STAGE = 'llm_inference'
    system = {'role': 'system', 'content': 'Ты полезный помощник. Отвечай кратко на языке пользователя. Если не знаешь ответ, скажи об этом.'}
    messages = [system] + history + [{'role': 'user', 'content': text}]
    def prompt(items):
        return ''.join('<|im_start|>' + item['role'] + '\n' + item['content'] + '<|im_end|>\n' for item in items) + '<|im_start|>assistant\n'
    try:
        while len(model.tokenize(prompt(messages).encode('utf-8'), add_bos=False, special=True)) > 850:
            if len(messages) > 2:
                messages = [system, messages[-1]]
            else:
                raise UserInputError('Вопрос слишком длинный для экономного режима. Сократите его.')
        result = model.create_completion(prompt=prompt(messages), max_tokens=settings['max_tokens'],
                                         temperature=0, stop=['<|im_end|>', '<|im_start|>'])
        return result['choices'][0]['text'].strip()
    finally:
        model.close()


def main():
    global _STAGE
    _STAGE = 'startup'
    try:
        payload = json.load(sys.stdin)
        if payload['task'] == 'transcribe':
            text = transcribe(payload['path'])
        elif payload['task'] == 'answer':
            text = answer(payload['text'], payload['history'])
        else:
            raise UserInputError('Неизвестная задача')
        response = {'ok': True, 'text': text}
    except UserInputError as exc:
        response = {'ok': False, 'error': str(exc)}
    except Exception:
        import traceback
        traceback.print_exc(file=sys.stderr)
        response = {'ok': False, 'stage': _STAGE, 'error': _STAGE_ERRORS.get(_STAGE, 'Ошибка модели.') + ' Откройте Manage app для подробностей.'}
    print(json.dumps(response, ensure_ascii=False))


if __name__ == '__main__':
    main()
