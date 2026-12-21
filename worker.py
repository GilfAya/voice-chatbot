import json
import sys


def transcribe(path):
    import av
    import numpy as np
    from faster_whisper import WhisperModel
    parts = []
    count = 0
    resampler = av.AudioResampler(format='s16', layout='mono', rate=16000)
    with av.open(path) as container:
        for frame in container.decode(audio=0):
            for converted in resampler.resample(frame):
                part = converted.to_ndarray().reshape(-1)
                count += part.size
                if count > 30 * 16000:
                    raise ValueError('Для бесплатного режима используйте запись не длиннее 30 секунд.')
                parts.append(part)
        for converted in resampler.resample(None):
            part = converted.to_ndarray().reshape(-1)
            count += part.size
            if count > 30 * 16000:
                raise ValueError('Запись должна быть не длиннее 30 секунд.')
            parts.append(part)
    if not count:
        raise ValueError('Аудиозапись пустая.')
    audio = np.concatenate(parts).astype(np.float32) / 32768.0
    del parts
    model = WhisperModel('tiny', device='cpu', compute_type='int8', cpu_threads=2, num_workers=1)
    segments, _ = model.transcribe(audio, beam_size=1, condition_on_previous_text=False)
    text = ' '.join(segment.text.strip() for segment in segments).strip()
    if not text:
        raise ValueError('Речь не обнаружена.')
    return text


def answer(text, history):
    from huggingface_hub import hf_hub_download
    from llama_cpp import Llama
    path = hf_hub_download(
        repo_id='Qwen/Qwen2.5-0.5B-Instruct-GGUF',
        filename='qwen2.5-0.5b-instruct-q4_k_m.gguf',
    )
    model = Llama(model_path=path, n_ctx=1024, n_batch=64, n_ubatch=32,
                  n_threads=2, n_gpu_layers=0, use_mmap=True, use_mlock=False,
                  chat_format='chatml', verbose=False)
    system = {'role': 'system', 'content': 'Ты полезный помощник. Отвечай кратко на языке пользователя. Если не знаешь ответ, скажи об этом.'}
    messages = [system] + history + [{'role': 'user', 'content': text}]
    def prompt(items):
        return ''.join('<|im_start|>' + item['role'] + '\n' + item['content'] + '<|im_end|>\n' for item in items) + '<|im_start|>assistant\n'
    try:
        while len(model.tokenize(prompt(messages).encode('utf-8'), add_bos=False, special=True)) > 850:
            if len(messages) > 2:
                messages = [system, messages[-1]]
            else:
                raise ValueError('Вопрос слишком длинный для экономного режима. Сократите его.')
        result = model.create_completion(prompt=prompt(messages), max_tokens=128,
                                         temperature=0, stop=['<|im_end|>', '<|im_start|>'])
        return result['choices'][0]['text'].strip()
    finally:
        model.close()


def main():
    payload = json.load(sys.stdin)
    try:
        if payload['task'] == 'transcribe':
            text = transcribe(payload['path'])
        elif payload['task'] == 'answer':
            text = answer(payload['text'], payload['history'])
        else:
            raise ValueError('Неизвестная задача')
        response = {'ok': True, 'text': text}
    except ValueError as exc:
        response = {'ok': False, 'error': str(exc)}
    except Exception:
        import traceback
        traceback.print_exc(file=sys.stderr)
        response = {'ok': False, 'error': 'Ошибка модели. Проверьте доступ к Hugging Face и ресурсы сервера.'}
    print(json.dumps(response, ensure_ascii=False))


if __name__ == '__main__':
    main()
