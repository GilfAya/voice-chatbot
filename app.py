import logging
import os
import streamlit as st
from core import VoiceBot

st.set_page_config(page_title='Голосовой чат-бот')
st.title('Голосовой чат-бот')
if os.environ.get('LLM_API_KEY'):
    st.caption('Whisper small (русский) → текст → внешняя модель ' + os.environ.get('LLM_API_MODEL', '') + '. Без обучения.')
    st.info('Речь распознаётся локально. Текст вашего вопроса отправляется стороннему API. Не отправляйте конфиденциальные данные. Ответы модели могут содержать ошибки.')
else:
    st.caption('Whisper small (русский) → текст → локальная Qwen2.5 (по умолчанию 3B). Без обучения.')
    st.info('Первый запрос скачивает модели и может занять несколько минут. Не отправляйте конфиденциальные данные. Ответы модели могут содержать ошибки.')

@st.cache_resource
def get_bot():
    return VoiceBot()

if 'history' not in st.session_state:
    st.session_state.history = []
if 'question' not in st.session_state:
    st.session_state.question = ''

for message in st.session_state.history:
    with st.chat_message(message['role']):
        st.write(message['content'])

if st.session_state.history and st.button('Очистить диалог'):
    st.session_state.history = []
    st.session_state.question = ''
    st.rerun()

source = st.radio('Источник аудио', ['Микрофон', 'Аудиофайл'], horizontal=True)
if source == 'Микрофон':
    st.caption('Разрешите браузеру доступ к микрофону, начните запись и остановите её после вопроса. Для первой проверки достаточно 5–15 секунд.')
    audio = st.audio_input('Запишите вопрос', key='microphone')
    audio_name = 'microphone.wav'
else:
    audio = st.file_uploader('Загрузите вопрос в аудиофайле (до 20 МБ)', type=['wav', 'mp3', 'ogg', 'm4a', 'flac', 'webm'])
    audio_name = audio.name if audio is not None else ''

if audio is not None:
    st.audio(audio)
    if st.button('Распознать речь'):
        try:
            with st.spinner('Распознавание речи...'):
                st.session_state.question = get_bot().transcribe(audio.getvalue(), audio_name)
        except ValueError as exc:
            st.error(str(exc))
        except Exception:
            logging.exception('ASR failed')
            st.error('Не удалось обработать запись. Проверьте формат и доступность моделей.')

with st.form('question_form'):
    question = st.text_area('Проверьте расшифровку или введите вопрос', key='question', max_chars=2000)
    submit = st.form_submit_button('Отправить чат-боту')
if submit:
    try:
        with st.spinner('Формирование ответа...'):
            answer = get_bot().answer(question, st.session_state.history)
        st.session_state.history.extend([{'role': 'user', 'content': question.strip()}, {'role': 'assistant', 'content': answer}])
        st.session_state.history = st.session_state.history[-20:]
        st.rerun()
    except ValueError as exc:
        st.error(str(exc))
    except Exception:
        logging.exception('Generation failed')
        st.error('Ошибка загрузки модели или генерации. Проверьте память сервера и подключение к Hugging Face.')
