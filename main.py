import logging  # стандартный модуль логирования Python
import uuid  # модуль для генерации UUID (используем uuid5 — детерминированный)
from contextlib import asynccontextmanager  # декоратор для асинхронного контекстного менеджера (lifespan)

from fastapi import FastAPI, HTTPException  # FastAPI — веб-фреймворк; HTTPException — для HTTP-ошибок
from ollama import AsyncClient  # асинхронный клиент Ollama для эмбеддингов и чата
from pydantic import BaseModel  # базовый класс Pydantic для схем запросов/ответов
from qdrant_client import AsyncQdrantClient, models  # асинхронный клиент Qdrant и модели данных

from settings import settings  # импортируем готовый экземпляр настроек из settings.py

logging.basicConfig(  # глобальная конфигурация логирования
    level=logging.INFO,  # уровень: выводить INFO и выше
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",  # формат: время - логгер - уровень - сообщение
)
logger = logging.getLogger(__name__)  # создаём логгер с именем текущего модуля ("main")


DOCS: dict[str, str] = {  # словарь документов: ключ — doc_id, значение — текст
    "db": "Alembic управляет миграциями схемы базы данных. Команда alembic upgrade head применяет все новые миграции.",  # документ про миграции БД
    "deploy": "Сервис заказов развёртывают через GitLab CI. Перед релизом прогоняют миграции и смоук-тесты.",  # документ про деплой
    "payments": "Запрос к платёжному шлюзу ждёт ответа 10 секунд. После трёх таймаутов подряд запросы к шлюзу останавливаются на минуту.",  # документ про платёжный шлюз
    "cache": "Redis хранит кэш каталога товаров. Ключ кэша живёт 15 минут, после изменения цены ключ удаляется.",  # документ про кэш
    "auth": "Токен доступа действует 45 минут. Обновляют его запросом POST /auth/refresh с refresh-токеном.",  # документ про авторизацию
}

SYSTEM_PROMPT = (  # системный промпт — инструкция для LLM
    "Ты отвечаешь на вопросы разработчиков по внутренней документации. "  # роль: отвечать по внутренней документации
    "Отвечай только по фрагментам из сообщения пользователя, коротко, одним-двумя предложениями. "  # ограничение: только по контексту, кратко
    "Если во фрагментах нет ответа, ответь ровно: Не знаю."  # fallback: строго "Не знаю", если ответа нет
)


class Question(BaseModel):  # Pydantic-схема тела POST-запроса
    question: str  # единственное поле — строка с вопросом


class Answer(BaseModel):  # Pydantic-схема ответа
    answer: str  # текст сгенерированного ответа
    sources: list[str]  # список doc_id, по которым построен ответ


qdrant: AsyncQdrantClient | None = None  # глобальный клиент Qdrant; None до старта приложения
llm: AsyncClient | None = None  # глобальный клиент Ollama; None до старта приложения


def _doc_point_id(doc_id: str) -> str:  # вспомогательная функция: получить стабильный ID точки Qdrant по doc_id
    return str(uuid.uuid5(uuid.NAMESPACE_URL, doc_id))  # UUID v5 (детерминированный) в виде строки; один и тот же doc_id → один и тот же ID


async def embed(texts: list[str]) -> list[list[float]]:  # асинхронная функция: получить эмбеддинги для списка текстов (батч)
    if llm is None:  # проверка, что клиент Ollama инициализирован
        raise HTTPException(status_code=503, detail="LLM service not ready")  # если нет — 503 Service Unavailable
    try:  # обёртка для обработки ошибок сети/сервера Ollama
        response = await llm.embed(model=settings.embedding_model, input=texts)  # запрос эмбеддингов: модель из настроек, вход — список текстов
        return response.embeddings  # возвращаем список векторов (по одному на каждый текст)
    except Exception as e:  # ловим любую ошибку вызова Ollama
        logger.error(f"Embedding generation failed: {e}")  # логируем ошибку
        raise HTTPException(status_code=503, detail="Embedding service unavailable")  # клиенту — 503


async def init_collection() -> None:  # инициализация коллекции Qdrant и (при необходимости) индексация документов
    """Создаёт коллекцию при необходимости и синхронизирует документы (идемпотентно)."""  # docstring: функция идемпотентна
    if qdrant is None:  # защита от вызова без инициализированного клиента
        raise RuntimeError("Qdrant client is not initialized")  # это ошибка программиста, не клиента → RuntimeError

    try:  # блок проверки существования коллекции
        exists = await qdrant.collection_exists(settings.collection_name)  # проверяем, есть ли коллекция с именем из настроек
        if not exists:  # если коллекции нет
            await qdrant.create_collection(  # создаём коллекцию
                collection_name=settings.collection_name,  # имя коллекции из настроек
                vectors_config=models.VectorParams(  # конфигурация вектора
                    size=settings.vector_size,  # размерность вектора (должна совпадать с моделью эмбеддингов)
                    distance=models.Distance.COSINE,  # мера близости — косинусное сходство
                ),
            )
            logger.info(f"Created collection: {settings.collection_name}")  # лог о создании
    except Exception as e:  # если Qdrant недоступен или упал
        logger.error(f"Failed to ensure collection exists: {e}")  # логируем
        raise  # пробрасываем дальше — без коллекции работать нельзя

    # Инкрементальная индексация: пропускаем, если коллекция уже наполнена.
    try:  # блок получения информации о коллекции
        info = await qdrant.get_collection(settings.collection_name)  # получаем метаданные коллекции
        indexed = info.points_count or 0  # количество точек в коллекции (0, если None)
    except Exception as e:  # если не удалось прочитать info
        logger.error(f"Failed to read collection info: {e}")  # логируем
        raise  # пробрасываем — не знаем состояние, безопаснее упасть

    if indexed >= len(DOCS):  # если точек уже не меньше, чем документов
        logger.info(  # логируем причину пропуска индексации
            f"Collection already populated ({indexed} points), skipping indexing"
        )
        return  # выходим — эмбеддинги повторно не считаем

    vectors = await embed(list(DOCS.values()))  # батчевый запрос эмбеддингов для всех текстов документов
    points = [  # формируем список точек Qdrant
        models.PointStruct(  # структура точки: id + vector + payload
            id=_doc_point_id(doc_id),  # стабильный UUID v5 по doc_id
            vector=vector,  # вектор эмбеддинга документа
            payload={"doc_id": doc_id, "text": text},  # метаданные: идентификатор и исходный текст
        )
        for (doc_id, text), vector in zip(DOCS.items(), vectors)  # идём по парам (doc_id, text) и соответствующим векторам
    ]
    try:  # блок записи в Qdrant
        await qdrant.upsert(collection_name=settings.collection_name, points=points)  # upsert: вставить или обновить точки
        logger.info(f"Indexed {len(points)} documents into {settings.collection_name}")  # лог о количестве проиндексированных
    except Exception as e:  # если запись упала
        logger.error(f"Failed to upsert documents: {e}")  # логируем
        raise  # пробрасываем — состояние индекса неизвестно


@asynccontextmanager  # превращаем функцию-генератор в асинхронный контекстный менеджер
async def lifespan(app: FastAPI):  # управление жизненным циклом FastAPI: startup → yield → shutdown
    global qdrant, llm  # объявляем, что будем присваивать глобальные переменные
    logger.info("Startup: initializing clients")  # лог о старте инициализации
    qdrant = AsyncQdrantClient(  # создаём асинхронный клиент Qdrant
        url=settings.qdrant_url,  # URL сервера Qdrant из настроек
        api_key=settings.qdrant_api_key,  # API-ключ (None для локального Qdrant)
        timeout=30.0,  # таймаут запросов, сек
    )
    llm = AsyncClient(host=settings.ollama_host)  # создаём асинхронный клиент Ollama с хостом из настроек
    try:  # блок инициализации коллекции
        await init_collection()  # создаём коллекцию и при необходимости индексируем документы
    except Exception as e:  # если старт провалился
        logger.error(f"Startup failed: {e}")  # логируем причину
        await qdrant.close()  # закрываем клиент Qdrant, чтобы не было утечки соединений
        qdrant = None  # сбрасываем глобальную ссылку
        llm = None  # сбрасываем глобальную ссылку
        raise  # пробрасываем — приложение не должно стартовать в битом состоянии

    yield  # точка разделения: здесь приложение принимает запросы

    logger.info("Shutdown: closing clients")  # лог о завершении работы
    if qdrant is not None:  # если клиент Qdrant ещё жив
        await qdrant.close()  # закрываем соединение
    qdrant = None  # сбрасываем ссылку
    llm = None  # сбрасываем ссылку на клиент Ollama


app = FastAPI(title="Docs RAG", lifespan=lifespan)  # создаём приложение FastAPI, подключаем lifespan


@app.post("/ask", response_model=Answer)  # регистрируем POST /ask, ответ валидируется схемой Answer
async def ask(body: Question) -> Answer:  # асинхронный обработчик; тело запроса валидируется схемой Question
    if qdrant is None or llm is None:  # проверка, что сервис инициализирован
        raise HTTPException(status_code=503, detail="Service not ready")  # если нет — 503

    if not body.question.strip():  # проверка, что вопрос не пустой/не из пробелов
        raise HTTPException(status_code=400, detail="Question cannot be empty")  # если пустой — 400 Bad Request

    question_vector = (await embed([body.question]))[0]  # получаем эмбеддинг вопроса (батч из 1 элемента) и берём первый вектор

    try:  # блок векторного поиска
        found = await qdrant.query_points(  # актуальный API Qdrant для векторного поиска
            collection_name=settings.collection_name,  # имя коллекции из настроек
            query=question_vector,  # вектор запроса (вопроса)
            limit=settings.top_k,  # максимум результатов (top_k)
            score_threshold=settings.min_score,  # порог релевантности — фильтрация на стороне Qdrant
        )
    except Exception as e:  # если поиск упал
        logger.error(f"Qdrant query failed: {e}")  # логируем
        raise HTTPException(status_code=503, detail="Vector search error")  # клиенту — 503

    if not found.points:  # если релевантных точек не найдено
        return Answer(answer="Не знаю.", sources=[])  # ранний выход: не зовём LLM, отвечаем фиксированно

    context = "\n".join(  # собираем контекст для LLM
        f"[{p.payload['doc_id']}] {p.payload['text']}" for p in found.points  # каждая строка: [doc_id] текст — метки помогают LLM и читаемости
    )

    try:  # блок вызова LLM
        response = await llm.chat(  # чат-запрос к Ollama
            model=settings.llm_model,  # имя модели LLM из настроек
            messages=[  # список сообщений чата
                {"role": "system", "content": SYSTEM_PROMPT},  # системная инструкция — задаёт роль и ограничения
                {
                    "role": "user",  # пользовательское сообщение
                    "content": f"Фрагменты документации:\n{context}\n\nВопрос: {body.question}",  # контекст + вопрос
                },
            ],
            think=False,  # отключаем "thinking" у reasoning-моделей — не тратим токены
            options={"temperature": 0, "num_predict": 200},  # temperature=0 — детерминизм; num_predict — лимит длины ответа
        )
    except Exception as e:  # если LLM недоступна или вернула ошибку
        logger.error(f"LLM generation failed: {e}")  # логируем
        raise HTTPException(status_code=503, detail="LLM service unavailable")  # клиенту — 503

    answer_text = (response.message.content or "").strip()  # достаём текст ответа; None → ""; убираем пробелы по краям
    return Answer(  # формируем ответ клиенту
        answer=answer_text or "Не знаю.",  # если модель вернула пустую строку — подставляем "Не знаю."
        sources=[p.payload["doc_id"] for p in found.points],  # возвращаем список doc_id использованных документов
    )