from pydantic_settings import BaseSettings, SettingsConfigDict  # BaseSettings — базовый класс настроек с валидацией; SettingsConfigDict — типизированный конфиг


class Settings(BaseSettings):  # описываем все параметры приложения как поля класса
    model_config = SettingsConfigDict(  # конфигурация поведения Settings
        env_file=".env",  # читать переменные окружения из файла .env
        env_file_encoding="utf-8",  # кодировка .env
        extra="ignore",  # игнорировать неизвестные переменные в .env (не падать)
    )

    # ---------- Qdrant ----------
    qdrant_url: str = "http://localhost:6333"  # адрес Qdrant (локальный по умолчанию)
    qdrant_api_key: str | None = None  # API-ключ для Qdrant Cloud; None для локального
    collection_name: str = "docs"  # имя коллекции, в которой хранятся эмбеддинги документов

    # ---------- Ollama ----------
    ollama_host: str = "http://localhost:11434"  # адрес сервера Ollama
    embedding_model: str = "nomic-embed-text"  # модель для эмбеддингов (даёт вектор 768)
    llm_model: str = "llama3.2"  # модель для генерации ответов

    # ---------- Вектор и поиск ----------
    vector_size: int = 768  # размерность вектора; ОБЯЗАНА совпадать с embedding_model
    top_k: int = 3  # сколько ближайших документов возвращать из Qdrant
    min_score: float = 0.4  # порог косинусного сходства; ниже — документ нерелевантен


settings = Settings()  # создаём единственный экземпляр настроек для импорта в main.py