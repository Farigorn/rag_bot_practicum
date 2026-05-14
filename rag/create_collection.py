import json
import logging
import time
from typing import Any
from pathlib import Path

from settings import (
    BATCH_SIZE,
    CHUNKS_FILE,
    COLLECTION_NAME,
    EMBEDDING_MODEL_NAME,
    QDRANT_URL,
)

logger = logging.getLogger(__name__)


def create_collection(client: Any, vector_size: int) -> None:
    from qdrant_client.models import Distance, VectorParams

    existing_collections = client.get_collections().collections
    existing_collection_names = [
        collection.name for collection in existing_collections
    ]

    if COLLECTION_NAME in existing_collection_names:
        client.delete_collection(collection_name=COLLECTION_NAME)

    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(
            size=vector_size,
            distance=Distance.COSINE,
        ),
    )


def make_embeddings(
        model: Any,
        texts: list[str],
        is_query: bool = False,
) -> list[list[float]]:
    prefix = "query: " if is_query else "passage: "
    prepared_texts = [prefix + text for text in texts]

    embeddings = model.encode(
        prepared_texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        normalize_embeddings=True,
    )

    return embeddings.tolist()


def load_chunks(file_path: Path = CHUNKS_FILE) -> list[dict]:
    chunks = json.loads(file_path.read_text(encoding="utf-8"))

    if not isinstance(chunks, list):
        raise ValueError(f"Файл {file_path} должен содержать список чанков.")

    for index, chunk in enumerate(chunks):
        if not isinstance(chunk, dict):
            raise ValueError(f"Чанк #{index} должен быть объектом.")

        if not isinstance(chunk.get("text"), str) or not chunk["text"].strip():
            raise ValueError(f"В чанке #{index} нет непустого поля text.")

        if not isinstance(chunk.get("metadata"), dict):
            raise ValueError(f"В чанке #{index} нет объекта metadata.")

    return chunks


def upload_chunks_for_base(
        client: Any,
        model: Any,
        chunks: list[dict],
) -> None:
    from qdrant_client.models import PointStruct

    texts = [chunk["text"] for chunk in chunks]

    embeddings = make_embeddings(
        model=model,
        texts=texts,
        is_query=False,
    )
    points = []

    for point_id, chunk in enumerate(chunks):
        points.append(
            PointStruct(
                id=point_id,
                vector=embeddings[point_id],
                payload={
                    "text": chunk["text"],
                    **chunk["metadata"],
                },
            )
        )

    client.upsert(
        collection_name=COLLECTION_NAME,
        points=points,
    )

def test_search(
        client: Any,
        model: Any,
        query: str,
        limit: int = 3,
) -> None:
    """
    Тестовый поиск по индексу.

    Запрос тоже превращаем в embedding,
    но уже с префиксом query:.
    """
    query_vector = make_embeddings(
        model=model,
        texts=[query],
        is_query=True,
    )[0]

    results = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=limit,
        with_payload=True,
    )

    logger.info("Тестовый запрос: %s", query)
    logger.info("Найденные чанки:")

    for index, point in enumerate(results.points, start=1):
        payload = point.payload or {}

        logger.info(
            "Результат %s | score=%s | файл=%s | заголовок=%s | чанк=%s\n%s",
            index,
            point.score,
            payload.get("source_file"),
            payload.get("title"),
            payload.get("chunk_id"),
            payload.get("text", "")[:700],
        )




def main() -> None:
    from qdrant_client import QdrantClient
    from sentence_transformers import SentenceTransformer

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    started_at = time.time()

    logger.info("Загрузка embedding-модели")
    model = SentenceTransformer(EMBEDDING_MODEL_NAME)

    vector_size = model.get_embedding_dimension()
    if vector_size is None:
        raise RuntimeError("Embedding-модель не вернула размер вектора.")
    logger.info("Модель: %s", EMBEDDING_MODEL_NAME)
    logger.info("Размер embedding-вектора: %s", vector_size)

    logger.info("Чтение чанков")
    chunks = load_chunks()
    logger.info("Чанков найдено: %s", len(chunks))

    logger.info("Подключение к Qdrant")
    client = QdrantClient(
        url=QDRANT_URL,
        check_compatibility=False,
        trust_env=False,
    )

    logger.info("Создание коллекции")
    create_collection(client, vector_size=vector_size)

    logger.info("Генерация embeddings и загрузка в Qdrant")
    upload_chunks_for_base(
        client=client,
        model=model,
        chunks=chunks,
    )

    elapsed = time.time() - started_at
    logger.info("Индекс создан. Время выполнения: %.2f секунд", elapsed)

    test_search(
        client=client,
        model=model,
        query="Кто такой Аврелиан Первый?",
        limit=3,
    )


if __name__ == "__main__":
    main()
