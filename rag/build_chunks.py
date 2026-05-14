import json
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter

BASE_DIR = Path(__file__).resolve().parent
KNOWLEDGE_BASE_DIR = BASE_DIR / "knowledge_base"
OUTPUT_FILE = BASE_DIR / "chunks.json"

def extract_title(text: str, file_path: Path) -> str:
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("#"):
            return line.replace("#", "").strip()
    return file_path.stem

def build_chunks() -> list[dict]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200,
                                              separators=["\n\n", "\n", ". ", " ", ""])
    all_chunks = []

    files = sorted(KNOWLEDGE_BASE_DIR.glob("*.md"))
    for file_path in files:
        text = file_path.read_text(encoding="utf-8")
        title = extract_title(text, file_path)

        chunks = splitter.split_text(text)

        for chunk_index, chunk_text in enumerate(chunks):
            all_chunks.append({
                "id": f"{file_path.stem}_{chunk_index}",
                "text": chunk_text,
                "metadata": {
                    "source_file": str(file_path),
                    "title": title,
                    "chunk_id": chunk_index
                }
            })
    return all_chunks

def main() -> None:
    chunks = build_chunks()

    OUTPUT_FILE.write_text(
        json.dumps(chunks, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    print(f"Готово. Создано чанков: {len(chunks)}")
    print(f"Файл: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
