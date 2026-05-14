import json
import re
import time
from pathlib import Path

import requests
from bs4 import BeautifulSoup

URLS_FILE = "urls.txt"
TERMS_MAP_FILE = "terms_map.json"
OUTPUT_DIR = Path("knowledge_base")

REQUEST_DELAY_SECONDS = 1.0


def load_page_titles(file_path: str) -> list[str]:
    page_titles = []

    with open(file_path, "r", encoding="utf-8") as file:
        for line in file:
            page_title = line.strip()

            if not page_title:
                continue

            if page_title.startswith("#"):
                continue

            page_titles.append(page_title)

    return page_titles

def load_terms_map(file_path: str) -> dict[str, str]:
    """
    Загружает словарь замен:
    оригинальный термин -> вымышленный термин.
    """
    with open(file_path, "r", encoding="utf-8") as file:
        return json.load(file)


def download_fandom_page_html(page_title: str) -> str:
    api_url = "https://warhammer40k.fandom.com/ru/api.php"

    params = {
        "action": "parse",
        "page": page_title,
        "prop": "text",
        "format": "json",
        "formatversion": "2",
    }

    headers = {
        "User-Agent": "RAGKnowledgeBaseBuilder/1.0 educational project"
    }

    response = requests.get(api_url, params=params, headers=headers, timeout=30)
    response.raise_for_status()

    data = response.json()

    if "error" in data:
        raise ValueError(f"Ошибка API Fandom: {data['error']}")

    return data["parse"]["text"]


def clean_html_to_text(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")

    # Удаляем мусорные блоки
    for tag in soup(["script", "style", "nav", "footer", "header", "aside", "noscript"]):
        tag.decompose()

    # Удаляем типичные служебные блоки Fandom/Wiki
    for selector in [
        ".page-header__categories",
        ".page-footer",
        ".global-footer",
        ".wikia-bar",
        ".mcf-wrapper",
        ".portable-infobox",
        ".toc",
        ".references",
        ".mw-editsection",
        ".advertisement",
        ".fandom-sticky-header",
        ".gallery",
        ".wikia-gallery",
        ".mediaContainer",
        ".video-thumbnail",
    ]:
        for element in soup.select(selector):
            element.decompose()

    for element in soup.select("table, figure"):
        element_text = " ".join(element.stripped_strings)
        if is_media_or_file_line(element_text):
            element.decompose()

    # Пытаемся найти основной контент
    main_content = (
        soup.select_one("main")
        or soup.select_one("article")
        or soup.select_one(".mw-parser-output")
        or soup.select_one(".page-content")
        or soup.body
    )

    if main_content is None:
        return ""

    text = "\n".join(main_content.stripped_strings)

    return normalize_text(text)


def normalize_text(text: str) -> str:
    text = text.replace("\xa0", " ")

    tail_section_titles = {
        "Галерея",
        "Источники",
        "Примечания",
        "Ссылки",
        "Внешние ссылки",
        "Навигация",
    }

    lines = []
    for line in text.splitlines():
        line = line.strip()

        if not line:
            continue

        # Можно расширять список мусорных фраз под конкретный сайт
        bad_phrases = [
            "Advertisement",
            "Sign In",
            "Register",
            "Explore",
            "Navigation",
            "Fandom Apps",
            "Take your favorite fandoms with you",
        ]

        if any(bad_phrase.lower() in line.lower() for bad_phrase in bad_phrases):
            continue

        if line in tail_section_titles:
            break

        if is_media_or_file_line(line):
            continue

        lines.append(line)

    text = "\n".join(lines)

    # Убираем повторяющиеся пустые строки
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Убираем лишние пробелы
    text = re.sub(r"[ \t]{2,}", " ", text)

    return text.strip()


def is_media_or_file_line(line: str) -> bool:
    normalized_line = line.lower()

    if "fandom.com" in normalized_line and (
            "/файл:" in normalized_line
            or "%d1%84%d0%b0%d0%b9%d0%bb:" in normalized_line
    ):
        return True

    media_extensions = (".mp3", ".mp4", ".ogg", ".webm", ".wav")
    return any(extension in normalized_line for extension in media_extensions)


def replace_terms(text: str, terms_map: dict[str, str]) -> str:
    sorted_terms = sorted(terms_map.items(), key=lambda item: len(item[0]), reverse=True)

    for original, replacement in sorted_terms:
        pattern = re.compile(re.escape(original), flags=re.IGNORECASE)
        text = pattern.sub(replacement, text)

    return text


def make_safe_filename(page_title: str, index: int) -> str:
    name = page_title.strip()
    name = re.sub(r"[^a-zA-Z0-9а-яА-ЯёЁ_-]+", "_", name)
    name = name.strip("_").lower()

    return f"{index:03d}_{name}.md"


def save_document(output_path: Path, title: str, source_url: str, text: str) -> None:
    content = f"""# {title}

Источник: {source_url}

---

{text}
"""

    output_path.write_text(content, encoding="utf-8")


def extract_title_from_text(text: str, fallback: str) -> str:
    for line in text.splitlines():
        line = line.strip()
        if line:
            return line[:120]

    return fallback


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)

    page_titles = load_page_titles(URLS_FILE)
    terms_map = load_terms_map(TERMS_MAP_FILE)

    print(f"Найдено страниц: {len(page_titles)}")
    print(f"Терминов для замены: {len(terms_map)}")
    print(f"Папка вывода: {OUTPUT_DIR.resolve()}")

    for index, page_title in enumerate(page_titles, start=1):
        print(f"\n[{index}/{len(page_titles)}] Обработка: {page_title}")

        try:
            html = download_fandom_page_html(page_title)
            clean_text = clean_html_to_text(html)

            if len(clean_text) < 500:
                print("  ⚠️ Текст слишком короткий. Возможно, страница плохо обработалась.")
                continue

            replaced_text = replace_terms(clean_text, terms_map)

            title = extract_title_from_text(replaced_text, fallback=f"Document {index}")
            filename = make_safe_filename(page_title, index)
            output_path = OUTPUT_DIR / filename

            source_url = f"https://warhammer40k.fandom.com/ru/wiki/{page_title}"

            save_document(
                output_path=output_path,
                title=title,
                source_url=source_url,
                text=replaced_text,
            )

            print(f"  ✅ Сохранено: {output_path}")

        except requests.RequestException as error:
            print(f"Ошибка скачивания: {error}")

        except Exception as error:
            print(f"Ошибка обработки: {error}")

        time.sleep(REQUEST_DELAY_SECONDS)

    print("\nГотово.")


if __name__ == "__main__":
    main()
