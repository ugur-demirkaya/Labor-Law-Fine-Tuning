"""PDF → text extraction."""
from pathlib import Path

from pypdf import PdfReader


def extract_text_from_pdf(pdf_path: str | Path) -> str:
    """PDF dosyasından tüm sayfaların metnini çıkarır.

    Türkçe karakter desteği için pypdf kullanır.
    """
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF bulunamadı: {pdf_path}")

    reader = PdfReader(str(pdf_path))
    pages_text: list[str] = []

    for i, page in enumerate(reader.pages):
        try:
            text = page.extract_text() or ""
        except Exception as e:
            print(f"[loader] Sayfa {i} okunamadı: {e}")
            text = ""

        if text.strip():
            pages_text.append(text)

    full_text = "\n\n".join(pages_text)
    print(f"[loader] {len(reader.pages)} sayfa, {len(full_text)} karakter çıkarıldı")
    return full_text


def extract_text_from_bytes(pdf_bytes: bytes, filename: str = "uploaded.pdf") -> str:
    """Bytes olarak gelen PDF'i parse eder (upload endpoint'i için)."""
    import io

    reader = PdfReader(io.BytesIO(pdf_bytes))
    pages_text: list[str] = []

    for i, page in enumerate(reader.pages):
        try:
            text = page.extract_text() or ""
        except Exception as e:
            print(f"[loader] Sayfa {i} okunamadı: {e}")
            text = ""

        if text.strip():
            pages_text.append(text)

    full_text = "\n\n".join(pages_text)
    print(f"[loader] {filename}: {len(reader.pages)} sayfa, {len(full_text)} karakter")
    return full_text
