"""Türkçe metin için chunking stratejisi.

RecursiveCharacterTextSplitter Türkçe cümle yapısına uygun separator'larla kullanılır.
Madde / bent bazlı bölünmeyi tercih eder.
"""
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Türkçe cümle sonu işaretleri: . ! ? ve ":"
TURKISH_SEPARATORS = [
    "\n\n",          # paragraf
    "\nMadde ",      # madde başlangıcı (İş Kanunu'nda "Madde 1", "Madde 14" formatı)
    "\nBent ",       # bent başlangıcı
    "\n",            # satır sonu
    ". ",            # cümle sonu
    "? ",            # soru cümlesi
    "! ",            # ünlem cümlesi
    " ",             # kelime
    "",              # karakter
]


def chunk_turkish_text(
    text: str,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> list[Document]:
    """Türkçe metni recursive olarak chunk'lar.

    Önce "\n\n" (paragraf) ile böler, yetmezse cümle sonlarına düşer.
    Madde başlangıçları özellikle korunur (semantik bütünlük).
    """
    splitter = RecursiveCharacterTextSplitter(
        separators=TURKISH_SEPARATORS,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        is_separator_regex=False,
    )

    documents = splitter.create_documents([text])

    # Her chunk'a pozisyon metadata'sı ekle
    for i, doc in enumerate(documents):
        doc.metadata["chunk_index"] = i
        doc.metadata["source"] = "is-kanunu"

    print(f"[chunker] {len(documents)} chunk üretildi (size={chunk_size}, overlap={chunk_overlap})")
    return documents


def chunk_with_article_detection(text: str) -> list[Document]:
    """İş Kanunu gibi yapısal metinler için madde-bazlı chunking.

    'Madde X' başlangıçlarını tespit edip her maddeyi ayrı chunk yapar.
    Çok uzun maddeleri alt parçalara böler.
    """
    import re

    article_pattern = re.compile(r"\n\s*Madde\s+\d+[a-z]?\s*[-–—]?", re.MULTILINE)
    matches = list(article_pattern.finditer(text))

    if not matches:
        return chunk_turkish_text(text)

    documents: list[Document] = []
    for i, match in enumerate(matches):
        start = match.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        article_text = text[start:end].strip()

        # Madde numarasını çıkar
        article_num_match = re.search(r"Madde\s+(\d+[a-z]?)", article_text)
        article_num = article_num_match.group(1) if article_num_match else f"unknown_{i}"

        # Çok uzunsa recursive chunking uygula
        if len(article_text) > 1500:
            sub_docs = chunk_turkish_text(article_text, chunk_size=1000, chunk_overlap=200)
            for j, sub_doc in enumerate(sub_docs):
                sub_doc.metadata["article"] = article_num
                sub_doc.metadata["chunk_index"] = j
                sub_doc.metadata["source"] = "is-kanunu"
            documents.extend(sub_docs)
        else:
            doc = Document(
                page_content=article_text,
                metadata={
                    "article": article_num,
                    "chunk_index": 0,
                    "source": "is-kanunu",
                },
            )
            documents.append(doc)

    print(f"[chunker] {len(documents)} madde-bazlı chunk (toplam {len(matches)} madde tespit edildi)")
    return documents
