"""Colab notebook'unu .ipynb formatına çevirir.

Json yapısı oluşturur (Colab/Jupyter'in açabileceği format).
"""
import json
import sys
from pathlib import Path


def code_cell(source: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source.splitlines(keepends=True) if not source.endswith("\n") else source.splitlines(keepends=True),
    }


def markdown_cell(source: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": source.splitlines(keepends=True) if not source.endswith("\n") else source.splitlines(keepends=True),
    }


# Read the python file
py_file = Path(__file__).resolve().parents[2] / "training" / "finetune_colab.py"
if not py_file.exists():
    py_file = Path(r"C:\Coding\VsCode\Education\docker\project_is_kanunu\training\finetune_colab.py")

with open(py_file, "r", encoding="utf-8") as f:
    content = f.read()

# Her HÜCRE X bloğunu ayrı hücre yap
cells = []
parts = content.split("# ============================================================================")
for part in parts:
    part = part.strip()
    if not part:
        continue

    # HÜCRE X: ... başlığını al
    if "HÜCRE" in part[:50]:
        # Markdown header
        first_line = part.split("\n")[0].strip()
        if "HÜCRE 1" in first_line:
            cells.append(markdown_cell("# Fine-tune Qwen 2.5 1.5B — İş Kanunu Türkçe Hukuki Retrieve-Evaluate\n\nColab'da T4 GPU seç ve çalıştır.\n\n**Adımlar:**\n1. Runtime > Change runtime type > T4 GPU\n2. Soldaki hücreleri sırayla çalıştır\n3. `dataset.jsonl` dosyasını yükle (HÜCRE 2'de)\n4. Sonunda GGUF dosyasını indir ve Ollama'ya import et"))

        # Code cell with the content (HÜCRE X satırı hariç)
        code_content = "\n".join(part.split("\n")[1:]).strip()
        if code_content:
            cells.append(code_cell(code_content))
    else:
        # İlk giriş kısmı (markdown intro)
        if part.startswith("\"\"\"") or "Fine-tune" in part[:100]:
            continue
        if part:
            cells.append(code_cell(part))

notebook = {
    "cells": cells,
    "metadata": {
        "colab": {
            "provenance": [],
            "gpuType": "T4",
        },
        "kernelspec": {
            "display_name": "Python 3",
            "name": "python3",
            "language": "python",
        },
    },
    "nbformat": 4,
    "nbformat_minor": 0,
}

output_path = py_file.with_suffix(".ipynb")
with open(output_path, "w", encoding="utf-8") as f:
    json.dump(notebook, f, ensure_ascii=False, indent=2)

print(f"Notebook olusturuldu: {output_path}")
print(f"  Hucre sayisi: {len(cells)}")
