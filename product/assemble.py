"""Add bookmarks and document metadata to the local print of architecture.html."""

from pathlib import Path

from pypdf import PdfReader, PdfWriter
from pypdf.generic import Fit, NameObject, TextStringObject

here = Path(__file__).parent
src = here.parent / "private" / "architecture-print.pdf"
chapters = [
    "Цель продукта",
    "Работа специалиста",
    "Архитектура и расчёт",
    "Хранение и версии",
    "Контракт HTTP API",
    "Запросы и ответы",
    "Время, память и диск",
    "Доступ и сбои",
    "Пилот и развитие",
]
pdf = PdfReader(src)
assert len(pdf.pages) == len(chapters), len(pdf.pages)
writer = PdfWriter(clone_from=pdf)
writer.add_metadata(
    {
        "/Title": "Пересказы за 48 часов. Архитектура рабочего места специалиста",
        "/Author": "Изуткина Александра, 617 гр.",
    }
)
writer.root_object[NameObject("/Lang")] = TextStringObject("ru-RU")
for i, name in enumerate(chapters):
    writer.add_outline_item(f"{i + 1:02d}. {name}", i, fit=Fit.fit())
out = here / "architecture.pdf"
writer.write(out)
result = PdfReader(out)
assert len(result.outline) == len(chapters)
assert len(result.pages[0]["/Annots"]) >= 8
for i, p in enumerate(result.pages):
    data = p.extract_text()
    assert f"{i + 1:02d} / 09" in " ".join(data.split()), (i, data[-60:])
    assert "file:///" not in str([ref.get_object().get("/A") for ref in p["/Annots"]])
print(len(result.pages), "pages and bookmarks verified")
