"""Attach the runnable materials and check a locally printed A4 paper."""

import json
from pathlib import Path

from pypdf import PdfReader, PdfWriter
from pypdf.generic import Fit, NameObject, TextStringObject

root = Path(__file__).resolve().parents[1]
nav = json.loads((root / "private/nav.json").read_text())
reader = PdfReader(root / "private/printed.pdf")
assert len(reader.pages) == len(nav) <= 25
out = PdfWriter(clone_from=reader)
out.add_metadata(
    {
        "/Title": nav[0],
        "/Author": "Александра Изуткина, группа 617",
        "/Subject": "Анализ сохранности деталей рассказа в четырёх пересказах",
    }
)
out.root_object[NameObject("/Lang")] = TextStringObject("ru-RU")
out.root_object[NameObject("/PageMode")] = NameObject("/UseOutlines")
for i, heading in enumerate(nav):
    out.add_outline_item(heading, i, fit=Fit.fit())
attachments = [root / "report/code.zip", root / "demo.html"]
for file in attachments:
    out.add_attachment(file.name, file.read_bytes())
target = root / "report/report.pdf"
with target.open("wb") as stream:
    out.write(stream)
r = PdfReader(target)
assert len(r.outline) == len(nav) and len(r.attachments) == 2
assert [r.get_destination_page_number(d) for d in r.outline] == list(range(len(nav)))
for file in attachments:
    assert r.attachments[file.name] == [file.read_bytes()]
urls = set()
for i, page in enumerate(r.pages, 1):
    text = page.extract_text().strip()
    assert text.endswith(str(i)), (i, text[-20:])
    assert not any(symbol in text for symbol in ("—", "·", "•"))
    assert not page.images
    for ref in page.get("/Annots", []):
        action = ref.get_object().get("/A")
        if action and "/URI" in action:
            urls.add(str(action["/URI"]))
assert len(urls) >= 8 and all(u.startswith("https://") for u in urls)
print(len(nav), "pages and bookmarks,", len(urls), "distinct URLs, 2 attachments")
