"""After printing report.html at A4 with background graphics and no system headers."""

import json
from pathlib import Path
from pypdf import PdfReader, PdfWriter
from pypdf.generic import Fit, NameObject, TextStringObject, ArrayObject

root = Path(__file__).resolve().parents[1]
nav = json.loads((root / "private" / "nav.json").read_text())
reader = PdfReader(root / "private/printed.pdf")
assert len(reader.pages) == len(nav) == 25
out = PdfWriter(clone_from=reader)
out.add_metadata(
    {
        "/Title": "Как меняется пересказ за 48 часов",
        "/Author": "Изуткина Александра, 617 гр",
        "/Subject": "Исследование динамики пересказов и архитектура рабочего места специалиста",
    }
)
out.root_object[NameObject("/Lang")] = TextStringObject("ru-RU")
out.root_object[NameObject("/PageMode")] = NameObject("/UseOutlines")
out.root_object[NameObject("/PageLayout")] = NameObject("/SinglePage")
dest = out.root_object["/Dests"]
for i, page in enumerate(out.pages):
    out.add_outline_item(f"{i + 1:02d}. {nav[i]}", i, fit=Fit.fit())
    for obj in page.get("/Annots", []):
        a = obj.get_object()
        if "/Dest" in a:
            target = dest[a["/Dest"]][0]
            a[NameObject("/Dest")] = ArrayObject([target, NameObject("/Fit")])
for file in [root / "report/code.zip", root / "demo.html"]:
    out.add_attachment(file.name, file.read_bytes())
with (root / "report/report.pdf").open("wb") as stream:
    out.write(stream)
r = PdfReader(root / "report/report.pdf")
assert len(r.outline) == len(nav) and len(r.attachments) == 2
for f in [root / "report/code.zip", root / "demo.html"]:
    assert r.attachments[f.name][0] == f.read_bytes()
assert [r.get_destination_page_number(d) for d in r.outline] == list(range(len(nav)))
pages = {p.indirect_reference.idnum: i for i, p in enumerate(r.pages)}
targets = []
urls = []
for i, p in enumerate(r.pages):
    for ref in p.get("/Annots", []):
        a = ref.get_object()
        if "/Dest" in a:
            target = pages[a["/Dest"][0].indirect_reference.idnum]
            # Ignore footer navigation when validating the contents grid.
            if not i and float(a["/Rect"][1]) > 50:
                targets.append(target)
        if "/A" in a and "/URI" in a["/A"]:
            urls.append(a["/A"]["/URI"])
assert sorted(targets) == list(range(1, len(nav)))
assert all(u.startswith("https://") for u in urls)
print(
    "Verified",
    len(r.pages),
    "pages,",
    len(set(urls)),
    f"unique URLs, {len(nav) - 1} contents entries, {len(nav)} bookmarks, 2 attachments.",
)
