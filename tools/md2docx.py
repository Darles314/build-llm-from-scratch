"""Chuyen file Markdown (bao cao / de cuong) sang .docx bang Python thuan (khong cai gi them).

Vi Word COM treo tren laptop nay, va de tranh cai `python-docx`/`pandoc`, file .docx duoc ghi
truc tiep theo chuan OOXML (zip + XML). Chi ho tro cac thanh markdown ma de cuong dung:
headings, doan van, danh sach, blockquote, ke gach, khoi code, bang pipe, **bold**, *italic*, `code`.

Dung:  python tools/md2docx.py <in.md> <out.docx>
"""
from __future__ import annotations

import re
import sys
import zipfile
from xml.sax.saxutils import escape

W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
CP = "http://schemas.openxmlformats.org/package/2006/metadata/core-properties"
DC = "http://purl.org/dc/elements/1.1/"

PAGE_WIDTH = 9026          # A4 tru vi tri 1080 twips moi ben
CODE_FONT = "Consolas"
BODY_FONT = "Calibri"


def _run(text: str, *, bold=False, italic=False, code=False, sz=None) -> str:
    rpr = []
    if code:
        rpr.append(f'<w:rFonts w:ascii="{CODE_FONT}" w:hAnsi="{CODE_FONT}" w:cs="{CODE_FONT}"/>')
    elif BODY_FONT:
        rpr.append(f'<w:rFonts w:ascii="{BODY_FONT}" w:hAnsi="{BODY_FONT}" w:cs="{BODY_FONT}"/>')
    if bold:
        rpr.append("<w:b/>")
    if italic:
        rpr.append("<w:i/>")
    if sz:
        rpr.append(f'<w:sz w:val="{sz}"/><w:szCs w:val="{sz}"/>')
    rpr_xml = f"<w:rPr>{''.join(rpr)}</w:rPr>" if rpr else ""
    return f'<w:r>{rpr_xml}<w:t xml:space="preserve">{escape(text)}</w:t></w:r>'


INLINE = re.compile(r"(\*\*.+?\*\*|\*[^*]+?\*|`[^`]+?`)", re.S)


def runs_from_inline(text: str, *, sz=None) -> str:
    out = []
    for part in INLINE.split(text):
        if not part:
            continue
        if part.startswith("**") and part.endswith("**"):
            out.append(_run(part[2:-2], bold=True, sz=sz))
        elif part.startswith("`") and part.endswith("`"):
            out.append(_run(part[1:-1], code=True, sz=sz))
        elif part.startswith("*") and part.endswith("*") and len(part) > 2:
            out.append(_run(part[1:-1], italic=True, sz=sz))
        else:
            out.append(_run(part, sz=sz))
    return "".join(out) or _run("")


def para(text: str, *, style=None, indent=None, shade=None, sz=None, hanging=False) -> str:
    ppr = []
    if style:
        ppr.append(f'<w:pStyle w:val="{style}"/>')
    if hanging:
        ppr.append('<w:ind w:left="360" w:hanging="360"/>')
    if indent:
        ppr.append(f'<w:ind w:left="{indent}"/>')
    if shade:
        ppr.append(f'<w:shd w:val="clear" w:color="auto" w:fill="{shade}"/>')
    ppr_xml = f"<w:pPr>{''.join(ppr)}</w:pPr>" if ppr else ""
    return f"<w:p>{ppr_xml}{runs_from_inline(text, sz=sz)}</w:p>"


def code_block(lines: list[str]) -> str:
    out = []
    for ln in lines:
        ppr = ('<w:pPr><w:shd w:val="clear" w:color="auto" w:fill="F2F2F2"/>'
               '<w:spacing w:before="0" w:after="0"/></w:pPr>')
        rpr = (f'<w:rPr><w:rFonts w:ascii="{CODE_FONT}" w:hAnsi="{CODE_FONT}" w:cs="{CODE_FONT}"/>'
               '<w:sz w:val="17"/><w:szCs w:val="17"/></w:rPr>')
        txt = escape(ln)
        out.append(f'<w:p>{ppr}<w:r>{rpr}<w:t xml:space="preserve">{txt}</w:t></w:r></w:p>')
    return "".join(out)


def hr() -> str:
    return ('<w:p><w:pPr><w:pBdr><w:bottom w:val="single" w:sz="6" w:space="1" w:color="999999"/>'
            "</w:pBdr></w:pPr></w:p>")


def table(rows: list[list[str]]) -> str:
    ncol = max(len(r) for r in rows)
    width = PAGE_WIDTH // ncol
    grid = "".join(f'<w:gridCol w:w="{width}"/>' for _ in range(ncol))
    tblpr = ('<w:tblPr><w:tblW w:w="5000" w:type="pct"/><w:tblBorders>'
             '<w:top w:val="single" w:sz="4" w:space="0" w:color="AAAAAA"/>'
             '<w:left w:val="single" w:sz="4" w:space="0" w:color="AAAAAA"/>'
             '<w:bottom w:val="single" w:sz="4" w:space="0" w:color="AAAAAA"/>'
             '<w:right w:val="single" w:sz="4" w:space="0" w:color="AAAAAA"/>'
             '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="CCCCCC"/>'
             '<w:insideV w:val="single" w:sz="4" w:space="0" w:color="CCCCCC"/>'
             "</w:tblBorders>"
             '<w:tblCellMar><w:top w:w="60" w:type="dxa"/><w:bottom w:w="60" w:type="dxa"/>'
             '<w:left w:w="80" w:type="dxa"/><w:right w:w="80" w:type="dxa"/></w:tblCellMar>'
             "</w:tblPr>")
    out = [f"<w:tbl>{tblpr}<w:tblGrid>{grid}</w:tblGrid>"]
    for i, row in enumerate(rows):
        cells = row + [""] * (ncol - len(row))
        trpr = "<w:trPr><w:tblHeader/></w:trPr>" if i == 0 else ""
        out.append(f"<w:tr>{trpr}")
        for c in cells:
            shd = '<w:shd w:val="clear" w:color="auto" w:fill="DCE3F0"/>' if i == 0 else ""
            tcpr = f'<w:tcPr><w:tcW w:w="{width}" w:type="dxa"/>{shd}</w:tcPr>'
            body = runs_from_inline(c, sz=18) if i else runs_from_inline(c, sz=18)
            if i == 0:
                body = "".join(_run(x, bold=True, sz=18) for x in [c])
            out.append(f'<w:tc>{tcpr}<w:p><w:pPr><w:spacing w:after="0"/></w:pPr>{body}</w:p></w:tc>')
        out.append("</w:tr>")
    out.append("</w:tbl>")
    out.append('<w:p><w:pPr><w:spacing w:after="0" w:line="240" w:lineRule="auto"/></w:pPr></w:p>')
    return "".join(out)


STYLES = f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:styles xmlns:w="{W}">
<w:docDefaults><w:rPrDefault><w:rPr>
<w:rFonts w:ascii="{BODY_FONT}" w:hAnsi="{BODY_FONT}" w:cs="{BODY_FONT}"/>
<w:sz w:val="21"/><w:szCs w:val="21"/><w:lang w:val="vi-VN" w:bidi="ar"/></w:rPr></w:rPrDefault>
<w:pPrDefault><w:pPr><w:spacing w:after="120" w:line="264" w:lineRule="auto"/></w:pPr></w:pPrDefault>
</w:docDefaults>
<w:style w:type="paragraph" w:default="1" w:styleId="Normal"><w:name w:val="Normal"/></w:style>
<w:style w:type="paragraph" w:styleId="Title"><w:name w:val="Title"/><w:basedOn w:val="Normal"/>
<w:pPr><w:spacing w:after="120"/><w:jc w:val="center"/></w:pPr>
<w:rPr><w:b/><w:sz w:val="36"/><w:szCs w:val="36"/><w:color w:val="1F3864"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="Heading1"><w:name w:val="heading 1"/><w:basedOn w:val="Normal"/>
<w:pPr><w:keepNext/><w:spacing w:before="240" w:after="90"/><w:outlineLvl w:val="0"/></w:pPr>
<w:rPr><w:b/><w:sz w:val="28"/><w:szCs w:val="28"/><w:color w:val="1F3864"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="Heading2"><w:name w:val="heading 2"/><w:basedOn w:val="Normal"/>
<w:pPr><w:keepNext/><w:spacing w:before="200" w:after="70"/><w:outlineLvl w:val="1"/></w:pPr>
<w:rPr><w:b/><w:sz w:val="24"/><w:szCs w:val="24"/><w:color w:val="2E5496"/></w:rPr></w:style>
<w:style w:type="paragraph" w:styleId="Heading3"><w:name w:val="heading 3"/><w:basedOn w:val="Normal"/>
<w:pPr><w:keepNext/><w:spacing w:before="160" w:after="60"/><w:outlineLvl w:val="2"/></w:pPr>
<w:rPr><w:b/><w:sz w:val="22"/><w:szCs w:val="22"/><w:color w:val="2E5496"/></w:rPr></w:style>
</w:styles>"""


def md_to_body(md: str) -> str:
    lines = md.replace("\r\n", "\n").split("\n")
    out: list[str] = []
    i = 0
    while i < len(lines):
        ln = lines[i]
        s = ln.strip()

        if s.startswith("```"):
            block = []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("```"):
                block.append(lines[i])
                i += 1
            out.append(code_block(block))
            i += 1
            continue

        if not s:
            i += 1
            continue

        if s == "---":
            out.append(hr())
            i += 1
            continue

        m = re.match(r"^(#{1,3})\s+(.*)$", s)
        if m:
            level = len(m.group(1))
            style = {1: "Title", 2: "Heading1", 3: "Heading2"}[level]
            out.append(para(m.group(2), style=style))
            i += 1
            continue

        if s.startswith("|") and i + 1 < len(lines) and re.match(r"^\|[\s:|-]+\|?\s*$", lines[i + 1].strip()):
            rows = [[c.strip() for c in s.strip("|").split("|")]]
            i += 2
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            out.append(table(rows))
            continue

        if s.startswith("> "):
            out.append(para(s[2:], indent=360))
            i += 1
            continue

        if s.startswith("- "):
            out.append(para("\u2022  " + s[2:], hanging=True))
            i += 1
            continue

        out.append(para(s))
        i += 1

    sect = ('<w:sectPr><w:pgSz w:w="11906" w:h="16838"/>'
            '<w:pgMar w:top="1080" w:right="1080" w:bottom="1080" w:left="1080" w:header="708" '
            'w:footer="708" w:gutter="0"/></w:sectPr>')
    return "".join(out) + sect


def build(md_path: str, docx_path: str, title: str) -> None:
    body = md_to_body(open(md_path, encoding="utf-8").read())
    document = (f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                f'<w:document xmlns:w="{W}"><w:body>{body}</w:body></w:document>')
    content_types = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                     '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
                     '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
                     '<Default Extension="xml" ContentType="application/xml"/>'
                     '<Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
                     '<Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>'
                     '<Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>'
                     '<Override PartName="/docProps/app.xml" ContentType="application/vnd.openxmlformats-officedocument.extended-properties+xml"/>'
                     "</Types>")
    rels = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>'
            '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/core-properties" Target="docProps/core.xml"/>'
            '<Relationship Id="rId3" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/extended-properties" Target="docProps/app.xml"/>'
            "</Relationships>")
    doc_rels = (f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
                f'<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                f'<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>'
                "</Relationships>")
    core = (f'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            f'<cp:coreProperties xmlns:cp="{CP}" xmlns:dc="{DC}">'
            f'<dc:title>{escape(title)}</dc:title><dc:creator>capstone-moe-longctx</dc:creator>'
            f'<cp:revision>1</cp:revision></cp:coreProperties>')
    app = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
           '<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties">'
           "<Application>python-md2docx</Application><AppVersion>1.0</AppVersion></Properties>")

    with zipfile.ZipFile(docx_path, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("[Content_Types].xml", content_types)
        z.writestr("_rels/.rels", rels)
        z.writestr("word/document.xml", document)
        z.writestr("word/styles.xml", STYLES)
        z.writestr("word/_rels/document.xml.rels", doc_rels)
        z.writestr("docProps/core.xml", core)
        z.writestr("docProps/app.xml", app)

    # Tu kiem thu sau khi ghi: file .docx phai la OOXML duoc cau truc, neu khong thi bai ra loi.
    import xml.etree.ElementTree as ET
    with zipfile.ZipFile(docx_path) as chk:
        for part in chk.namelist():
            try:
                ET.fromstring(chk.read(part))
            except ET.ParseError as exc:
                raise SystemExit(f"LOI XML khong hop le trong {part}: {exc}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if len(sys.argv) < 3:
        print("dung: python tools/md2docx.py <in.md> <out.docx>")
        raise SystemExit(2)
    t = open(sys.argv[1], encoding="utf-8").read().split("\n")[0].lstrip("# ").strip()
    build(sys.argv[1], sys.argv[2], t or "Tai lieu")
    print("OK:", sys.argv[2])
