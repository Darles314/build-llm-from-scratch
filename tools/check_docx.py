import sys, zipfile, os, xml.etree.ElementTree as ET
sys.stdout.reconfigure(encoding="utf-8")
for p in sys.argv[1:]:
    z = zipfile.ZipFile(p)
    bad = []
    for n in z.namelist():
        try:
            ET.fromstring(z.read(n))
        except Exception:
            bad.append(n)
    d = z.read("word/document.xml").decode("utf-8")
    print(f"{p:52s} size={os.path.getsize(p):6d} tables={d.count('<w:tbl>'):3d} rows={d.count('<w:tr>'):3d} parts={len(z.namelist())} XML_loi={bad}")
