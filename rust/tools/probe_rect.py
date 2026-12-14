import fitz
doc = fitz.open()
page = doc.new_page(width=400, height=300)
page.insert_text((10,10), "x")
cxref = page.get_contents()[0]
stream = b"""
q
10 10 40 10 m 40 10 l 40 40 l 10 40 l h f
q
40 40 m 40 10 l 10 10 l 10 40 l h f
q
100 40 m 100 10 l 130 10 l 130 40 l h f
q
200 10 m 230 10 l 230 40 l 200 40 l h f
Q
Q
Q
Q
"""
doc.update_stream(cxref, stream)
for d in page.get_drawings():
    print("rect", tuple(round(v,1) for v in d["rect"]), "items", [it[0] for it in d["items"]])
