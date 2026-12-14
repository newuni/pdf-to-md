import fitz, sys
doc = fitz.open(sys.argv[1])
for pno in (0,1):
    page = doc[pno]
    d = page.read_contents()
    print("=== page", pno, "len", len(d))
    print(d[:800].decode("utf-8", "replace"))
