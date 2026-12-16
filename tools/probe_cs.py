import fitz, sys
doc = fitz.open(sys.argv[1])
page = doc[0]
xref = page.xref
# page object
po = doc.xref_object(xref)
print("PAGE OBJ:\n", po)
# resources
import re
m = re.search(r"/Resources\s+(\d+) 0 R", po)
if m:
    r = int(m.group(1))
    print("RESOURCES xref", r)
    print(doc.xref_object(r))
