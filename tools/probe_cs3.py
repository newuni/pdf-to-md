import fitz, sys
doc = fitz.open(sys.argv[1])
print("obj15:", doc.xref_object(15))
