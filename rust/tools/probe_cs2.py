import fitz, sys
doc = fitz.open(sys.argv[1])
print("obj5:", doc.xref_object(5))
print("obj14:", doc.xref_object(14))
