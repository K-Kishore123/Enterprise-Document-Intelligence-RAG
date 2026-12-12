"""Extract PDF/text documents, chunk them and build a semantic vector index."""
import argparse
from pathlib import Path
from pypdf import PdfReader
from src.common import chunk_text,save_index

def extract(path):
 if path.suffix.lower()==".pdf":
  reader=PdfReader(str(path)); result=[]
  for i,page in enumerate(reader.pages,1):
   text=page.extract_text() or ""
   result.append((text,{"source":path.name,"page":i}))
  return result
 if path.suffix.lower()==".txt":
  return [(path.read_text(encoding="utf-8",errors="ignore"),{"source":path.name,"page":None})]
 return []

def main():
 p=argparse.ArgumentParser(); p.add_argument("--input-dir",default="data/documents"); a=p.parse_args()
 root=Path(a.input_dir)
 if not root.exists(): raise SystemExit(f"Create {root} and add PDF or TXT files.")
 chunks=[]; metadata=[]
 for file in sorted(root.rglob("*")):
  if file.is_file():
   for text,meta in extract(file):
    for idx,part in enumerate(chunk_text(text)):
     chunks.append(part); metadata.append({**meta,"chunk":idx})
 if not chunks: raise SystemExit("No extractable PDF/TXT text found.")
 save_index(chunks,metadata); print(f"Indexed {len(chunks)} chunks from {a.input_dir}")
if __name__=="__main__": main()
