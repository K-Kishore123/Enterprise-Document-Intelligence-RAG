"""Shared chunking, embedding and index persistence utilities."""
from pathlib import Path
import json,numpy as np
from sentence_transformers import SentenceTransformer

MODEL_NAME="sentence-transformers/all-MiniLM-L6-v2"
INDEX=Path("storage/index.npz"); META=Path("storage/chunks.json")

def chunk_text(text,size=900,overlap=150):
 text=" ".join(text.split()); out=[]
 if not text: return out
 step=max(1,size-overlap)
 for start in range(0,len(text),step):
  part=text[start:start+size]
  if part: out.append(part)
  if start+size>=len(text): break
 return out

def load_embedder(): return SentenceTransformer(MODEL_NAME)

def save_index(chunks,metadata,model=None):
 if not chunks: raise ValueError("No text chunks were extracted.")
 model=model or load_embedder()
 vectors=model.encode(chunks,normalize_embeddings=True,show_progress_bar=True)
 Path("storage").mkdir(exist_ok=True)
 np.savez_compressed(INDEX,vectors=vectors)
 META.write_text(json.dumps({"chunks":chunks,"metadata":metadata},ensure_ascii=False,indent=2),encoding="utf-8")

def load_index():
 if not INDEX.exists() or not META.exists(): raise FileNotFoundError("Index missing. Run python -m src.ingest first.")
 vectors=np.load(INDEX)["vectors"]; payload=json.loads(META.read_text(encoding="utf-8"))
 return vectors,payload["chunks"],payload["metadata"]

def retrieve(question,top_k=5):
 vectors,chunks,metadata=load_index(); model=load_embedder()
 q=model.encode([question],normalize_embeddings=True)[0]
 scores=vectors@q; ids=np.argsort(scores)[::-1][:top_k]
 return [{"score":float(scores[i]),"text":chunks[i],**metadata[i]} for i in ids]
