from dataclass import dataclass

@dataclass
class Chunk:
    text: str
    source: str
    chunk_idx: int
    
    
def chunk_text(text:str , source:str, size:int = 1600, overlap:int = 200)-> list[Chunk]:
    chunks=[]
    i,idx=0,0
    while i < len(text):
        chunks.append(Chunk(text[i:i+size], source, idx))
        i += size - overlap
        idx += 1
    return chunks
