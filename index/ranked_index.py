import math
import struct
import base64
from collections import Counter
from index.inverted_index import TextProcessor
from lsm.lsm_tree import LSMTree

class RankedInvertedIndex:
    def __init__(self, champion_list_size=50):
        self.db = LSMTree()
        self.processor = TextProcessor()
        self.champion_list_size = champion_list_size
        
        total_docs_str = self.db.get("meta_total_docs")
        self.total_docs = int(total_docs_str) if total_docs_str else 0

    def _update_total_docs(self, increment=1):
        self.total_docs += increment
        self.db.put("meta_total_docs", str(self.total_docs))

    def _get_postings(self, key):
        val_str = self.db.get(key)
        if not val_str:
            return []
        
        b = base64.b64decode(val_str)
        return [struct.unpack('<If', b[i:i+8]) for i in range(0, len(b), 8)]

    def _save_postings(self, key, postings):
        b = bytearray()
        for doc_id, tf in postings:
            b.extend(struct.pack('<If', int(doc_id), float(tf)))
            
        self.db.put(key, base64.b64encode(b).decode('utf-8'))

    def add_document(self, doc_id: int, text: str):
        processed_terms = self.processor.process(text)
        if not processed_terms:
            return

        term_counts = Counter(processed_terms)
        doc_length = len(processed_terms)
        
        self.db.put(f"meta_doc_len_{doc_id}", str(doc_length))
        self._update_total_docs()

        for term, count in term_counts.items():
            tf = count / doc_length 
            
            df_key = f"df_{term}"
            df_str = self.db.get(df_key)
            df = int(df_str) + 1 if df_str else 1
            self.db.put(df_key, str(df))

            postings = self._get_postings(term)
            postings.append((doc_id, tf))
            self._save_postings(term, postings)

            champ_key = f"champ_{term}"
            champ_postings = self._get_postings(champ_key)
            champ_postings.append((doc_id, tf))
            
            champ_postings.sort(key=lambda x: x[1], reverse=True)
            if len(champ_postings) > self.champion_list_size:
                champ_postings = champ_postings[:self.champion_list_size]
                
            self._save_postings(champ_key, champ_postings)

    def search_top_k(self, query_text: str, k = 10) -> list[tuple[int, float]]:
        query_terms = self.processor.process(query_text)
        if not query_terms or self.total_docs == 0:
            return []

        query_counts = Counter(query_terms)
        query_length = len(query_terms)
        
        query_vector = {}
        term_idfs = {}
        
        for term, count in query_counts.items():
            df_str = self.db.get(f"df_{term}")
            df = int(df_str) if df_str else 0
            
            if df == 0:
                continue
                
            tf = count / query_length
            idf = math.log(self.total_docs / df)
            query_vector[term] = tf * idf
            term_idfs[term] = idf 

        candidates = set()
        champ_lists = {}
        
        for term in query_vector.keys():
            champ_postings = self._get_postings(f"champ_{term}")
            champ_lists[term] = champ_postings
            for doc_id, _ in champ_postings:
                candidates.add(doc_id)

        scores = []
        for doc_id in candidates:
            dot_product = 0.0

            for term, q_weight in query_vector.items():
                doc_tf = next((tf for d_id, tf in champ_lists.get(term, []) if d_id == doc_id), 0.0)
                
                if doc_tf > 0:
                    idf = term_idfs[term]
                    doc_weight = doc_tf * idf
                    
                    dot_product += q_weight * doc_weight

            if dot_product > 0:
                scores.append((doc_id, dot_product))

        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:k]