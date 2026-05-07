import re
import base64
from index.inverted_index import TextProcessor
from lsm.lsm_tree import LSMTree
from index.utils import PostingsCompressor

class PositionalTextProcessor(TextProcessor):
    def __init__(self, language='russian'):
        super().__init__(language)

    def process_with_positions(self, text: str):
        words = self.word_regex.findall(text.lower())
        term_positions = {}
        
        for original_pos, word in enumerate(words):
            if word not in self.stop_words:
                stemmed = self.stemmer.stem(word)
                if stemmed not in term_positions:
                    term_positions[stemmed] = []
                term_positions[stemmed].append(original_pos)
                
        return term_positions

    def process_query_phrase(self, text: str):
        words = self.word_regex.findall(text.lower())
        phrase_terms = []
        
        for original_pos, word in enumerate(words):
            if word not in self.stop_words:
                stemmed = self.stemmer.stem(word)
                phrase_terms.append((stemmed, original_pos))
                
        return phrase_terms


class PositionalIndex:
    def __init__(self, flush_threshold=1000):
        self.db = LSMTree() 
        self.processor = PositionalTextProcessor()
        
        self.memtable = {}
        self.unflushed_docs = 0
        self.flush_threshold = flush_threshold

    def add_document(self, doc_id: int, text: str):
        term_positions = self.processor.process_with_positions(text)
        
        for term, positions in term_positions.items():
            if term not in self.memtable:
                self.memtable[term] = {}
            self.memtable[term][str(doc_id)] = positions
            
        self.unflushed_docs += 1
        
        if self.unflushed_docs >= self.flush_threshold:
            self.flush()

    def flush(self):
        if not self.memtable:
            return

        for term, new_postings in self.memtable.items():
            val_str = self.db.get(term)
            if val_str:
                binary_data = base64.b64decode(val_str)
                old_postings = PostingsCompressor.deserialize(binary_data)
            else:
                old_postings = {}

            old_postings.update(new_postings)
            binary_data = PostingsCompressor.serialize(old_postings)
            val_str = base64.b64encode(binary_data).decode('utf-8')
            self.db.put(term, val_str)

        self.memtable.clear()
        self.unflushed_docs = 0

    def search_phrase(self, phrase):
        self.flush()
        
        phrase_terms = self.processor.process_query_phrase(phrase)
        if not phrase_terms:
            return []

        iterators = []
        for term, offset in phrase_terms:
            val_str = self.db.get(term)
            if not val_str:
                return []
                
            binary_data = base64.b64decode(val_str)
            
            iterator = PostingsCompressor.deserialize_lazy(binary_data)
            
            try:
                current_item = next(iterator)
            except StopIteration:
                return []
                
            iterators.append({
                "term": term,
                "offset": offset,
                "iter": iterator,
                "current": current_item
            })

        result_docs = []
        first_offset = iterators[0]["offset"]

        while True:
            max_doc_id = max(int(it["current"][0]) for it in iterators)
            all_aligned = True

            for it in iterators:
                doc_id = int(it["current"][0])
                
                while doc_id < max_doc_id:
                    try:
                        it["current"] = next(it["iter"])
                        doc_id = int(it["current"][0])
                    except StopIteration:
                        return result_docs

                if doc_id > max_doc_id:
                    all_aligned = False
                    break 

            if all_aligned:
                valid_starts = iterators[0]["current"][1]

                for it in iterators[1:]:
                    expected_shift = it["offset"] - first_offset
                    next_positions = set(it["current"][1])
                    
                    new_valid_starts = []
                    for p in valid_starts:
                        if (p + expected_shift) in next_positions:
                            new_valid_starts.append(p)
                    
                    valid_starts = new_valid_starts
                    if not valid_starts:
                        break

                if valid_starts:
                    result_docs.append(max_doc_id)

                try:
                    iterators[0]["current"] = next(iterators[0]["iter"])
                except StopIteration:
                    return result_docs