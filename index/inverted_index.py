import base64
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem.snowball import SnowballStemmer
from pyroaring import BitMap
from index.utils import Bor, KGramIndex
from collections import defaultdict

from lsm.lsm_tree import LSMTree 

class TextProcessor:
    def __init__(self, language='russian'):
        nltk.download('stopwords', quiet=True)
        
        self.stop_words = set(stopwords.words(language))
        self.stemmer = SnowballStemmer(language)
        self.word_regex = re.compile(r'[а-яА-ЯёЁa-zA-Z]+')

    def process(self, text):
        words = self.word_regex.findall(text.lower())
        processed_terms = [self.stemmer.stem(w) for w in words if w not in self.stop_words]
        return processed_terms



class InvertedIndex:
    def __init__(self):
        self.db = LSMTree()
        self.processor = TextProcessor()
        self.bor = Bor()
        self.kgram = KGramIndex(k=3)
        self.buffer = defaultdict(BitMap)

    def _get_bitmap_from_db(self, term):
        val_str = self.db.get(term)
        if val_str is None:
            return BitMap()
        binary_data = base64.b64decode(val_str)
        return BitMap.deserialize(binary_data)

    def _save_bitmap(self, term: str, bitmap: BitMap):
        binary_data = bitmap.serialize()
        val_str = base64.b64encode(binary_data).decode('utf-8')
        self.db.put(term, val_str)

    def add_document(self, doc_id: int, text: str):
        words = self.processor.word_regex.findall(text.lower())
        
        for word in words:
            if word in self.processor.stop_words:
                continue
            
            self.bor.insert(word)
            self.kgram.insert(word)
            
            stemmed_token = self.processor.stemmer.stem(word)
            
            self.buffer[stemmed_token].add(doc_id)

    def flush(self):
        for term, buffered_bm in self.buffer.items():
            db_bm = self._get_bitmap_from_db(term)
            db_bm |= buffered_bm
            self._save_bitmap(term, db_bm)
        
        self.buffer.clear()

    def _get_bitmap(self, term):
        db_bm = self._get_bitmap_from_db(term)
        if term in self.buffer:
            return db_bm | self.buffer[term]
        return db_bm

    def search(self, query_text: str, operator="AND") -> list[int]:
        raw_terms = query_text.lower().split()
        if not raw_terms:
            return []

        term_bitmaps = []

        for raw_term in raw_terms:
            matched_stems = set()
            
            if raw_term.endswith('*') and raw_term.count('*') == 1:
                search_prefix = raw_term[:-1]
                matched_originals = self.bor.find_words_with_prefix(search_prefix)
                for word in matched_originals:
                    matched_stems.add(self.processor.stemmer.stem(word))
                    
            elif '*' in raw_term:
                matched_originals = self.kgram.search_wildcard(raw_term)
                for word in matched_originals:
                    matched_stems.add(self.processor.stemmer.stem(word))
                    
            else:
                processed = self.processor.process(raw_term)
                if processed:
                    matched_stems.add(processed[0])
            
            combined_bm = BitMap()
            for stem in matched_stems:
                bm = self._get_bitmap(stem)
                combined_bm |= bm
            
            term_bitmaps.append(combined_bm)

        if not term_bitmaps:
            return []

        result_bm = term_bitmaps[0]
        for bm in term_bitmaps[1:]:
            if operator == "AND":
                result_bm &= bm
            elif operator == "OR":
                result_bm |= bm

        return list(result_bm)