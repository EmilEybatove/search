import re

class BorNode:
    def __init__(self):
        self.children = {}
        self.is_end_of_word = False

class Bor:
    def __init__(self):
        self.root = BorNode()

    def insert(self, word: str):
        node = self.root
        for char in word:
            if char not in node.children:
                node.children[char] = BorNode()
            node = node.children[char]
        node.is_end_of_word = True

    def _dfs(self, node: BorNode, prefix: str, results: list):
        if node.is_end_of_word:
            results.append(prefix)
        for char, next_node in node.children.items():
            self._dfs(next_node, prefix + char, results)

    def find_words_with_prefix(self, prefix: str) -> list[str]:
        node = self.root
        for char in prefix:
            if char not in node.children:
                return []
            node = node.children[char]
        
        results = []
        self._dfs(node, prefix, results)
        return results


class KGramIndex:
    def __init__(self, k=3):
        self.k = k
        self.index = {}
        self.all_words = set()

    def _get_kgrams(self, text: str) -> list[str]:
        kgrams = []
        for i in range(len(text) - self.k + 1):
            kgrams.append(text[i:i + self.k])
        return kgrams

    def insert(self, word: str):
        self.all_words.add(word)
        padded_word = f"${word}$"
        for kgram in self._get_kgrams(padded_word):
            if kgram not in self.index:
                self.index[kgram] = set()
            self.index[kgram].add(word)

    def search_wildcard(self, pattern: str) -> list[str]:
        regex_pattern = f"^{pattern.replace('*', '.*')}$"
        compiled_regex = re.compile(regex_pattern)

        padded_pattern = f"${pattern}$"
        chunks = padded_pattern.split('*')
        
        query_kgrams = []
        for chunk in chunks:
            if len(chunk) >= self.k:
                query_kgrams.extend(self._get_kgrams(chunk))

        if not query_kgrams:
            candidates = self.all_words
        else:
            candidates = set(self.index.get(query_kgrams[0], set()))
            for kgram in query_kgrams[1:]:
                candidates = candidates.intersection(self.index.get(kgram, set()))

        result = [word for word in candidates if compiled_regex.match(word)]
        return result


class PostingsCompressor:
    @staticmethod
    def vbyte_encode(numbers):
        out = bytearray()
        for n in numbers:
            while True:
                b = n & 127
                n >>= 7
                if n:
                    out.append(b | 128)
                else:
                    out.append(b)
                    break
        return bytes(out)

    @staticmethod
    def vbyte_decode(data: bytes) -> list[int]:
        numbers = []
        n = 0
        shift = 0
        for byte in data:
            n |= (byte & 127) << shift
            if not (byte & 128):
                numbers.append(n)
                n = 0
                shift = 0
            else:
                shift += 7
        return numbers

    @classmethod
    def serialize(cls, postings_dict: dict) -> bytes:
        sorted_docs = sorted(postings_dict.items(), key=lambda x: int(x[0]))
        
        flat_numbers = []
        last_doc_id = 0
        
        for str_doc_id, positions in sorted_docs:
            doc_id = int(str_doc_id)
            
            flat_numbers.append(doc_id - last_doc_id)
            last_doc_id = doc_id
            
            flat_numbers.append(len(positions))
            
            last_pos = 0
            for pos in positions:
                flat_numbers.append(pos - last_pos)
                last_pos = pos
                
        return cls.vbyte_encode(flat_numbers)

    @classmethod
    def deserialize(cls, data: bytes) -> dict:
        if not data:
            return {}
            
        numbers = cls.vbyte_decode(data)
        postings_dict = {}
        
        i = 0
        last_doc_id = 0
        
        while i < len(numbers):
            doc_id = last_doc_id + numbers[i]
            last_doc_id = doc_id
            i += 1
            
            pos_count = numbers[i]
            i += 1
            
            positions = []
            last_pos = 0
            for _ in range(pos_count):
                pos = last_pos + numbers[i]
                positions.append(pos)
                last_pos = pos
                i += 1
                
            postings_dict[str(doc_id)] = positions
            
        return postings_dict
    

    @staticmethod
    def vbyte_decode_lazy(data: bytes):
        n = 0
        shift = 0
        for byte in data:
            n |= (byte & 127) << shift
            if not (byte & 128):
                yield n
                n = 0
                shift = 0
            else:
                shift += 7

    @classmethod
    def deserialize_lazy(cls, data: bytes):
        if not data:
            return
            
        iterator = cls.vbyte_decode_lazy(data)
        last_doc_id = 0
        
        try:
            while True:
                doc_delta = next(iterator)
                doc_id = last_doc_id + doc_delta
                last_doc_id = doc_id
                
                pos_count = next(iterator)
                positions = []
                last_pos = 0
                for _ in range(pos_count):
                    pos = last_pos + next(iterator)
                    positions.append(pos)
                    last_pos = pos
                    
                yield str(doc_id), positions
        except StopIteration:
            pass