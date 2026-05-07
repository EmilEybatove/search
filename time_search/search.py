import json
from index.inverted_index import LSMTree, KGramIndex, InvertedIndex, BitMap


class TimeSearch:
    def __init__(self):
        self.index = InvertedIndex()
        self.lsm = self.index.db

    def add_document(self, doc_id: int, text: str, start_date: str, end_date: str = None):
        if not end_date:
            end_date = "9999-12-31"

        self.lsm.put(f"start:{start_date}:{doc_id}", str(doc_id))
        self.lsm.put(f"end:{end_date}:{doc_id}", str(doc_id))

        doc_data = {"text": text, "start": start_date, "end": end_date}
        self.lsm.put(f"doc:{doc_id}", json.dumps(doc_data))

        self.index.add_document(doc_id, text)

    def search_in_range(self, q_start: str, q_end: str):
        result = BitMap()
        start_key = f"start:{q_start}:"
        end_key = f"start:{q_end}:\xff"
        
        for key, doc_id_str in self.lsm.scan(start_key, end_key):
            result.add(int(doc_id_str))
        return result

    def search_valid_in_range(self, q_start: str, q_end: str):
        valid_starts = BitMap()
        for key, doc_id_str in self.lsm.scan("start:0000-00-00:", f"start:{q_end}:\xff"):
            valid_starts.add(int(doc_id_str))

        valid_ends = BitMap()
        for key, doc_id_str in self.lsm.scan(f"end:{q_start}:", "end:9999-12-31:\xff"):
            valid_ends.add(int(doc_id_str))

        return valid_starts & valid_ends

    def search_boolean(self, text_query: str, date_range: tuple[str, str], condition_type="valid"):
        q_start, q_end = date_range

        text_list_results = self.index.search(text_query)
        text_bm = BitMap(text_list_results)

        if condition_type == "valid":
            date_bm = self.search_valid_in_range(q_start, q_end)
        elif condition_type == "appeared":
            date_bm = self.search_in_range(q_start, q_end)
        else:
            date_bm = BitMap()

        return text_bm & date_bm

    def boolean_query(self, query_a_bm: BitMap, query_b_bm: BitMap, operator: str):
        if operator == "AND":
            return query_a_bm & query_b_bm
        elif operator == "OR":
            return query_a_bm | query_b_bm
        elif operator == "NOT":
            return query_a_bm - query_b_bm
        return BitMap()