import os
import struct
import hashlib
import bisect
import shutil
import json
import heapq
import math

MEMTABLE_MAX_SIZE = 100
INDEX_BLOCK_SIZE = 4 * 1024
DATA_DIR = "data"

def rebuild_dir():
    if os.path.exists(DATA_DIR):
        shutil.rmtree(DATA_DIR)
    os.makedirs(DATA_DIR)
    

class BloomFilter:
    def __init__(self, expected_items=1000, fpr=0.01, size=None, hash_count=None):
        if size and hash_count:
            self.size = size
            self.hash_count = hash_count
        else:
            expected_items = max(1, expected_items)
            
            m = -(expected_items * math.log(fpr)) / (math.log(2) ** 2)
            k = (m / expected_items) * math.log(2)
            
            self.size = max(1, int(m))
            self.hash_count = max(1, int(k))
        self.bit_array = 0

    def add(self, string):
        for seed in range(self.hash_count):
            index = self.hash(string, seed) % self.size
            self.bit_array |= (1 << index)

    def __contains__(self, string):
        for seed in range(self.hash_count):
            index = self.hash(string, seed) % self.size
            if not (self.bit_array & (1 << index)):
                return False
        return True

    def hash(self, string, seed):
        h = hashlib.md5(f"{string}{seed}".encode()).hexdigest()
        return int(h, 16)

    def to_dict(self):
        return {"size": self.size, "hash_count": self.hash_count, "bit_array": hex(self.bit_array)}

    
def bf_from_dict(data):
    bf = BloomFilter(data["size"], data["hash_count"])
    bf.bit_array = int(data["bit_array"], 16)
    return bf

class SSTable:
    def __init__(self, filename):
        self.filename = filename
        self.index_filename = filename + "_meta"
        self.bloom = None
        self.sparse_index = []
        self.sparse_keys = []
        self.item_count = 0
        
        if os.path.exists(self.index_filename):
            with open(self.index_filename, 'r') as f:
                meta = json.load(f)
                self.bloom = bf_from_dict(meta['bloom'])
                self.sparse_index = meta['sparse_index']
                self.sparse_keys = [item[0] for item in self.sparse_index]
                self.item_count = meta.get('item_count', 0)

    @classmethod
    def create(cls, data_iterator, segment_id, size = 1000):
        filename = DATA_DIR + "/" + str(segment_id)
        sst = cls(filename)
        sst.item_count = size
        sst.bloom = BloomFilter(expected_items=size, fpr=0.01)
        sst.sparse_index = []
        sst.sparse_keys = []
        last_index_pos = 0

        with open(filename, 'wb') as f:
            for key, value in data_iterator:
                sst.bloom.add(key)
                
                current_pos = f.tell()
                
                if current_pos == 0 or (current_pos - last_index_pos >= INDEX_BLOCK_SIZE):
                    sst.sparse_index.append((key, current_pos))
                    sst.sparse_keys.append(key)
                    last_index_pos = current_pos
                
                k_bytes = key.encode('utf-8')
                v_bytes = value.encode('utf-8')
                f.write(struct.pack('I', len(k_bytes)))
                f.write(k_bytes)
                f.write(struct.pack('I', len(v_bytes)))
                f.write(v_bytes)
        
        sst.save_metadata()
        return sst

    def save_metadata(self):
        meta = {
            'bloom': self.bloom.to_dict(),
            'sparse_index': self.sparse_index,
            'item_count': self.item_count
        }
        with open(self.index_filename, 'w') as f:
            json.dump(meta, f)

    def to_iter(self):

        with open(self.filename, 'rb') as f:
            while True:
                len_bytes = f.read(4)
                if not len_bytes:
                    break 
                k_len = struct.unpack('I', len_bytes)[0]
                key = f.read(k_len).decode('utf-8')
                
                v_len_bytes = f.read(4)
                if not v_len_bytes:
                    break
                v_len = struct.unpack('I', v_len_bytes)[0]
                val = f.read(v_len).decode('utf-8')
                
                yield key, val

    def get(self, search_key):
        if not self.bloom or search_key not in self.bloom:
            return None

        idx = bisect.bisect_right(self.sparse_keys, search_key)
        
        if idx == 0:
            return None
        
        start = self.sparse_index[idx - 1][1]
        
        end = None 
        if idx < len(self.sparse_index):
            end = self.sparse_index[idx][1]

        with open(self.filename, 'rb') as f:
            f.seek(start)
            while True:
                if end and f.tell() >= end:
                    return None
                
                lb = f.read(4)
                if not lb:
                    break
                k_len = struct.unpack('I', lb)[0]
                curr_key = f.read(k_len).decode('utf-8')
                
                v_len = struct.unpack('I', f.read(4))[0]
                
                if curr_key == search_key:
                    return f.read(v_len).decode('utf-8')
                
                if curr_key > search_key:
                    return None
                
                f.seek(v_len, 1)
        return None
    

    def scan(self, start_key, end_key):
        idx = bisect.bisect_right(self.sparse_keys, start_key)
        
        start_offset = 0
        if idx > 0:
            start_offset = self.sparse_index[idx - 1][1]

        with open(self.filename, 'rb') as f:
            f.seek(start_offset)
            
            while True:
                lb = f.read(4)
                if not lb:
                    break
                k_len = struct.unpack('I', lb)[0]
                key = f.read(k_len).decode('utf-8')
                
                v_len_bytes = f.read(4)
                if not v_len_bytes:
                    break
                v_len = struct.unpack('I', v_len_bytes)[0]
                val = f.read(v_len).decode('utf-8')
                
                if key > end_key:
                    break
                
                if key >= start_key:
                    yield key, val

class LSMTree:
    def __init__(self):
        self.memtable = {}
        self.sstables = [] 
        self.segment_counter = 0
        self.compaction_threshold = 4

        if not os.path.exists(DATA_DIR):
            os.makedirs(DATA_DIR, exist_ok=True)

    def put(self, key, value):
        self.memtable[key] = value
        if len(self.memtable) >= MEMTABLE_MAX_SIZE:
            self.flush()

    def flush(self):
        if not self.memtable:
            return
        
        
        sstable = SSTable.create(iter(sorted(self.memtable.items())), self.segment_counter, size=len(self.memtable))
        self.sstables.insert(0, sstable)
        
        self.memtable = {}
        self.segment_counter += 1
        self._check_compaction()

    def _check_compaction(self):
        tiers = {}
        for sst in self.sstables:
            tier = int(math.log(max(1, sst.item_count), self.compaction_threshold))
            if tier not in tiers:
                tiers[tier] = []
            tiers[tier].append(sst)

        for tier, tables in tiers.items():
            if len(tables) >= self.compaction_threshold:
                self.compact(tables)
                self._check_compaction() 
                break

    def compact(self, tables_to_merge):
        
        def priority_iter(iterator, priority):
            for k, v in iterator:
                yield k, priority, v

        iterators = []
        for sst in tables_to_merge:
            priority = self.sstables.index(sst)
            iterators.append(priority_iter(sst.to_iter(), priority))

        merged = heapq.merge(*iterators)

        def data_iter():
            last_key = None
            for key, _, val in merged:
                if key != last_key:
                    yield key, val
                    last_key = key
        
        total_size = sum(sst.item_count for sst in tables_to_merge)
        
        new_sst = SSTable.create(data_iter(), self.segment_counter, size=total_size)

        insert_index = self.sstables.index(tables_to_merge[0])
        
        for sst in list(tables_to_merge): 
            self.sstables.remove(sst)
            os.remove(sst.filename)
            os.remove(sst.index_filename)
            
        self.sstables.insert(insert_index, new_sst)
        self.segment_counter += 1

    def get(self, key):
        if key in self.memtable:
            return self.memtable[key]
        
        for sstable in self.sstables:
            res = sstable.get(key)
            if res is not None:
                return res
        return None



    def scan(self, start_key, end_key):
        iterators = []

        def priority_iter(it, priority):
            for k, v in it:
                yield k, priority, v

        mem_data = sorted(
            [(k, v) for k, v in self.memtable.items() if start_key <= k <= end_key]
        )
        iterators.append(priority_iter(mem_data, -1))

        for i, sst in enumerate(self.sstables):
            iterators.append(priority_iter(sst.scan(start_key, end_key), i))

        merged = heapq.merge(*iterators)

        last_key = None
        for key, _, val in merged:
            if key != last_key:
                yield key, val
                last_key = key
