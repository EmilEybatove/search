import pytest
import os
import shutil
import random
from lsm_tree import LSMTree, DATA_DIR, rebuild_dir

@pytest.fixture
def tree():
    rebuild_dir()
    tree = LSMTree()
    yield tree
    if os.path.exists(DATA_DIR):
        shutil.rmtree(DATA_DIR)

def test_simple_put_get(tree):
    tree.put("a", "b")
    assert tree.get("a") == "b"
    assert tree.get("c") is None

def test_flush_to_disk(tree):
    for i in range(150):
        tree.put(f"key_{i}", f"val_{i}")
    
    assert len(tree.sstables) >= 1
    assert os.path.exists(os.path.join(DATA_DIR, "0"))
    
    assert tree.get("key_0") == "val_0"
    assert tree.get("key_149") == "val_149"

def test_overwrite_logic(tree):
    tree.put("key1", "v1")
    tree.flush()
    
    tree.put("key1", "v2")
    tree.flush()
    
    assert tree.get("key1") == "v2"

def test_explicit_compaction(tree):
    tree.put("key1", "v1")
    tree.put("key2", "v")
    tree.flush()
    
    tree.put("key1", "v2")
    tree.flush()
    
    assert len(tree.sstables) == 2
    
    tree.compact(tree.sstables)
    
    assert len(tree.sstables) == 1
    assert tree.get("key1") == "v2"
    assert tree.get("key2") == "v"

def test_auto_compaction(tree):
    for i in range(4):
        tree.put(f"key{i}", f"val{i}")
        tree.flush()
    
    assert len(tree.sstables) == 1
    
    for i in range(4):
        assert tree.get(f"key{i}") == f"val{i}"


def test_benchmark_insert(benchmark, tree):
    def write_load():
        for i in range(10000):
            tree.put(f"{i:05d}", "x" * 100)
            
    benchmark(write_load)

def test_benchmark_get_random(benchmark, tree):
    for i in range(5000):
        tree.put(f"{i:05d}", "val")
    tree.flush()
    
    def random_read():
        k = random.randint(0, 4999)
        tree.get(f"{k:05d}")

    benchmark(random_read)

def test_benchmark_short_range_scan(benchmark, tree):
    for i in range(10000):
        tree.put(f"{i:05d}", "x" * 50)
    
    tree.flush()
    
    for i in range(0, 10000, 100):
        tree.put(f"{i:05d}", "updated")

    def scan():
        start_int = random.randint(0, 10000 - 60)
        end_int = start_int + 50
        
        start_key = f"{start_int:05d}"
        end_key = f"{end_int:05d}"
        
        list(tree.scan(start_key, end_key))

    benchmark(scan)