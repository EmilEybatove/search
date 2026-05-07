import pytest
import os
import shutil

from time_search.search import TimeSearch, BitMap
from lsm.lsm_tree import DATA_DIR

@pytest.fixture
def engine():
    if os.path.exists(DATA_DIR):
        shutil.rmtree(DATA_DIR)
    os.makedirs(DATA_DIR)

    search_engine = TimeSearch()
    
    search_engine.add_document(1, "hello world", "2023-01-01", "2023-12-31")
    search_engine.add_document(2, "hello kitty", "2024-01-01", "2024-06-30")
    search_engine.add_document(3, "world map", "2023-05-01", None) 
    
    return search_engine

def test_appeared_in_range(engine):
    result = engine.search_in_range("2023-01-01", "2023-12-31")
    assert 1 in result
    assert 3 in result
    assert 2 not in result

def test_valid_in_range(engine):
    result = engine.search_valid_in_range("2024-03-01", "2024-04-30")
    
    assert 1 not in result
    assert 2 in result
    assert 3 in result

def test_boolean_text_and_valid_date(engine):
    result = engine.search_boolean(
        text_query="hel*o", 
        date_range=("2024-02-01", "2024-02-28"), 
        condition_type="valid"
    )
    
    assert 1 not in result
    assert 2 in result
    assert 3 not in result

def test_boolean_arbitrary_operations(engine):
    text_list = engine.index.search("world")
    text_results = BitMap(text_list)
        
    date_results = engine.search_in_range("2024-01-01", "2024-12-31")
    
    or_result = engine.boolean_query(text_results, date_results, "OR")
    
    assert set(or_result) == {1, 2, 3}
    
    appeared_2023 = engine.search_in_range("2023-01-01", "2023-12-31")
    not_result = engine.boolean_query(text_results, appeared_2023, "NOT")
    
    assert len(not_result) == 0