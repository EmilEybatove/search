import pytest
import os
import shutil

from index.inverted_index import InvertedIndex, TextProcessor
from lsm.lsm_tree import DATA_DIR
from index.positional_index import PositionalIndex, PositionalTextProcessor
from index.utils import PostingsCompressor
from index.ranked_index import RankedInvertedIndex

# @pytest.fixture
# def setup_index():
#     if os.path.exists(DATA_DIR):
#         shutil.rmtree(DATA_DIR)
        
#     index = InvertedIndex()
#     yield index
    
#     if os.path.exists(DATA_DIR):
#         shutil.rmtree(DATA_DIR)

# def test_text_processor():
#     processor = TextProcessor()
#     text = "Это тестовый текст на который не стоит обращать внимания!"
#     tokens = processor.process(text)
#     print(tokens)
    
#     assert "на" not in tokens
#     assert "текст" in tokens
#     assert "!" not in tokens

# def test_search_and_operator(setup_index):
#     index = setup_index
#     index.add_document(1, "яблоко банан груша")
#     index.add_document(2, "банан груша апельсин")
#     index.add_document(3, "груша киви мандарин")
    
#     index.db.flush()
    
#     result = index.search("яблоко груша", operator="AND")
    
#     assert result == [1]

# def test_search_and_operator(setup_index):
#     index = setup_index
#     index.add_document(1, "яблоко банан груша")
#     index.add_document(2, "банан груша апельсин")
#     index.add_document(3, "груша киви мандарин")
    
#     index.db.flush()
    
#     result = index.search("банан киви", operator="OR")
    
#     assert result == [1,2,3]

# def test_search_empty_result(setup_index):
#     index = setup_index
#     index.add_document(1, "яблоко банан груша")
    
#     result = index.search("компьютер", operator="AND")
#     assert result == []

# def test_update_existing_bitmap(setup_index):
#     index = setup_index
    
#     index.add_document(10, "Слово")
#     index.db.flush()
    
#     index.add_document(20, "Слово")
#     index.db.flush()
    
#     result = index.search("слово", operator="AND")
#     assert set(result) == {10, 20}


# def test_prefix_search(setup_index):
#     index = setup_index
#     index.add_document(1, "свежий апельсин")
#     index.add_document(2, "апельсиновый сок")
#     index.add_document(3, "яблоко и груша")
    
#     index.db.flush()
    
#     result = index.search("апельс*", operator="OR")
#     assert set(result) == {1, 2}

# def test_wildcard_search(setup_index):
#     index = setup_index
#     index.add_document(1, "свежий апельсин")
#     index.add_document(2, "апельсиновый сок")
#     index.add_document(3, "яблоко и груша")
    
#     index.db.flush()
    
#     result = index.search("ап*ин", operator="OR")
#     assert set(result) == {1} 

# def test_mixed_search_query(setup_index):
#     index = setup_index
#     index.add_document(1, "спелый мандарин и апельсин")
#     index.add_document(2, "зеленое яблоко")
#     index.add_document(3, "просто спелый банан")
#     index.add_document(4, "яблоко и сладкий апельсин") 
    
#     index.db.flush()
    
#     result = index.search("яблок* ап*ин", operator="OR")
#     assert set(result) == {1, 2, 4}
    
#     result_and = index.search("яблок* ап*ин", operator="AND")
#     assert set(result_and) == {4}


@pytest.fixture
def setup_pos_index():
    if os.path.exists(DATA_DIR):
        shutil.rmtree(DATA_DIR)
        
    index = PositionalIndex(flush_threshold=2) 
    yield index
    
    if os.path.exists(DATA_DIR):
        shutil.rmtree(DATA_DIR)

def test_postings_compressor_basic_and_lazy():
    postings = {
        "1": [0, 5, 10], 
        "5": [2, 8, 100],
        "15": [1, 2]
    }
    
    binary_data = PostingsCompressor.serialize(postings)
    assert isinstance(binary_data, bytes)
    
    restored = PostingsCompressor.deserialize(binary_data)
    assert restored == postings
    
    iterator = PostingsCompressor.deserialize_lazy(binary_data)
    
    doc1, pos1 = next(iterator)
    assert doc1 == "1"
    assert pos1 == [0, 5, 10]
    
    doc2, pos2 = next(iterator)
    assert doc2 == "5"
    assert pos2 == [2, 8, 100]
    
    doc3, pos3 = next(iterator)
    assert doc3 == "15"
    assert pos3 == [1, 2]
    
    with pytest.raises(StopIteration):
        next(iterator)

def test_positional_processor():
    processor = PositionalTextProcessor()
    
    text = "анализ данных в системе и на сервере"
    positions = processor.process_with_positions(text)
    
    assert 0 in positions[processor.stemmer.stem("анализ")]
    assert 1 in positions[processor.stemmer.stem("данных")]
    assert 3 in positions[processor.stemmer.stem("системе")]
    assert 6 in positions[processor.stemmer.stem("сервере")]
    
    phrase_terms = processor.process_query_phrase("в системе и на сервере")
    
    assert len(phrase_terms) == 2
    assert phrase_terms[0][1] == 1
    assert phrase_terms[1][1] == 4

def test_phrase_search_exact_match(setup_pos_index):
    index = setup_pos_index
    index.add_document(1, "система управления базами данных работает стабильно")
    index.add_document(2, "управления система работает иначе")
    index.add_document(3, "база данных управления система")
    
    index.flush()
    
    result = index.search_phrase("система управления")
    assert result == [1]

    result_reverse = index.search_phrase("управления система")
    assert result_reverse == [2, 3]

def test_phrase_search_with_stopwords(setup_pos_index):
    index = setup_pos_index
    
    index.add_document(10, "ежегодный отчет по финансовым показателям")
    index.add_document(20, "отчет финансовым показателям")
    
    index.flush()
    
    result = index.search_phrase("отчет по финансовым")
    assert result == [10]

def test_phrase_search_not_found(setup_pos_index):
    index = setup_pos_index
    index.add_document(1, "новый алгоритм быстрой обработки")
    index.add_document(2, "алгоритм обработки обновлен")
    
    index.flush()
    
    assert index.search_phrase("новый алгоритм обработки") == []
    
    assert index.search_phrase("обработки алгоритм") == []
    
    assert index.search_phrase("устаревший алгоритм") == []

def test_memtable_batching(setup_pos_index):
    index = setup_pos_index
    
    index.add_document(1, "процесс резервного копирования завершен успешно")
    
    result = index.search_phrase("резервного копирования")
    assert result == [1]


@pytest.fixture
def setup_ranked_index():
    if os.path.exists(DATA_DIR):
        shutil.rmtree(DATA_DIR)
        
    index = RankedInvertedIndex(champion_list_size=10)
    yield index
    
    if os.path.exists(DATA_DIR):
        shutil.rmtree(DATA_DIR)

def test_ranked_search_basic(setup_ranked_index):
    index = setup_ranked_index
    
    index.add_document(1, "машинное обучение и нейронные сети")
    index.add_document(2, "глубокое обучение для анализа данных")
    index.add_document(3, "просто случайный текст про яблоки")
    
    index.db.flush()
    
    results = index.search_top_k("обучение", k=5)
    
    assert len(results) == 2
    doc_ids = [res[0] for res in results]
    assert 1 in doc_ids
    assert 2 in doc_ids
    assert 3 not in doc_ids

def test_ranked_search_scoring(setup_ranked_index):
    index = setup_ranked_index
    
    index.add_document(1, "пушистый кот играет с клубком")
    index.add_document(2, "кот кот кот спит весь день")
    index.add_document(3, "собака громко лает на улице")
    
    index.db.flush()
    
    results = index.search_top_k("кот", k=2)
    
    assert len(results) == 2
    
    assert results[0][0] == 2
    assert results[1][0] == 1
    
    assert results[0][1] > results[1][1]

def test_ranked_search_empty_result(setup_ranked_index):
    index = setup_ranked_index
    index.add_document(1, "яблоко банан груша")
    index.db.flush()
    
    results = index.search_top_k("компьютер", k=10)
    assert results == []