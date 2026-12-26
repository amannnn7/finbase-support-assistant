from app.ingest import load_chunks

chunks = load_chunks()


def test_all_documents_loaded():
    assert len({c["source"] for c in chunks}) == 6


def test_foreclosure_cites_correct_section():
    assert any(c["section"].startswith("Section 6.2") and "3%" in c["text"] for c in chunks)


def test_case_numbers_removed():
    assert not any("Operational case" in c["text"] for c in chunks)
