"""
Tests for document_engine.py

Covers manifest I/O, graph routing logic, file loading dispatch, and the
query_documents entry point. Ollama and ChromaDB calls are mocked throughout
so these tests run without any external services.
"""
import json
import os
import sys
import tempfile
import threading
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ---------------------------------------------------------------------------
# Manifest helpers
# ---------------------------------------------------------------------------

class TestLoadIndexManifest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        import document_engine
        self._orig = document_engine.INDEXED_FILES_PATH
        document_engine.INDEXED_FILES_PATH = os.path.join(self.tmp, "indexed_files.txt")

    def tearDown(self):
        import document_engine
        document_engine.INDEXED_FILES_PATH = self._orig

    def _path(self):
        import document_engine
        return document_engine.INDEXED_FILES_PATH

    def test_returns_empty_dict_when_file_missing(self):
        import document_engine
        result = document_engine._load_index_manifest()
        self.assertEqual(result, {})

    def test_returns_empty_dict_for_empty_file(self):
        open(self._path(), "w").close()
        import document_engine
        result = document_engine._load_index_manifest()
        self.assertEqual(result, {})

    def test_parses_valid_json_manifest(self):
        data = {"file_a.txt": {"mtime": 1.0, "size": 100}}
        with open(self._path(), "w", encoding="utf-8") as f:
            json.dump(data, f)
        import document_engine
        result = document_engine._load_index_manifest()
        self.assertEqual(result, data)

    def test_parses_legacy_newline_format(self):
        with open(self._path(), "w", encoding="utf-8") as f:
            f.write("file_a.txt\nfile_b.txt\n")
        import document_engine
        result = document_engine._load_index_manifest()
        self.assertIn("file_a.txt", result)
        self.assertIn("file_b.txt", result)

    def test_returns_empty_dict_for_corrupt_json(self):
        with open(self._path(), "w", encoding="utf-8") as f:
            f.write("{bad json")
        import document_engine
        result = document_engine._load_index_manifest()
        self.assertEqual(result, {})


class TestWriteIndexManifest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        import document_engine
        self._orig = document_engine.INDEXED_FILES_PATH
        document_engine.INDEXED_FILES_PATH = os.path.join(self.tmp, "indexed_files.txt")

    def tearDown(self):
        import document_engine
        document_engine.INDEXED_FILES_PATH = self._orig

    def test_writes_valid_json(self):
        data = {"some/file.txt": {"mtime": 123.4, "size": 500}}
        import document_engine
        document_engine._write_index_manifest(data)
        with open(document_engine.INDEXED_FILES_PATH, "r", encoding="utf-8") as f:
            loaded = json.load(f)
        self.assertEqual(loaded, data)

    def test_roundtrip(self):
        data = {"a.docx": {"mtime": 1.0, "size": 1}, "b.pdf": {"mtime": 2.0, "size": 2}}
        import document_engine
        document_engine._write_index_manifest(data)
        result = document_engine._load_index_manifest()
        self.assertEqual(result, data)


class TestGetFileSignature(unittest.TestCase):
    def test_returns_mtime_and_size(self):
        with tempfile.NamedTemporaryFile(delete=False) as f:
            f.write(b"hello world")
            path = f.name
        try:
            import document_engine
            sig = document_engine._get_file_signature(path)
            self.assertIn("mtime", sig)
            self.assertIn("size", sig)
            self.assertEqual(sig["size"], 11)
        finally:
            os.unlink(path)


class TestSignatureChanged(unittest.TestCase):
    """Change detection must ignore the 'tags' key and mtime.

    A stored manifest entry always carries 'tags' and a freshly computed
    signature never does. Comparing the two dicts whole made every file look
    updated on every startup, re-embedding the entire corpus each launch.
    """

    BASE = {"mtime": 1000.0, "size": 42, "hash": "abc123"}

    def test_identical_content_is_unchanged(self):
        import document_engine
        self.assertFalse(document_engine._signature_changed(dict(self.BASE), dict(self.BASE)))

    def test_stored_tags_key_does_not_count_as_a_change(self):
        import document_engine
        stored = dict(self.BASE, tags=["canon", "arc-1"])
        self.assertFalse(document_engine._signature_changed(stored, dict(self.BASE)))

    def test_empty_tags_list_does_not_count_as_a_change(self):
        import document_engine
        stored = dict(self.BASE, tags=[])
        self.assertFalse(document_engine._signature_changed(stored, dict(self.BASE)))

    def test_mtime_only_difference_is_unchanged(self):
        import document_engine
        stored = dict(self.BASE, tags=[])
        current = dict(self.BASE, mtime=9999.0)
        self.assertFalse(document_engine._signature_changed(stored, current))

    def test_different_hash_is_changed(self):
        import document_engine
        stored = dict(self.BASE, tags=[])
        current = dict(self.BASE, hash="different")
        self.assertTrue(document_engine._signature_changed(stored, current))

    def test_different_size_is_changed(self):
        import document_engine
        stored = dict(self.BASE, tags=[])
        current = dict(self.BASE, size=43)
        self.assertTrue(document_engine._signature_changed(stored, current))

    def test_missing_entry_is_changed(self):
        import document_engine
        self.assertTrue(document_engine._signature_changed(None, dict(self.BASE)))
        self.assertTrue(document_engine._signature_changed({}, dict(self.BASE)))

    def test_legacy_entry_without_hash_is_changed(self):
        import document_engine
        self.assertTrue(document_engine._signature_changed({"mtime": 1.0}, dict(self.BASE)))


class TestManifestRoundTripDetectsNoChange(unittest.TestCase):
    """End-to-end regression for the re-ingest-on-every-startup bug.

    Writes a real manifest entry through _update_manifest, then compares it
    against a freshly computed signature for the same untouched file. This is
    exactly what initialize_vectorstore does on startup, and it must report
    no change.
    """

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        import document_engine
        self._orig = document_engine.INDEXED_FILES_PATH
        document_engine.INDEXED_FILES_PATH = os.path.join(self.tmp, "indexed_files.txt")

    def tearDown(self):
        import document_engine
        document_engine.INDEXED_FILES_PATH = self._orig

    def _write_file(self, body=b"the lore of Ichlythene"):
        path = os.path.join(self.tmp, "lore.txt")
        with open(path, "wb") as f:
            f.write(body)
        return path

    def test_untouched_file_is_not_reingested(self):
        import document_engine
        path = self._write_file()
        document_engine._update_manifest("add", path)

        stored = document_engine._load_index_manifest()[path]
        fresh = document_engine._get_file_signature(path)

        # The stored entry carries the extra key that caused the original bug.
        self.assertIn("tags", stored)
        self.assertNotIn("tags", fresh)
        self.assertNotEqual(stored, fresh)  # whole-dict compare still differs
        self.assertFalse(document_engine._signature_changed(stored, fresh))

    def test_edited_file_is_reingested(self):
        import document_engine
        path = self._write_file()
        document_engine._update_manifest("add", path)
        stored = document_engine._load_index_manifest()[path]

        with open(path, "wb") as f:
            f.write(b"the lore of Ichlythene, revised and expanded")
        fresh = document_engine._get_file_signature(path)

        self.assertTrue(document_engine._signature_changed(stored, fresh))

    def test_tagged_file_is_not_reingested_on_next_startup(self):
        # set_tags re-queues the file immediately so chunk metadata picks up the
        # new tags; the point here is that the *next startup* must not redo it.
        import document_engine
        path = self._write_file()
        document_engine._update_manifest("add", path)
        document_engine._update_manifest("add", path, tags=["canon"])

        stored = document_engine._load_index_manifest()[path]
        fresh = document_engine._get_file_signature(path)

        self.assertEqual(stored["tags"], ["canon"])
        self.assertFalse(document_engine._signature_changed(stored, fresh))


class TestUpdateManifest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        import document_engine
        self._orig = document_engine.INDEXED_FILES_PATH
        document_engine.INDEXED_FILES_PATH = os.path.join(self.tmp, "indexed_files.txt")

    def tearDown(self):
        import document_engine
        document_engine.INDEXED_FILES_PATH = self._orig

    def test_add_action_writes_signature(self):
        with tempfile.NamedTemporaryFile(dir=self.tmp, delete=False, suffix=".txt") as f:
            f.write(b"data")
            path = f.name
        import document_engine
        document_engine._update_manifest("add", path)
        manifest = document_engine._load_index_manifest()
        self.assertIn(path, manifest)
        self.assertIn("mtime", manifest[path])

    def test_delete_action_removes_entry(self):
        with tempfile.NamedTemporaryFile(dir=self.tmp, delete=False, suffix=".txt") as f:
            f.write(b"data")
            path = f.name
        import document_engine
        document_engine._update_manifest("add", path)
        document_engine._update_manifest("delete", path)
        manifest = document_engine._load_index_manifest()
        self.assertNotIn(path, manifest)

    def test_add_nonexistent_file_does_not_crash(self):
        import document_engine
        document_engine._update_manifest("add", "/nonexistent/path/file.txt")
        manifest = document_engine._load_index_manifest()
        self.assertNotIn("/nonexistent/path/file.txt", manifest)


# ---------------------------------------------------------------------------
# Graph routing
# ---------------------------------------------------------------------------

class TestDecideToGenerate(unittest.TestCase):
    def test_returns_generate_when_documents_present(self):
        import document_engine
        state = {"documents": [MagicMock()], "loop_step": 0}
        self.assertEqual(document_engine.decide_to_generate(state), "generate")

    def test_returns_transform_query_when_no_docs_and_under_limit(self):
        import document_engine
        state = {"documents": [], "loop_step": 0}
        self.assertEqual(document_engine.decide_to_generate(state), "transform_query")

    def test_returns_generate_when_no_docs_but_at_limit(self):
        import document_engine
        state = {"documents": [], "loop_step": 3}
        self.assertEqual(document_engine.decide_to_generate(state), "generate")

    def test_returns_generate_when_loop_step_exceeds_limit(self):
        import document_engine
        state = {"documents": [], "loop_step": 5}
        self.assertEqual(document_engine.decide_to_generate(state), "generate")

    def test_missing_loop_step_defaults_to_zero(self):
        import document_engine
        state = {"documents": []}
        self.assertEqual(document_engine.decide_to_generate(state), "transform_query")


# ---------------------------------------------------------------------------
# File loading dispatch
# ---------------------------------------------------------------------------

class TestLoadDocumentByExtension(unittest.TestCase):
    def test_returns_empty_list_for_nonexistent_file(self):
        import document_engine
        result = document_engine.load_document_by_extension("/nonexistent/path/file.pdf")
        self.assertEqual(result, [])

    def test_returns_empty_list_for_unsupported_extension(self):
        with tempfile.NamedTemporaryFile(suffix=".xyz", delete=False) as f:
            path = f.name
        try:
            import document_engine
            result = document_engine.load_document_by_extension(path)
            self.assertEqual(result, [])
        finally:
            os.unlink(path)

    def _make_temp(self, suffix):
        f = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
        f.write(b"dummy content")
        f.close()
        return f.name

    def test_pdf_dispatches_to_pypdf_loader(self):
        path = self._make_temp(".pdf")
        try:
            mock_doc = MagicMock()
            with patch("document_engine.load_pdf", return_value=[mock_doc]) as mock_load:
                import document_engine
                result = document_engine.load_document_by_extension(path)
            mock_load.assert_called_once_with(path)
            self.assertEqual(result, [mock_doc])
        finally:
            os.unlink(path)

    def test_docx_dispatches_to_load_docx(self):
        path = self._make_temp(".docx")
        try:
            import document_engine
            mock_docs = [MagicMock()]
            with patch.object(document_engine, "_load_docx", return_value=mock_docs) as mock_fn:
                result = document_engine.load_document_by_extension(path)
            mock_fn.assert_called_once_with(path)
            self.assertEqual(result, mock_docs)
        finally:
            os.unlink(path)

    def test_txt_dispatches_to_text_loader(self):
        path = self._make_temp(".txt")
        try:
            mock_doc = MagicMock()
            with patch("document_engine.TextLoader") as MockLoader:
                MockLoader.return_value.load.return_value = [mock_doc]
                import document_engine
                result = document_engine.load_document_by_extension(path)
            self.assertEqual(result, [mock_doc])
        finally:
            os.unlink(path)

    def test_md_dispatches_to_text_loader(self):
        path = self._make_temp(".md")
        try:
            mock_doc = MagicMock()
            with patch("document_engine.TextLoader") as MockLoader:
                MockLoader.return_value.load.return_value = [mock_doc]
                import document_engine
                result = document_engine.load_document_by_extension(path)
            self.assertEqual(result, [mock_doc])
        finally:
            os.unlink(path)

    def test_loader_exception_returns_empty_list(self):
        path = self._make_temp(".pdf")
        try:
            with patch("document_engine.load_pdf", side_effect=RuntimeError("corrupted")):
                import document_engine
                result = document_engine.load_document_by_extension(path)
            self.assertEqual(result, [])
        finally:
            os.unlink(path)


# ---------------------------------------------------------------------------
# _load_docx — page-break tracking
# ---------------------------------------------------------------------------

class TestLoadDocx(unittest.TestCase):
    """Tests for _load_docx — returns a single Document with _page_offsets_json."""

    def _write_docx(self, items) -> str:
        """Write a .docx to a temp file.

        items is a list of:
          str                       → normal paragraph
          'page_break'              → run-level page break (empty paragraph)
          'page_break_before:text'  → paragraph with pageBreakBefore property
        """
        import docx as _docx
        from docx.oxml.ns import qn
        from docx.oxml import OxmlElement

        doc = _docx.Document()
        for p in doc.paragraphs:
            p._element.getparent().remove(p._element)

        for item in items:
            if item == 'page_break':
                p = doc.add_paragraph()
                run = p.add_run()
                br = OxmlElement('w:br')
                br.set(qn('w:type'), 'page')
                run._r.append(br)
            elif isinstance(item, str) and item.startswith('page_break_before:'):
                text = item[len('page_break_before:'):]
                p = doc.add_paragraph(text)
                pPr = p._p.get_or_add_pPr()
                pbBefore = OxmlElement('w:pageBreakBefore')
                pPr.append(pbBefore)
            else:
                doc.add_paragraph(item)

        f = tempfile.NamedTemporaryFile(suffix='.docx', delete=False)
        doc.save(f.name)
        f.close()
        return f.name

    def test_returns_single_document(self):
        path = self._write_docx(['Hello world', 'Second paragraph'])
        try:
            from document_engine import _load_docx
            docs = _load_docx(path)
        finally:
            os.unlink(path)
        self.assertEqual(len(docs), 1)

    def test_paragraphs_joined_in_content(self):
        path = self._write_docx(['Hello world', 'Second paragraph'])
        try:
            from document_engine import _load_docx
            docs = _load_docx(path)
        finally:
            os.unlink(path)
        self.assertIn('Hello world', docs[0].page_content)
        self.assertIn('Second paragraph', docs[0].page_content)

    def test_page_offsets_json_present(self):
        path = self._write_docx(['Page one', 'page_break', 'Page two'])
        try:
            from document_engine import _load_docx
            docs = _load_docx(path)
        finally:
            os.unlink(path)
        self.assertIn('_page_offsets_json', docs[0].metadata)

    def test_run_level_break_recorded_in_offsets(self):
        path = self._write_docx(['Page one', 'page_break', 'Page two'])
        try:
            from document_engine import _load_docx
            docs = _load_docx(path)
        finally:
            os.unlink(path)
        import json
        offsets = json.loads(docs[0].metadata['_page_offsets_json'])
        pages = [op[1] for op in offsets]
        self.assertIn(1, pages)  # page 1 (0-indexed) must be recorded

    def test_page_break_before_recorded_in_offsets(self):
        path = self._write_docx(['First', 'page_break_before:Second'])
        try:
            from document_engine import _load_docx
            docs = _load_docx(path)
        finally:
            os.unlink(path)
        import json
        offsets = json.loads(docs[0].metadata['_page_offsets_json'])
        pages = [op[1] for op in offsets]
        self.assertIn(1, pages)

    def test_empty_paragraphs_excluded_from_content(self):
        path = self._write_docx(['Real content', ''])
        try:
            from document_engine import _load_docx
            docs = _load_docx(path)
        finally:
            os.unlink(path)
        self.assertIn('Real content', docs[0].page_content)

    def test_source_metadata_set(self):
        path = self._write_docx(['Hello'])
        try:
            from document_engine import _load_docx
            docs = _load_docx(path)
        finally:
            os.unlink(path)
        self.assertEqual(docs[0].metadata['source'], path)

    def test_all_empty_returns_empty_list(self):
        path = self._write_docx(['', ''])
        try:
            from document_engine import _load_docx
            docs = _load_docx(path)
        finally:
            os.unlink(path)
        self.assertEqual(docs, [])

    def test_invalid_file_returns_empty(self):
        from document_engine import _load_docx
        self.assertEqual(_load_docx('/nonexistent/path/file.docx'), [])


# ---------------------------------------------------------------------------
# _enrich_page_numbers
# ---------------------------------------------------------------------------

class TestEnrichPageNumbers(unittest.TestCase):
    def _make_doc(self, start_index, offsets_pages):
        from langchain_core.documents import Document
        return Document(
            page_content='some text',
            metadata={'start_index': start_index,
                      '_page_offsets_json': json.dumps(offsets_pages)},
        )

    def test_assigns_correct_page(self):
        from document_engine import _enrich_page_numbers
        # Page 0 starts at 0, page 1 starts at 50
        doc = self._make_doc(60, [[0, 0], [50, 1]])
        result = _enrich_page_numbers([doc])
        self.assertEqual(result[0].metadata['page'], 1)

    def test_chunk_before_first_break_gets_page_zero(self):
        from document_engine import _enrich_page_numbers
        doc = self._make_doc(10, [[50, 1]])
        result = _enrich_page_numbers([doc])
        self.assertEqual(result[0].metadata['page'], 0)

    def test_removes_temp_key(self):
        from document_engine import _enrich_page_numbers
        doc = self._make_doc(0, [[0, 0]])
        result = _enrich_page_numbers([doc])
        self.assertNotIn('_page_offsets_json', result[0].metadata)

    def test_no_offsets_key_leaves_doc_unchanged(self):
        from langchain_core.documents import Document
        from document_engine import _enrich_page_numbers
        doc = Document(page_content='hello', metadata={'start_index': 0})
        result = _enrich_page_numbers([doc])
        self.assertNotIn('page', result[0].metadata)

    def test_empty_offsets_defaults_to_page_zero(self):
        from document_engine import _enrich_page_numbers
        doc = self._make_doc(0, [])
        result = _enrich_page_numbers([doc])
        self.assertEqual(result[0].metadata['page'], 0)


# ---------------------------------------------------------------------------
# query_documents entry point
# ---------------------------------------------------------------------------

class TestQueryDocuments(unittest.TestCase):
    def setUp(self):
        import document_engine
        document_engine._cache_clear()

    def _make_stream_output(self, generation="Test answer", docs=None):
        """Build the sequence of dicts that app.stream would yield."""
        if docs is None:
            docs = []
        return [
            {"retrieve": {"documents": docs, "question": "q"}},
            {"grade_documents": {"documents": docs, "question": "q"}},
            {"generate_rag": {"generation": generation, "documents": docs}},
        ]

    def test_returns_answer_string_by_default(self):
        import document_engine
        with patch.object(document_engine, "GLOBAL_VECTORSTORE", MagicMock()):
            with patch.object(document_engine.app, "stream", return_value=self._make_stream_output("Hello!")):
                result = document_engine.query_documents("some question")
        self.assertEqual(result, "Hello!")

    def test_include_sources_returns_dict_with_citations(self):
        from langchain_core.documents import Document
        mock_doc = Document(page_content="chunk text", metadata={"source": "/input/lore.pdf", "page": 0})
        import document_engine
        with patch.object(document_engine, "GLOBAL_VECTORSTORE", MagicMock()):
            with patch.object(document_engine.app, "stream",
                              return_value=self._make_stream_output("Answer", [mock_doc])):
                result = document_engine.query_documents("some question", include_sources=True)
        self.assertIsInstance(result, dict)
        self.assertIn("answer", result)
        self.assertIn("citations", result)
        self.assertEqual(result["answer"], "Answer")
        self.assertEqual(len(result["citations"]), 1)
        self.assertEqual(result["citations"][0]["file"], "lore.pdf")
        self.assertEqual(result["citations"][0]["location"], "Page 1")

    def test_returns_error_string_on_exception(self):
        import document_engine
        with patch.object(document_engine, "GLOBAL_VECTORSTORE", MagicMock()):
            with patch.object(document_engine.app, "stream", side_effect=RuntimeError("boom")):
                result = document_engine.query_documents("some question")
        self.assertIn("Error", result)

    def test_returns_error_dict_on_exception_with_include_sources(self):
        import document_engine
        with patch.object(document_engine, "GLOBAL_VECTORSTORE", MagicMock()):
            with patch.object(document_engine.app, "stream", side_effect=RuntimeError("boom")):
                result = document_engine.query_documents("q", include_sources=True)
        self.assertIsInstance(result, dict)
        self.assertIn("error", result)

    def test_handles_none_final_state(self):
        """If the graph stream yields nothing, query_documents should not crash."""
        import document_engine
        with patch.object(document_engine, "GLOBAL_VECTORSTORE", MagicMock()):
            with patch.object(document_engine.app, "stream", return_value=iter([])):
                result = document_engine.query_documents("q")
        self.assertEqual(result, "No answer generated.")

    def test_handles_none_final_state_with_include_sources(self):
        import document_engine
        with patch.object(document_engine, "GLOBAL_VECTORSTORE", MagicMock()):
            with patch.object(document_engine.app, "stream", return_value=iter([])):
                result = document_engine.query_documents("q", include_sources=True)
        self.assertIsInstance(result, dict)
        self.assertEqual(result["answer"], "No answer generated.")
        self.assertEqual(result["citations"], [])

    def test_uses_generate_rag_state_over_last_node(self):
        """generate_rag_state should win even if another node outputs last (edge case)."""
        import document_engine
        # Simulate: generate_rag fires, then some extra bookkeeping node fires after
        stream_output = [
            {"retrieve": {"documents": [], "question": "q"}},
            {"generate_rag": {"generation": "Correct answer", "documents": []}},
            {"some_other_node": {"documents": [], "question": "q"}},  # last node, wrong state
        ]
        with patch.object(document_engine, "GLOBAL_VECTORSTORE", MagicMock()):
            with patch.object(document_engine.app, "stream", return_value=iter(stream_output)):
                result = document_engine.query_documents("q")
        self.assertEqual(result, "Correct answer")

    def test_initializes_vectorstore_if_none(self):
        import document_engine
        with patch.object(document_engine, "GLOBAL_VECTORSTORE", None):
            with patch.object(document_engine, "initialize_vectorstore") as mock_init:
                with patch.object(document_engine.app, "stream",
                                  return_value=self._make_stream_output("ok")):
                    document_engine.query_documents("q")
        mock_init.assert_called_once()


# ---------------------------------------------------------------------------
# trigger_reindex
# ---------------------------------------------------------------------------

class TestTriggerReindex(unittest.TestCase):
    def test_queues_supported_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Create a mix of supported and unsupported files
            for name in ["doc.pdf", "notes.txt", "data.xlsx", "ignore.exe", "~$tmp.docx"]:
                open(os.path.join(tmp, name), "w").close()

            import document_engine
            orig_folder = document_engine.DOC_FOLDER
            document_engine.DOC_FOLDER = tmp
            try:
                count = document_engine.trigger_reindex()
            finally:
                document_engine.DOC_FOLDER = orig_folder

        # Only doc.pdf, notes.txt, data.xlsx should be queued (not .exe or ~$ temp files)
        self.assertEqual(count, 3)

    def test_returns_zero_for_empty_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            import document_engine
            orig_folder = document_engine.DOC_FOLDER
            document_engine.DOC_FOLDER = tmp
            try:
                count = document_engine.trigger_reindex()
            finally:
                document_engine.DOC_FOLDER = orig_folder
        self.assertEqual(count, 0)


# ---------------------------------------------------------------------------
# Streaming via queue
# ---------------------------------------------------------------------------

class TestStreamingQueue(unittest.TestCase):
    def _make_stream_output(self, chunks: list[str]):
        """Build app.stream output that simulates the generate_rag node."""
        from langchain_core.documents import Document
        doc = Document(page_content="text", metadata={"source": "/input/f.txt", "start_index": 0})
        # Simulate retrieve → grade → generate_rag
        return [
            {"retrieve": {"documents": [doc], "question": "q"}},
            {"grade_documents": {"documents": [doc], "question": "q"}},
            # generate_rag node returns the assembled generation; the queue is
            # filled inside generate_rag itself — we test via a real call below
            {"generate_rag": {"generation": "".join(chunks), "documents": [doc]}},
        ]

    def test_query_documents_puts_chunks_in_queue(self):
        """Token chunks and the None sentinel should appear in the stream_queue."""
        import document_engine
        import queue as q_module
        from langchain_core.documents import Document

        sq = q_module.Queue()
        doc = Document(page_content="test content", metadata={"source": "/input/f.txt", "start_index": 0})
        state = {"question": "q", "documents": [doc], "stream_queue": sq}

        # Replace the module-level rag_chain with a mock (avoids Pydantic attr restrictions)
        mock_chain = MagicMock()
        mock_chain.stream.return_value = iter(["Hello ", "world"])
        with patch.object(document_engine, "rag_chain", mock_chain):
            document_engine.generate_rag(state)

        items = []
        while not sq.empty():
            items.append(sq.get_nowait())
        self.assertIn("Hello ", items)
        self.assertIn("world", items)
        self.assertIn(None, items)

    def test_sources_footer_appended_to_queue(self):
        """A formatted Sources block should be queued after LLM chunks and before None."""
        import document_engine
        import queue as q_module
        from langchain_core.documents import Document

        sq = q_module.Queue()
        doc = Document(page_content="text", metadata={"source": "/input/lore.pdf", "page": 2})
        state = {"question": "q", "documents": [doc], "stream_queue": sq}

        mock_chain = MagicMock()
        mock_chain.stream.return_value = iter(["Answer"])
        with patch.object(document_engine, "rag_chain", mock_chain):
            document_engine.generate_rag(state)

        items = []
        while not sq.empty():
            items.append(sq.get_nowait())

        # Sentinel must be last
        self.assertIsNone(items[-1])
        # Footer must be the item before the sentinel
        footer = items[-2]
        self.assertIn("Sources:", footer)
        self.assertIn("[1]", footer)
        self.assertIn("lore.pdf", footer)
        self.assertIn("Page 3", footer)  # page 2 (0-indexed) → "Page 3"

    def test_stream_queue_none_does_not_break_query(self):
        """Passing no stream_queue should still return a normal answer string."""
        import document_engine
        with patch.object(document_engine, "GLOBAL_VECTORSTORE", MagicMock()):
            with patch.object(document_engine.app, "stream",
                              return_value=iter(self._make_stream_output(["ok"]))):
                result = document_engine.query_documents("q")
        self.assertIsInstance(result, str)


# ---------------------------------------------------------------------------
# Chunk counts
# ---------------------------------------------------------------------------

class TestGetChunkCounts(unittest.TestCase):
    def test_returns_empty_when_vectorstore_is_none(self):
        import document_engine
        orig = document_engine.GLOBAL_VECTORSTORE
        document_engine.GLOBAL_VECTORSTORE = None
        try:
            result = document_engine.get_chunk_counts()
        finally:
            document_engine.GLOBAL_VECTORSTORE = orig
        self.assertEqual(result, {})

    def test_counts_chunks_per_source(self):
        import document_engine
        mock_vs = MagicMock()
        mock_vs.get.return_value = {
            "metadatas": [
                {"source": "/input/a.txt"},
                {"source": "/input/a.txt"},
                {"source": "/input/b.pdf"},
            ]
        }
        orig = document_engine.GLOBAL_VECTORSTORE
        document_engine.GLOBAL_VECTORSTORE = mock_vs
        try:
            result = document_engine.get_chunk_counts()
        finally:
            document_engine.GLOBAL_VECTORSTORE = orig
        self.assertEqual(result["/input/a.txt"], 2)
        self.assertEqual(result["/input/b.pdf"], 1)

    def test_handles_vectorstore_exception_gracefully(self):
        import document_engine
        mock_vs = MagicMock()
        mock_vs.get.side_effect = RuntimeError("db error")
        orig = document_engine.GLOBAL_VECTORSTORE
        document_engine.GLOBAL_VECTORSTORE = mock_vs
        try:
            result = document_engine.get_chunk_counts()
        finally:
            document_engine.GLOBAL_VECTORSTORE = orig
        self.assertEqual(result, {})


# ---------------------------------------------------------------------------
# Content-hash duplicate detection
# ---------------------------------------------------------------------------

class TestGetDuplicateSource(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        import document_engine
        self._orig_path = document_engine.INDEXED_FILES_PATH
        document_engine.INDEXED_FILES_PATH = os.path.join(self.tmp, "indexed_files.txt")

    def tearDown(self):
        import document_engine
        document_engine.INDEXED_FILES_PATH = self._orig_path

    def _write_file(self, name: str, content: bytes) -> str:
        path = os.path.join(self.tmp, name)
        with open(path, "wb") as f:
            f.write(content)
        return path

    def test_returns_none_when_no_manifest(self):
        import document_engine
        path = self._write_file("new.txt", b"hello")
        self.assertIsNone(document_engine.get_duplicate_source(path))

    def test_returns_none_when_no_match(self):
        import document_engine
        existing = self._write_file("existing.txt", b"different content")
        document_engine._update_manifest("add", existing)
        new = self._write_file("new.txt", b"totally different")
        self.assertIsNone(document_engine.get_duplicate_source(new))

    def test_detects_identical_content_under_different_name(self):
        import document_engine
        content = b"identical content"
        existing = self._write_file("existing.txt", content)
        document_engine._update_manifest("add", existing)
        new = self._write_file("copy.txt", content)
        result = document_engine.get_duplicate_source(new)
        self.assertEqual(result, "existing.txt")

    def test_does_not_flag_self_as_duplicate(self):
        import document_engine
        content = b"some content"
        path = self._write_file("file.txt", content)
        document_engine._update_manifest("add", path)
        # Same path re-checked should not flag itself
        result = document_engine.get_duplicate_source(path)
        self.assertIsNone(result)

    def test_returns_none_for_nonexistent_file(self):
        import document_engine
        self.assertIsNone(document_engine.get_duplicate_source("/nonexistent/file.txt"))


# ---------------------------------------------------------------------------
# Scoped document query
# ---------------------------------------------------------------------------

class TestQueryDocumentsScoped(unittest.TestCase):
    def setUp(self):
        import document_engine
        document_engine._cache_clear()

    def _make_stream_output(self, generation="Scoped answer"):
        from langchain_core.documents import Document
        doc = Document(page_content="chunk", metadata={"source": "/input/lore.txt", "start_index": 0})
        return [
            {"retrieve": {"documents": [doc], "question": "q", "scoped_source": "/input/lore.txt"}},
            {"grade_documents": {"documents": [doc], "question": "q"}},
            {"generate_rag": {"generation": generation, "documents": [doc]}},
        ]

    def test_returns_not_found_message_for_unknown_filename(self):
        import document_engine
        with patch.object(document_engine, "GLOBAL_VECTORSTORE", MagicMock()):
            with patch.object(document_engine, "_load_index_manifest", return_value={}):
                result = document_engine.query_documents_scoped("q", "ghost.pdf")
        self.assertIn("ghost.pdf", result)
        self.assertIn("/status", result)

    def test_returns_answer_for_known_filename(self):
        import document_engine
        manifest = {"/input/lore.txt": {"mtime": 1.0, "size": 10}}
        with patch.object(document_engine, "GLOBAL_VECTORSTORE", MagicMock()):
            with patch.object(document_engine, "_load_index_manifest", return_value=manifest):
                with patch.object(document_engine.app, "stream",
                                  return_value=self._make_stream_output("Scoped answer")):
                    result = document_engine.query_documents_scoped("q", "lore.txt")
        self.assertEqual(result, "Scoped answer")

    def test_sets_scoped_source_in_graph_inputs(self):
        import document_engine
        manifest = {"/input/lore.txt": {"mtime": 1.0, "size": 10}}
        captured_inputs = {}

        def capturing_stream(inputs, config=None):
            captured_inputs.update(inputs)
            return iter(self._make_stream_output())

        with patch.object(document_engine, "GLOBAL_VECTORSTORE", MagicMock()):
            with patch.object(document_engine, "_load_index_manifest", return_value=manifest):
                with patch.object(document_engine.app, "stream", side_effect=capturing_stream):
                    document_engine.query_documents_scoped("q", "lore.txt")

        self.assertEqual(captured_inputs.get("scoped_source"), "/input/lore.txt")

    def test_not_found_returns_dict_with_include_sources(self):
        import document_engine
        with patch.object(document_engine, "GLOBAL_VECTORSTORE", MagicMock()):
            with patch.object(document_engine, "_load_index_manifest", return_value={}):
                result = document_engine.query_documents_scoped("q", "ghost.pdf", include_sources=True)
        self.assertIsInstance(result, dict)
        self.assertIn("answer", result)
        self.assertEqual(result["citations"], [])


# ---------------------------------------------------------------------------
# Embeddings cache
# ---------------------------------------------------------------------------

class TestGetEmbeddings(unittest.TestCase):
    def setUp(self):
        import document_engine
        self._orig = document_engine._EMBEDDINGS
        document_engine._EMBEDDINGS = None

    def tearDown(self):
        import document_engine
        document_engine._EMBEDDINGS = self._orig

    def test_returns_ollama_embeddings_instance(self):
        from langchain_ollama import OllamaEmbeddings
        import document_engine
        result = document_engine._get_embeddings()
        self.assertIsInstance(result, OllamaEmbeddings)

    def test_returns_same_instance_on_second_call(self):
        import document_engine
        first = document_engine._get_embeddings()
        second = document_engine._get_embeddings()
        self.assertIs(first, second)

    def test_cached_instance_not_recreated(self):
        import document_engine
        mock_embed = MagicMock()
        document_engine._EMBEDDINGS = mock_embed
        result = document_engine._get_embeddings()
        self.assertIs(result, mock_embed)


# ---------------------------------------------------------------------------
# Retrieval k value
# ---------------------------------------------------------------------------

class TestRetrieveUsesK4(unittest.TestCase):
    def test_retrieve_calls_get_retriever_with_k4(self):
        import document_engine
        captured = {}

        def fake_get_retriever(k=4, source_filter=None, tag_filter=None):
            captured["k"] = k
            mock_retriever = MagicMock()
            mock_retriever.invoke.return_value = []
            return mock_retriever

        mock_chain = MagicMock()
        mock_chain.invoke.return_value = ""
        with patch.object(document_engine, "get_retriever", side_effect=fake_get_retriever), \
             patch.object(document_engine, "multi_query_chain", mock_chain):
            document_engine.retrieve({"question": "test", "documents": [], "loop_step": 0})

        self.assertEqual(captured.get("k"), 4)


# ---------------------------------------------------------------------------
# Multi-query retrieval
# ---------------------------------------------------------------------------

class TestMultiQueryRetrieve(unittest.TestCase):
    def _make_retriever(self, docs):
        m = MagicMock()
        m.invoke.return_value = docs
        return m

    def test_falls_back_gracefully_when_llm_errors(self):
        """If multi_query_chain raises, retrieve still returns results for the original query."""
        import document_engine
        from langchain_core.documents import Document

        doc = Document(page_content="result", metadata={"source": "/f.txt"})
        retriever = self._make_retriever([doc])

        mock_chain = MagicMock()
        mock_chain.invoke.side_effect = RuntimeError("ollama down")

        with patch.object(document_engine, "get_retriever", return_value=retriever), \
             patch.object(document_engine, "multi_query_chain", mock_chain):
            state = document_engine.retrieve({"question": "test query", "documents": [], "loop_step": 0})

        self.assertEqual(len(state["documents"]), 1)

    def test_deduplicates_identical_docs_across_variants(self):
        """The same document returned by multiple variant queries is included only once."""
        import document_engine
        from langchain_core.documents import Document

        shared_doc = Document(page_content="shared content", metadata={"source": "/f.txt"})
        retriever = self._make_retriever([shared_doc])

        mock_chain = MagicMock()
        mock_chain.invoke.return_value = "1. Alternative phrasing"

        with patch.object(document_engine, "get_retriever", return_value=retriever), \
             patch.object(document_engine, "multi_query_chain", mock_chain):
            state = document_engine.retrieve({"question": "original", "documents": [], "loop_step": 0})

        self.assertEqual(len(state["documents"]), 1)

    def test_merges_unique_docs_from_variants(self):
        """Documents unique to each variant query are all included in the merged result."""
        import document_engine
        from langchain_core.documents import Document

        doc_original = Document(page_content="original result", metadata={"source": "/f.txt"})
        doc_variant  = Document(page_content="variant result",  metadata={"source": "/f.txt"})

        call_count = {"n": 0}
        def side_effect_invoke(q):
            call_count["n"] += 1
            return [doc_original] if call_count["n"] == 1 else [doc_variant]

        retriever = MagicMock()
        retriever.invoke.side_effect = side_effect_invoke

        mock_chain = MagicMock()
        mock_chain.invoke.return_value = "1. A different phrasing"

        with patch.object(document_engine, "get_retriever", return_value=retriever), \
             patch.object(document_engine, "multi_query_chain", mock_chain):
            state = document_engine.retrieve({"question": "original", "documents": [], "loop_step": 0})

        contents = {d.page_content for d in state["documents"]}
        self.assertIn("original result", contents)
        self.assertIn("variant result", contents)

    def test_caps_at_three_queries(self):
        """At most 3 queries (original + 2 variants) are sent to the retriever."""
        import document_engine

        mock_chain = MagicMock()
        # Return 5 numbered lines — should be capped at 2 variants
        mock_chain.invoke.return_value = "\n".join(f"{i}. variant {i}" for i in range(1, 6))

        retriever = MagicMock()
        retriever.invoke.return_value = []

        with patch.object(document_engine, "get_retriever", return_value=retriever), \
             patch.object(document_engine, "multi_query_chain", mock_chain):
            document_engine.retrieve({"question": "q", "documents": [], "loop_step": 0})

        self.assertLessEqual(retriever.invoke.call_count, 3)


# ---------------------------------------------------------------------------
# Shutdown
# ---------------------------------------------------------------------------

class TestShutdown(unittest.TestCase):
    def test_shutdown_puts_sentinel_in_queue(self):
        import document_engine
        # Drain any leftover items queued by earlier tests
        while not document_engine.INGESTION_QUEUE.empty():
            try:
                document_engine.INGESTION_QUEUE.get_nowait()
            except Exception:
                break
        orig_observer = document_engine._OBSERVER
        document_engine._OBSERVER = None
        try:
            document_engine.shutdown()
            sentinel = document_engine.INGESTION_QUEUE.get_nowait()
            self.assertIsNone(sentinel)
        finally:
            document_engine._OBSERVER = orig_observer

    def test_shutdown_stops_observer_if_running(self):
        import document_engine
        mock_observer = MagicMock()
        orig = document_engine._OBSERVER
        document_engine._OBSERVER = mock_observer
        try:
            document_engine.shutdown()
        finally:
            document_engine._OBSERVER = orig
            # Drain sentinel so other tests are not affected
            try:
                document_engine.INGESTION_QUEUE.get_nowait()
            except Exception:
                pass
        mock_observer.stop.assert_called_once()
        mock_observer.join.assert_called_once()

    def test_shutdown_safe_when_observer_is_none(self):
        import document_engine
        orig = document_engine._OBSERVER
        document_engine._OBSERVER = None
        try:
            document_engine.shutdown()  # Should not raise
        finally:
            document_engine._OBSERVER = orig
            try:
                document_engine.INGESTION_QUEUE.get_nowait()
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Tags — manifest helpers
# ---------------------------------------------------------------------------

class TestGetSetTags(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        import document_engine
        self._orig = document_engine.INDEXED_FILES_PATH
        document_engine.INDEXED_FILES_PATH = os.path.join(self.tmp, "indexed_files.txt")

    def tearDown(self):
        import document_engine
        document_engine.INDEXED_FILES_PATH = self._orig

    def _write_manifest(self, data):
        import document_engine
        with open(document_engine.INDEXED_FILES_PATH, "w") as f:
            import json
            json.dump(data, f)

    def test_get_tags_returns_empty_for_missing_file(self):
        from document_engine import get_tags
        self.assertEqual(get_tags("/input/missing.txt"), [])

    def test_get_tags_returns_stored_tags(self):
        self._write_manifest({"/input/a.txt": {"mtime": 1.0, "size": 10, "hash": "x", "tags": ["canon", "arc-1"]}})
        from document_engine import get_tags
        self.assertEqual(get_tags("/input/a.txt"), ["canon", "arc-1"])

    def test_set_tags_updates_manifest(self):
        self._write_manifest({"/input/a.txt": {"mtime": 1.0, "size": 10, "hash": "x", "tags": []}})
        import document_engine
        with patch.object(document_engine.INGESTION_QUEUE, "put"):
            document_engine.set_tags("/input/a.txt", ["new-tag"])
        self.assertEqual(document_engine.get_tags("/input/a.txt"), ["new-tag"])

    def test_set_tags_normalises_case(self):
        self._write_manifest({"/input/a.txt": {"mtime": 1.0, "size": 10, "hash": "x"}})
        import document_engine
        with patch.object(document_engine.INGESTION_QUEUE, "put"):
            document_engine.set_tags("/input/a.txt", ["Canon", "  ARC-1 "])
        self.assertEqual(document_engine.get_tags("/input/a.txt"), ["canon", "arc-1"])

    def test_set_tags_caps_at_20(self):
        self._write_manifest({"/input/a.txt": {"mtime": 1.0, "size": 10, "hash": "x"}})
        import document_engine
        with patch.object(document_engine.INGESTION_QUEUE, "put"):
            document_engine.set_tags("/input/a.txt", [f"tag{i}" for i in range(30)])
        self.assertLessEqual(len(document_engine.get_tags("/input/a.txt")), 20)

    def test_set_tags_does_nothing_for_unknown_file(self):
        self._write_manifest({})
        import document_engine
        with patch.object(document_engine.INGESTION_QUEUE, "put") as mock_put:
            document_engine.set_tags("/input/ghost.txt", ["tag"])
        mock_put.assert_not_called()

    def test_update_manifest_preserves_existing_tags(self):
        import document_engine
        # Write a manifest entry with existing tags
        data = {"/input/a.txt": {"mtime": 1.0, "size": 10, "hash": "x", "tags": ["keep-me"]}}
        self._write_manifest(data)
        # Create a real temp file so _get_file_signature works
        import tempfile as tf
        path = os.path.join(self.tmp, "a.txt")
        with open(path, "w") as f:
            f.write("hello")
        document_engine.INDEXED_FILES_PATH = os.path.join(self.tmp, "indexed_files.txt")
        data = {path: {"mtime": 1.0, "size": 5, "hash": "x", "tags": ["keep-me"]}}
        self._write_manifest(data)
        document_engine._update_manifest("add", path)
        result = document_engine._load_index_manifest()
        self.assertEqual(result[path].get("tags"), ["keep-me"])


# ---------------------------------------------------------------------------
# Tags — chunk stamping and retrieval filters
# ---------------------------------------------------------------------------

class TestTagMetadataKey(unittest.TestCase):
    def test_prefixes_and_normalises(self):
        from document_engine import _tag_metadata_key
        self.assertEqual(_tag_metadata_key("canon"), "tag:canon")
        self.assertEqual(_tag_metadata_key("  CANON  "), "tag:canon")

    def test_distinct_tags_get_distinct_keys(self):
        from document_engine import _tag_metadata_key
        self.assertNotEqual(_tag_metadata_key("arc"), _tag_metadata_key("arc-1"))


class TestParseTags(unittest.TestCase):
    def test_missing_key_returns_empty(self):
        from document_engine import _parse_tags
        self.assertEqual(_parse_tags({}), [])

    def test_empty_string_returns_empty(self):
        from document_engine import _parse_tags
        self.assertEqual(_parse_tags({"tags": ""}), [])

    def test_splits_joined_string(self):
        from document_engine import _parse_tags
        self.assertEqual(_parse_tags({"tags": "canon,arc-1"}), ["canon", "arc-1"])


class TestStampTags(unittest.TestCase):
    def _doc(self, source):
        from langchain_core.documents import Document
        return Document(page_content="body", metadata={"source": source})

    def test_writes_joined_string_and_boolean_keys(self):
        from document_engine import _stamp_tags
        splits = [self._doc("/input/a.txt")]
        _stamp_tags(splits, {"/input/a.txt": {"tags": ["canon", "arc-1"]}})
        meta = splits[0].metadata
        self.assertEqual(meta["tags"], "canon,arc-1")
        self.assertTrue(meta["tag:canon"])
        self.assertTrue(meta["tag:arc-1"])

    def test_untagged_file_is_left_alone(self):
        from document_engine import _stamp_tags
        splits = [self._doc("/input/a.txt")]
        _stamp_tags(splits, {"/input/a.txt": {"tags": []}})
        self.assertNotIn("tags", splits[0].metadata)

    def test_unknown_source_is_left_alone(self):
        from document_engine import _stamp_tags
        splits = [self._doc("/input/ghost.txt")]
        _stamp_tags(splits, {"/input/a.txt": {"tags": ["canon"]}})
        self.assertNotIn("tags", splits[0].metadata)

    def test_batch_stamps_each_source_with_its_own_tags(self):
        from document_engine import _stamp_tags
        splits = [self._doc("/input/a.txt"), self._doc("/input/b.txt")]
        _stamp_tags(splits, {
            "/input/a.txt": {"tags": ["canon"]},
            "/input/b.txt": {"tags": ["homebrew"]},
        })
        self.assertIn("tag:canon", splits[0].metadata)
        self.assertNotIn("tag:homebrew", splits[0].metadata)
        self.assertIn("tag:homebrew", splits[1].metadata)
        self.assertNotIn("tag:canon", splits[1].metadata)


class TestBuildMetadataFilter(unittest.TestCase):
    """The filter must use $eq on a per-tag key.

    Chroma has no substring operator for metadata. The previous
    {"tags": {"$contains": ...}} did not raise, it silently matched zero rows,
    so every tag-scoped query returned nothing.
    """

    def test_no_filters_returns_none(self):
        from document_engine import _build_metadata_filter
        self.assertIsNone(_build_metadata_filter())
        self.assertIsNone(_build_metadata_filter(None, None))

    def test_source_only(self):
        from document_engine import _build_metadata_filter
        self.assertEqual(
            _build_metadata_filter(source_filter="/input/a.txt"),
            {"source": {"$eq": "/input/a.txt"}},
        )

    def test_tag_only(self):
        from document_engine import _build_metadata_filter
        self.assertEqual(
            _build_metadata_filter(tag_filter="canon"),
            {"tag:canon": {"$eq": True}},
        )

    def test_both_are_combined_with_and(self):
        from document_engine import _build_metadata_filter
        self.assertEqual(
            _build_metadata_filter("/input/a.txt", "canon"),
            {"$and": [{"source": {"$eq": "/input/a.txt"}}, {"tag:canon": {"$eq": True}}]},
        )

    def test_tag_case_is_normalised(self):
        from document_engine import _build_metadata_filter
        self.assertEqual(
            _build_metadata_filter(tag_filter=" Canon "),
            {"tag:canon": {"$eq": True}},
        )

    def test_never_emits_an_unsupported_operator(self):
        from document_engine import _build_metadata_filter
        rendered = json.dumps(_build_metadata_filter("/input/a.txt", "canon"))
        self.assertNotIn("$contains", rendered)


class TestBM25TagFilter(unittest.TestCase):
    """The keyword leg must match tags exactly, not as substrings."""

    def setUp(self):
        import document_engine
        from langchain_core.documents import Document
        self.de = document_engine
        self._orig_index = document_engine._BM25_INDEX
        self._orig_docs = document_engine._BM25_DOCS
        self.docs = [
            Document(page_content="dagbert the cat", metadata={"source": "a.txt", "tags": "arc-1"}),
            Document(page_content="dagbert the cat", metadata={"source": "b.txt", "tags": "arc"}),
            Document(page_content="dagbert the cat", metadata={"source": "c.txt", "tags": "canon,arc-1"}),
        ]
        document_engine._BM25_DOCS = self.docs
        document_engine._BM25_INDEX = MagicMock()
        document_engine._BM25_INDEX.get_scores.return_value = [3.0, 2.0, 1.0]

    def tearDown(self):
        self.de._BM25_INDEX = self._orig_index
        self.de._BM25_DOCS = self._orig_docs

    def _sources(self, tag):
        return [d.metadata["source"] for d in self.de._bm25_search("dagbert", tag_filter=tag)]

    def test_exact_tag_matches_only_its_own_chunks(self):
        self.assertEqual(self._sources("arc-1"), ["a.txt", "c.txt"])

    def test_shorter_tag_does_not_match_longer_one(self):
        # "arc" must not match the chunks tagged "arc-1".
        self.assertEqual(self._sources("arc"), ["b.txt"])

    def test_substring_of_a_tag_matches_nothing(self):
        # "an" is a substring of "canon" but is not a tag.
        self.assertEqual(self._sources("an"), [])

    def test_tag_case_is_normalised(self):
        self.assertEqual(self._sources(" ARC-1 "), ["a.txt", "c.txt"])


# ---------------------------------------------------------------------------
# _format_location
# ---------------------------------------------------------------------------

class TestFormatLocation(unittest.TestCase):
    def test_line_range(self):
        from document_engine import _format_location
        self.assertEqual(_format_location({"line_start": 5, "line_end": 8}), "Lines 5–8")

    def test_single_line(self):
        from document_engine import _format_location
        self.assertEqual(_format_location({"line_start": 3, "line_end": 3}), "Line 3")

    def test_sheet_and_row(self):
        from document_engine import _format_location
        self.assertEqual(_format_location({"sheet": "Sheet1", "row": 7}), "Sheet 'Sheet1' · Row 7")

    def test_row_only(self):
        from document_engine import _format_location
        self.assertEqual(_format_location({"row": 4}), "Row 4")

    def test_paragraph_index(self):
        from document_engine import _format_location
        self.assertEqual(_format_location({"paragraph_index": 2}), "Paragraph 2")

    def test_page(self):
        from document_engine import _format_location
        self.assertEqual(_format_location({"page": 0}), "Page 1")

    def test_start_index_fallback(self):
        from document_engine import _format_location
        self.assertEqual(_format_location({"start_index": 450}), "Char 450")

    def test_unknown_fallback(self):
        from document_engine import _format_location
        self.assertEqual(_format_location({}), "Unknown")


# ---------------------------------------------------------------------------
# _citation_location
# ---------------------------------------------------------------------------

class TestCitationLocation(unittest.TestCase):
    def test_prefers_page_over_line(self):
        from document_engine import _citation_location
        # Both page and line present — page wins
        self.assertEqual(_citation_location({"page": 2, "line_start": 10}), "Page 3")

    def test_page_zero_indexed(self):
        from document_engine import _citation_location
        self.assertEqual(_citation_location({"page": 0}), "Page 1")

    def test_line_range_when_no_page(self):
        from document_engine import _citation_location
        self.assertEqual(_citation_location({"line_start": 5, "line_end": 8}), "Lines 5–8")

    def test_single_line_when_no_page(self):
        from document_engine import _citation_location
        self.assertEqual(_citation_location({"line_start": 3, "line_end": 3}), "Line 3")

    def test_sheet_and_row(self):
        from document_engine import _citation_location
        self.assertEqual(_citation_location({"sheet": "Sheet1", "row": 7}), "Sheet 'Sheet1' · Row 7")

    def test_row_only(self):
        from document_engine import _citation_location
        self.assertEqual(_citation_location({"row": 4}), "Row 4")

    def test_paragraph_index(self):
        from document_engine import _citation_location
        self.assertEqual(_citation_location({"paragraph_index": 2}), "Paragraph 2")

    def test_start_index_fallback(self):
        from document_engine import _citation_location
        self.assertEqual(_citation_location({"start_index": 450}), "Char 450")

    def test_empty_returns_empty_string(self):
        from document_engine import _citation_location
        self.assertEqual(_citation_location({}), "")


# ---------------------------------------------------------------------------
# _enrich_line_numbers
# ---------------------------------------------------------------------------

class TestEnrichLineNumbers(unittest.TestCase):
    def _make_doc(self, content, start_index, offsets):
        from langchain_core.documents import Document
        import json
        return Document(
            page_content=content,
            metadata={"start_index": start_index, "_line_offsets_json": json.dumps(offsets)},
        )

    def test_adds_line_start_and_end(self):
        from document_engine import _enrich_line_numbers
        # 3-line file: "line1\nline2\nline3"
        # offsets (char starts of each line, 0-indexed internally, 1-based output):
        # line 1 starts at 0, line 2 at 6, line 3 at 12
        offsets = [0, 6, 12, 17]
        doc = self._make_doc("line1\n", 0, offsets)
        result = _enrich_line_numbers([doc])
        self.assertEqual(result[0].metadata["line_start"], 1)

    def test_removes_temp_key(self):
        from document_engine import _enrich_line_numbers
        offsets = [0, 6, 12]
        doc = self._make_doc("abc", 0, offsets)
        result = _enrich_line_numbers([doc])
        self.assertNotIn("_line_offsets_json", result[0].metadata)

    def test_no_offsets_key_leaves_doc_unchanged(self):
        from langchain_core.documents import Document
        from document_engine import _enrich_line_numbers
        doc = Document(page_content="hello", metadata={"start_index": 0})
        result = _enrich_line_numbers([doc])
        self.assertNotIn("line_start", result[0].metadata)


class TestQueryCache(unittest.TestCase):
    def setUp(self):
        import document_engine
        document_engine._cache_clear()

    def _make_key(self, query="hello", scoped=None, tag=None, history=None, inc=False):
        from document_engine import _make_cache_key
        return _make_cache_key(query, scoped, tag, history, inc)

    def test_cache_miss_returns_none(self):
        from document_engine import _cache_get
        self.assertIsNone(_cache_get("nonexistent_key"))

    def test_cache_put_then_get_returns_value(self):
        from document_engine import _cache_get, _cache_put
        _cache_put("k1", "answer")
        self.assertEqual(_cache_get("k1"), "answer")

    def test_cache_ttl_expires(self):
        import time, document_engine
        from document_engine import _cache_get, _cache_put, _CACHE_CONN_LOCK, _get_cache_conn

        _cache_put("k2", "answer")
        # Age the entry beyond the TTL directly in SQLite
        with _CACHE_CONN_LOCK:
            conn = _get_cache_conn()
            conn.execute(
                "UPDATE query_cache SET created_at = ? WHERE key = ?",
                (time.time() - document_engine._CACHE_TTL_SECONDS - 1, "k2"),
            )
            conn.commit()
        self.assertIsNone(_cache_get("k2"))
        # Expired entry should be pruned
        with _CACHE_CONN_LOCK:
            row = _get_cache_conn().execute(
                "SELECT key FROM query_cache WHERE key = ?", ("k2",)
            ).fetchone()
        self.assertIsNone(row)

    def test_different_queries_have_different_keys(self):
        k1 = self._make_key("question one")
        k2 = self._make_key("question two")
        self.assertNotEqual(k1, k2)

    def test_same_query_different_scoped_source_different_key(self):
        k1 = self._make_key("q", scoped=None)
        k2 = self._make_key("q", scoped="/some/file.docx")
        self.assertNotEqual(k1, k2)

    def test_same_query_different_include_sources_different_key(self):
        k1 = self._make_key("q", inc=False)
        k2 = self._make_key("q", inc=True)
        self.assertNotEqual(k1, k2)

    def test_query_documents_returns_cached_result(self):
        from unittest.mock import patch
        import document_engine
        from document_engine import _cache_put, _make_cache_key, _manifest_hash

        key = _make_cache_key("cached_query", None, None, None, False)
        _cache_put(key, "cached answer")

        with patch("document_engine._run_rag_graph") as mock_graph:
            with patch("document_engine.GLOBAL_VECTORSTORE", new=object()):
                result = document_engine.query_documents("cached_query")
        mock_graph.assert_not_called()
        self.assertEqual(result, "cached answer")

    def test_query_documents_stores_result_in_cache(self):
        from unittest.mock import patch, MagicMock
        import document_engine

        with patch("document_engine._run_rag_graph", return_value="fresh answer") as mock_graph:
            with patch("document_engine.GLOBAL_VECTORSTORE", new=object()):
                result = document_engine.query_documents("fresh_query_xyz")
        mock_graph.assert_called_once()
        self.assertEqual(result, "fresh answer")
        # Second call should hit cache
        with patch("document_engine._run_rag_graph") as mock_graph2:
            with patch("document_engine.GLOBAL_VECTORSTORE", new=object()):
                result2 = document_engine.query_documents("fresh_query_xyz")
        mock_graph2.assert_not_called()
        self.assertEqual(result2, "fresh answer")

    def test_cache_hit_sends_to_stream_queue(self):
        import queue as q_module
        from unittest.mock import patch
        import document_engine
        from document_engine import _cache_put, _make_cache_key

        key = _make_cache_key("stream_query", None, None, None, False)
        _cache_put(key, "streamed answer")

        sq = q_module.Queue()
        with patch("document_engine.GLOBAL_VECTORSTORE", new=object()):
            document_engine.query_documents("stream_query", stream_queue=sq)

        chunks = []
        while not sq.empty():
            chunks.append(sq.get_nowait())
        self.assertEqual(chunks[0], "streamed answer")
        self.assertIsNone(chunks[1])  # sentinel


if __name__ == "__main__":
    unittest.main()
