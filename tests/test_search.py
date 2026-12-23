import unittest
from datetime import date

from src.search import PaperSearchEngine, SearchResult


class _EmbeddingStub:
    @staticmethod
    def generate_query_embedding(query):
        return []


class PaperSearchEngineTests(unittest.TestCase):
    def setUp(self):
        self.engine = PaperSearchEngine(
            {"dbname": "test"},
            embedding_generator=_EmbeddingStub(),
        )

    def test_build_filter_clause_parameterizes_metadata_filters(self):
        clause, params = self.engine._build_filter_clause(
            {
                "authors": [" Alice Smith "],
                "categories": ["cs.AI", "cs.LG"],
                "date_from": "2023-01-01",
                "date_to": "2024-12-31",
            }
        )

        self.assertIn("lower(author.name) = ANY(%s)", clause)
        self.assertIn("paper.categories && %s", clause)
        self.assertEqual(
            params,
            [
                ["alice smith"],
                ["cs.AI", "cs.LG"],
                date(2023, 1, 1),
                date(2024, 12, 31),
            ],
        )

    def test_build_filter_clause_rejects_reversed_dates(self):
        with self.assertRaisesRegex(ValueError, "date_from"):
            self.engine._build_filter_clause(
                {"date_from": "2024-01-01", "date_to": "2023-12-31"}
            )

    def test_hybrid_fusion_ranks_and_merges_chunks_by_paper(self):
        vector_results = [
            self._result(1, 0.9, [{"chunk_index": 0, "chunk_text": "vector"}]),
            self._result(2, 0.5, [{"chunk_index": 1, "chunk_text": "shared"}]),
        ]
        keyword_results = [
            self._result(
                2,
                0.8,
                [
                    {"chunk_index": 1, "chunk_text": "shared", "score": 0.8},
                    {"chunk_index": 2, "chunk_text": "keyword", "score": 0.7},
                ],
            ),
            self._result(3, 0.2, []),
        ]

        results = self.engine._combine_results(
            vector_results,
            keyword_results,
            vector_weight=0.65,
            keyword_weight=0.35,
        )

        self.assertEqual([result.paper_id for result in results], [1, 2, 3])
        self.assertAlmostEqual(results[0].score, 0.65)
        self.assertAlmostEqual(results[1].score, 0.35)
        self.assertEqual(
            [chunk["chunk_text"] for chunk in results[1].matched_chunks],
            ["shared", "keyword"],
        )

    @staticmethod
    def _result(paper_id, score, matched_chunks):
        return SearchResult(
            paper_id=paper_id,
            arxiv_id=f"arXiv:{paper_id}",
            title=f"Paper {paper_id}",
            abstract="",
            authors=[],
            score=score,
            matched_chunks=matched_chunks,
            published_date="2024-01-01",
            categories=[],
        )


if __name__ == "__main__":
    unittest.main()
