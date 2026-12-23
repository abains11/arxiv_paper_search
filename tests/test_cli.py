import json
import tempfile
import unittest
from pathlib import Path

from click import command
from click.testing import CliRunner

from src.cli import cli, display_results, export_results
from src.search import SearchResult


class PaperSearchCliTests(unittest.TestCase):
    def test_help_lists_all_commands_without_database_connection(self):
        result = CliRunner().invoke(cli, ["--help"])

        self.assertEqual(result.exit_code, 0, result.output)
        self.assertIn("fetch", result.output)
        self.assertIn("manage", result.output)
        self.assertIn("search", result.output)
        self.assertIn("stats", result.output)

    def test_manage_requires_an_operation(self):
        result = CliRunner().invoke(cli, ["manage"])

        self.assertEqual(result.exit_code, 2)
        self.assertIn("choose at least one", result.output)

    def test_fetch_rejects_invalid_category_before_database_access(self):
        result = CliRunner().invoke(
            cli,
            ["fetch", "--categories", "not a category"],
        )

        self.assertEqual(result.exit_code, 2)
        self.assertIn("valid arXiv category", result.output)

    def test_display_results_handles_empty_and_populated_results(self):
        runner = CliRunner()
        result = SearchResult(
            paper_id=1,
            arxiv_id="2401.12345",
            title="A Searchable Paper",
            abstract="An abstract",
            authors=["A. Author"],
            score=0.9,
            matched_chunks=[],
            published_date="2024-01-02",
            categories=["cs.AI"],
        )

        @command()
        def show_empty():
            display_results([])

        @command()
        def show_one():
            display_results([result])

        empty = runner.invoke(show_empty)
        populated = runner.invoke(show_one)
        self.assertEqual(empty.exit_code, 0)
        self.assertIn("No papers found", empty.output)
        self.assertEqual(populated.exit_code, 0)
        self.assertIn("A Searchable Paper", populated.output)
        self.assertIn("2401.12345", populated.output)

    def test_export_results_writes_search_result_json(self):
        result = SearchResult(
            paper_id=1,
            arxiv_id="2401.12345",
            title="A Searchable Paper",
            abstract="An abstract",
            authors=["A. Author"],
            score=0.9,
            matched_chunks=[{"chunk_index": 0, "chunk_text": "matched text"}],
            published_date="2024-01-02",
            categories=["cs.AI"],
        )
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "results.json"
            export_results([result], target)
            with target.open(encoding="utf-8") as input_file:
                exported = json.load(input_file)

        self.assertEqual(exported[0]["arxiv_id"], "2401.12345")
        self.assertEqual(exported[0]["matched_chunks"][0]["chunk_text"], "matched text")


if __name__ == "__main__":
    unittest.main()
