import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from scripts import setup_db


class DatabaseSetupTests(unittest.TestCase):
    def test_initialization_applies_sql_files_in_name_order(self):
        with tempfile.TemporaryDirectory() as directory:
            schema_dir = Path(directory)
            (schema_dir / "02_schema.sql").write_text("CREATE TABLE example;", encoding="utf-8")
            (schema_dir / "01_extensions.sql").write_text(
                "CREATE EXTENSION vector;", encoding="utf-8"
            )
            connection = MagicMock()
            cursor = connection.cursor.return_value.__enter__.return_value
            with (
                patch.object(setup_db, "SCHEMA_DIRECTORY", schema_dir),
                patch.object(setup_db, "_database_config", return_value={}),
                patch.object(setup_db.psycopg2, "connect", return_value=connection),
            ):
                applied = setup_db.initialize_database()

        self.assertEqual(applied, ["01_extensions.sql", "02_schema.sql"])
        self.assertEqual(
            [call.args[0] for call in cursor.execute.call_args_list],
            ["CREATE EXTENSION vector;", "CREATE TABLE example;"],
        )
        connection.commit.assert_called_once()

    def test_initialization_fails_when_schema_directory_is_empty(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.object(setup_db, "SCHEMA_DIRECTORY", Path(directory)):
                with self.assertRaises(FileNotFoundError):
                    setup_db.initialize_database()


if __name__ == "__main__":
    unittest.main()
