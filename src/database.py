"""Small SQLite helpers for saving and displaying predicted incidents."""

import sqlite3
from pathlib import Path


PROJECT_FOLDER = Path(__file__).resolve().parents[1]
DEFAULT_DATABASE_FILE = PROJECT_FOLDER / "data" / "incidents.db"


def initialize_database(database_file=DEFAULT_DATABASE_FILE):
    """Create the database file and incidents table if they do not exist."""
    database_file = Path(database_file)
    database_file.parent.mkdir(parents=True, exist_ok=True)

    connection = sqlite3.connect(str(database_file))
    try:
        with connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS incidents (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    description TEXT NOT NULL,
                    predicted_category TEXT NOT NULL,
                    predicted_priority TEXT NOT NULL,
                    created_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
    finally:
        connection.close()


def save_incident(
    description,
    predicted_category,
    predicted_priority,
    database_file=DEFAULT_DATABASE_FILE,
):
    """Save one prediction and return the new incident's database ID."""
    initialize_database(database_file)
    connection = sqlite3.connect(str(database_file))
    try:
        with connection:
            cursor = connection.execute(
                """
                INSERT INTO incidents (
                    description,
                    predicted_category,
                    predicted_priority
                )
                VALUES (?, ?, ?)
                """,
                (description, predicted_category, predicted_priority),
            )
            return cursor.lastrowid
    finally:
        connection.close()


def get_all_incidents(database_file=DEFAULT_DATABASE_FILE):
    """Return saved incidents as dictionaries, newest submission first."""
    initialize_database(database_file)
    connection = sqlite3.connect(str(database_file))
    connection.row_factory = sqlite3.Row
    try:
        rows = connection.execute(
            """
            SELECT id, description, predicted_category,
                   predicted_priority, created_at
            FROM incidents
            ORDER BY created_at DESC, id DESC
            """
        ).fetchall()
        return [dict(row) for row in rows]
    finally:
        connection.close()
