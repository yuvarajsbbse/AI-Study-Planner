# database.py

import sqlite3

DATABASE = "database.db"


def get_connection():
    conn = sqlite3.connect(DATABASE)
    conn.row_factory = sqlite3.Row
    # enforce the declared foreign keys on every connection
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db():

    conn = get_connection()
    cursor = conn.cursor()


    cursor.execute("""
    CREATE TABLE IF NOT EXISTS users(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT NOT NULL,
        email TEXT UNIQUE NOT NULL,
        password TEXT NOT NULL
    )
    """)


    cursor.execute("""
    CREATE TABLE IF NOT EXISTS subjects(

        id INTEGER PRIMARY KEY AUTOINCREMENT,

        user_id INTEGER NOT NULL,

        subject_name TEXT NOT NULL,

        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,

        FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE

    )
    """)

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS uploaded_files(

        id INTEGER PRIMARY KEY AUTOINCREMENT,

        user_id INTEGER NOT NULL,

        subject_id INTEGER NOT NULL,

        file_name TEXT NOT NULL,

        upload_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,

         FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE,

        FOREIGN KEY(subject_id) REFERENCES subjects(id) ON DELETE CASCADE

    )
    """)

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS study_plan(

        id INTEGER PRIMARY KEY AUTOINCREMENT,

        user_id INTEGER NOT NULL,

        subject_id INTEGER NOT NULL,

        topic TEXT NOT NULL,

        study_date TEXT NOT NULL,

        status TEXT DEFAULT 'Pending',

        file_id INTEGER REFERENCES uploaded_files(id) ON DELETE CASCADE,

        FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE,

        FOREIGN KEY(subject_id) REFERENCES subjects(id) ON DELETE CASCADE

    )
    """)
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS progress(

        id INTEGER PRIMARY KEY AUTOINCREMENT,

        user_id INTEGER NOT NULL,

        subject_id INTEGER NOT NULL,

        topic TEXT NOT NULL,

        status TEXT DEFAULT 'Pending',

        score INTEGER DEFAULT 0,

        file_id INTEGER REFERENCES uploaded_files(id) ON DELETE CASCADE,

        FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE,

        FOREIGN KEY(subject_id) REFERENCES subjects(id) ON DELETE CASCADE

    )
    """)
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS reports(

        id INTEGER PRIMARY KEY AUTOINCREMENT,

        user_id INTEGER NOT NULL,

        total_hours INTEGER DEFAULT 0,

        completed_topics INTEGER DEFAULT 0,

        total_topics INTEGER DEFAULT 0,

        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,

        FOREIGN KEY(user_id) REFERENCES users(id)

    )
    """)

    cursor.execute(CHAT_TABLE_SQL)

    cursor.execute(EXAM_TABLE_SQL)

    conn.commit()
    conn.close()


# --- AI Chatbot table (added, does not touch existing tables) ---

CHAT_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS chat_history(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL,
    conversation_id TEXT NOT NULL,
    question TEXT NOT NULL,
    answer TEXT NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY(user_id) REFERENCES users(id)
)
"""


def ensure_chat_table():
    """Create chat_history if it does not exist yet.
    The app keeps working even if the table was never created."""

    conn = get_connection()
    conn.execute(CHAT_TABLE_SQL)
    conn.commit()
    conn.close()


# --- Exam dates table (added, does not touch existing tables) ---
#
# Stores the Exam Date entered on the study-plan generation form
# (that field used to be ignored). One row per student + subject.
# The dashboard countdown is calculated from these saved dates.

EXAM_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS exams(
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL,
    subject_id INTEGER NOT NULL,
    exam_date TEXT NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    UNIQUE(user_id, subject_id),
    FOREIGN KEY(user_id) REFERENCES users(id) ON DELETE CASCADE,
    FOREIGN KEY(subject_id) REFERENCES subjects(id) ON DELETE CASCADE
)
"""


def ensure_exam_table():
    """Create exams if it does not exist yet."""

    conn = get_connection()
    conn.execute(EXAM_TABLE_SQL)
    conn.commit()
    conn.close()


# --- Safe, idempotent migration for the existing database ---
#
# 1) Adds the file_id column to study_plan and progress so every task
#    can be traced back to the uploaded syllabus file it came from.
# 2) Attributes pre-existing rows to the file generation actually used
#    (generation always reads the most recently uploaded file).
# 3) Removes rows left behind by the old subject-delete bug
#    (rows whose subject no longer exists) so Progress, Study Planner
#    and Reports only count real, currently valid topics.
#
# Nothing else is touched: no table is dropped or recreated, and rows
# belonging to existing subjects are preserved.

def migrate_schema(upload_folder=None):
    """Run pending schema upgrades. Safe to call on every start.

    Returns a stats dict describing what was changed (also used for
    honest console reporting). Never raises: on failure it returns
    stats with an "error" key so the app keeps working."""

    stats = {
        "file_id_added": [],
        "study_plan_backfilled": 0,
        "progress_backfilled": 0,
        "orphan_study_plan": 0,
        "orphan_progress": 0,
        "orphan_exams": 0,
        "orphan_uploaded_files": 0,
        "orphan_files_removed": [],
        "orphan_files_failed": [],
        "error": None,
    }

    conn = get_connection()
    cur = conn.cursor()

    try:
        for table in ("study_plan", "progress"):
            columns = [
                row[1]
                for row in cur.execute(
                    "PRAGMA table_info(%s)" % table
                )
            ]

            if "file_id" not in columns:
                cur.execute(
                    """
                    ALTER TABLE %s
                    ADD COLUMN file_id INTEGER
                    REFERENCES uploaded_files(id) ON DELETE CASCADE
                    """ % table
                )
                stats["file_id_added"].append(table)

        cur.execute(
            """
            UPDATE study_plan
            SET file_id = (
                SELECT f.id FROM uploaded_files f
                WHERE f.subject_id = study_plan.subject_id
                ORDER BY f.id DESC
                LIMIT 1
            )
            WHERE file_id IS NULL
            """
        )
        stats["study_plan_backfilled"] = cur.rowcount

        cur.execute(
            """
            UPDATE progress
            SET file_id = (
                SELECT f.id FROM uploaded_files f
                WHERE f.subject_id = progress.subject_id
                ORDER BY f.id DESC
                LIMIT 1
            )
            WHERE file_id IS NULL
            """
        )
        stats["progress_backfilled"] = cur.rowcount

        # collect physical files of orphaned upload rows before removing
        orphan_file_names = []
        cur.execute(
            """
            SELECT file_name FROM uploaded_files
            WHERE subject_id NOT IN (SELECT id FROM subjects)
            """
        )
        orphan_file_names = [row[0] for row in cur.fetchall()]

        for key, table in (
            ("orphan_study_plan", "study_plan"),
            ("orphan_progress", "progress"),
            ("orphan_exams", "exams"),
            ("orphan_uploaded_files", "uploaded_files"),
        ):
            cur.execute(
                "DELETE FROM %s "
                "WHERE subject_id NOT IN (SELECT id FROM subjects)" % table
            )
            stats[key] = cur.rowcount

        conn.commit()

    except Exception as exc:  # keep the app alive, report honestly
        conn.rollback()
        stats["error"] = str(exc)
        conn.close()
        return stats

    # Remove physical files only when no DB row references them anymore.
    if upload_folder and orphan_file_names:
        import os

        base = os.path.realpath(upload_folder)

        for name in sorted(set(orphan_file_names)):
            try:
                if not name or name != os.path.basename(name):
                    stats["orphan_files_failed"].append(name)
                    continue

                path = os.path.realpath(os.path.join(base, name))

                if os.path.commonpath([path, base]) != base:
                    stats["orphan_files_failed"].append(name)
                    continue

                if not os.path.exists(path):
                    continue  # already gone, nothing to report

                check = get_connection()
                still_used = check.execute(
                    "SELECT COUNT(*) FROM uploaded_files WHERE file_name=?",
                    (name,)
                ).fetchone()[0]
                check.close()

                if still_used:
                    continue  # shared name, must stay

                os.remove(path)
                stats["orphan_files_removed"].append(name)

            except (OSError, ValueError):
                stats["orphan_files_failed"].append(name)

    conn.close()
    return stats


if __name__ == "__main__":
    init_db()