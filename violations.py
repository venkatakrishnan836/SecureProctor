"""
Violation Logger — SQLite database for storing exam violations.
"""

import sqlite3
import os
from datetime import datetime


class ViolationDB:
    def __init__(self, db_path):
        self.db_path = db_path
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._create_tables()

    def _create_tables(self):
        self.conn.executescript('''
            CREATE TABLE IF NOT EXISTS sessions (
                id TEXT PRIMARY KEY,
                start_time TEXT NOT NULL,
                end_time TEXT,
                exam_url TEXT,
                is_active INTEGER DEFAULT 1
            );

            CREATE TABLE IF NOT EXISTS violations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                type TEXT NOT NULL,
                message TEXT,
                timestamp TEXT NOT NULL,
                screenshot_path TEXT,
                FOREIGN KEY(session_id) REFERENCES sessions(id)
            );

            CREATE INDEX IF NOT EXISTS idx_v_session ON violations(session_id);
            CREATE INDEX IF NOT EXISTS idx_v_type ON violations(type);
        ''')
        self.conn.commit()

    def start_session(self, session_id, exam_url):
        self.conn.execute(
            'INSERT INTO sessions (id, start_time, exam_url) VALUES (?, ?, ?)',
            (session_id, datetime.now().isoformat(), exam_url)
        )
        self.conn.commit()

    def end_session(self, session_id):
        self.conn.execute(
            'UPDATE sessions SET end_time = ?, is_active = 0 WHERE id = ?',
            (datetime.now().isoformat(), session_id)
        )
        self.conn.commit()

    def add_violation(self, v_type, message, session_id, screenshot_path=None):
        self.conn.execute(
            'INSERT INTO violations (session_id, type, message, timestamp, screenshot_path) VALUES (?, ?, ?, ?, ?)',
            (session_id, v_type, message, datetime.now().isoformat(), screenshot_path)
        )
        self.conn.commit()

    def get_violations(self, session_id):
        cursor = self.conn.execute(
            'SELECT * FROM violations WHERE session_id = ? ORDER BY id', (session_id,)
        )
        return [dict(row) for row in cursor.fetchall()]

    def get_violation_summary(self, session_id):
        cursor = self.conn.execute(
            'SELECT type, COUNT(*) as count FROM violations WHERE session_id = ? GROUP BY type ORDER BY count DESC',
            (session_id,)
        )
        return [dict(row) for row in cursor.fetchall()]

    def close(self):
        self.conn.close()
