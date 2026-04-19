"""
MCP (Model Context Protocol) Server Integrations

This module simulates two MCP servers:
1. Filesystem MCP Server - reads/writes files from the local data directory
2. SQLite Database MCP Server - stores and retrieves research notes/sessions

In production, these would connect to actual MCP server processes via stdio or HTTP.
"""

import os
import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any


# MCP Server 1: Filesystem

class FilesystemMCPServer:
    """
    MCP Filesystem Server
    Provides tools: read_file, list_files, write_file, search_files
    Mirrors the official @modelcontextprotocol/server-filesystem interface.
    """

    def __init__(self, base_path: str = "./data"):
        self.base_path = Path(base_path)
        self.base_path.mkdir(parents=True, exist_ok=True)
        self.name = "filesystem-mcp"
        self.version = "1.0.0"

    def list_tools(self) -> list[dict]:
        return [
            {"name": "list_files", "description": "List all files in the data directory"},
            {"name": "read_file", "description": "Read the contents of a file"},
            {"name": "write_file", "description": "Write content to a file"},
            {"name": "search_files", "description": "Search file contents for a keyword"},
        ]

    def list_files(self, extension: str = None) -> dict:
        """List all files, optionally filtered by extension."""
        try:
            files = []
            for f in self.base_path.iterdir():
                if f.is_file():
                    if extension is None or f.suffix == extension:
                        files.append({
                            "name": f.name,
                            "size": f.stat().st_size,
                            "modified": datetime.fromtimestamp(f.stat().st_mtime).isoformat(),
                            "path": str(f)
                        })
            return {"status": "success", "files": files, "count": len(files)}
        except Exception as e:
            return {"status": "error", "message": str(e)}

    def read_file(self, filename: str) -> dict:
        """Read a file's contents."""
        try:
            filepath = self.base_path / filename
            if not filepath.exists():
                return {"status": "error", "message": f"File '{filename}' not found"}
            content = filepath.read_text(encoding="utf-8")
            return {
                "status": "success",
                "filename": filename,
                "content": content,
                "size": len(content)
            }
        except Exception as e:
            return {"status": "error", "message": str(e)}

    def write_file(self, filename: str, content: str) -> dict:
        """Write content to a file."""
        try:
            filepath = self.base_path / filename
            filepath.write_text(content, encoding="utf-8")
            return {
                "status": "success",
                "message": f"File '{filename}' written successfully",
                "size": len(content)
            }
        except Exception as e:
            return {"status": "error", "message": str(e)}

    def search_files(self, keyword: str) -> dict:
        """Search all text files for a keyword."""
        try:
            results = []
            for f in self.base_path.iterdir():
                if f.is_file() and f.suffix in [".txt", ".md", ".csv"]:
                    content = f.read_text(encoding="utf-8", errors="ignore")
                    if keyword.lower() in content.lower():
                        # Find surrounding context
                        idx = content.lower().find(keyword.lower())
                        start = max(0, idx - 100)
                        end = min(len(content), idx + 200)
                        snippet = content[start:end].strip()
                        results.append({
                            "file": f.name,
                            "snippet": snippet,
                            "occurrences": content.lower().count(keyword.lower())
                        })
            return {"status": "success", "keyword": keyword, "results": results, "count": len(results)}
        except Exception as e:
            return {"status": "error", "message": str(e)}


# MCP Server 2: SQLite Database 

class DatabaseMCPServer:
    """
    MCP SQLite Database Server
    Provides tools: save_note, get_notes, search_notes, save_session, get_sessions
    Mirrors a production database MCP interface.
    """

    def __init__(self, db_path: str = "./knowledge_base/research.db"):
        self.db_path = db_path
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self.name = "database-mcp"
        self.version = "1.0.0"
        self._init_db()

    def _init_db(self):
        """Initialize the database schema."""
        with sqlite3.connect(self.db_path) as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS research_notes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    topic TEXT NOT NULL,
                    content TEXT NOT NULL,
                    source TEXT,
                    tags TEXT,
                    created_at TEXT DEFAULT (datetime('now')),
                    updated_at TEXT DEFAULT (datetime('now'))
                );

                CREATE TABLE IF NOT EXISTS research_sessions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT UNIQUE NOT NULL,
                    title TEXT,
                    messages TEXT NOT NULL,
                    summary TEXT,
                    created_at TEXT DEFAULT (datetime('now')),
                    updated_at TEXT DEFAULT (datetime('now'))
                );

                CREATE TABLE IF NOT EXISTS cached_searches (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    query TEXT NOT NULL,
                    result TEXT NOT NULL,
                    source TEXT,
                    created_at TEXT DEFAULT (datetime('now'))
                );
            """)

    def list_tools(self) -> list[dict]:
        return [
            {"name": "save_note", "description": "Save a research note to the database"},
            {"name": "get_notes", "description": "Retrieve research notes by topic"},
            {"name": "search_notes", "description": "Full-text search across all notes"},
            {"name": "save_session", "description": "Persist a conversation session"},
            {"name": "get_sessions", "description": "Retrieve past research sessions"},
        ]

    def save_note(self, topic: str, content: str, source: str = "", tags: str = "") -> dict:
        """Save a research note."""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.execute(
                    "INSERT INTO research_notes (topic, content, source, tags) VALUES (?, ?, ?, ?)",
                    (topic, content, source, tags)
                )
                return {
                    "status": "success",
                    "message": "Note saved successfully",
                    "note_id": cursor.lastrowid
                }
        except Exception as e:
            return {"status": "error", "message": str(e)}

    def get_notes(self, topic: str = None, limit: int = 10) -> dict:
        """Retrieve notes, optionally filtered by topic."""
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.row_factory = sqlite3.Row
                if topic:
                    rows = conn.execute(
                        "SELECT * FROM research_notes WHERE topic LIKE ? ORDER BY created_at DESC LIMIT ?",
                        (f"%{topic}%", limit)
                    ).fetchall()
                else:
                    rows = conn.execute(
                        "SELECT * FROM research_notes ORDER BY created_at DESC LIMIT ?",
                        (limit,)
                    ).fetchall()
                notes = [dict(row) for row in rows]
                return {"status": "success", "notes": notes, "count": len(notes)}
        except Exception as e:
            return {"status": "error", "message": str(e)}

    def search_notes(self, keyword: str) -> dict:
        """Full-text search across notes."""
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.row_factory = sqlite3.Row
                rows = conn.execute(
                    """SELECT * FROM research_notes
                       WHERE content LIKE ? OR topic LIKE ? OR tags LIKE ?
                       ORDER BY created_at DESC LIMIT 20""",
                    (f"%{keyword}%", f"%{keyword}%", f"%{keyword}%")
                ).fetchall()
                notes = [dict(row) for row in rows]
                return {"status": "success", "keyword": keyword, "notes": notes, "count": len(notes)}
        except Exception as e:
            return {"status": "error", "message": str(e)}

    def save_session(self, session_id: str, title: str, messages: list, summary: str = "") -> dict:
        """Persist a conversation session."""
        try:
            messages_json = json.dumps(messages)
            with sqlite3.connect(self.db_path) as conn:
                conn.execute(
                    """INSERT INTO research_sessions (session_id, title, messages, summary)
                       VALUES (?, ?, ?, ?)
                       ON CONFLICT(session_id) DO UPDATE SET
                       messages=excluded.messages, summary=excluded.summary,
                       updated_at=datetime('now')""",
                    (session_id, title, messages_json, summary)
                )
            return {"status": "success", "message": "Session saved", "session_id": session_id}
        except Exception as e:
            return {"status": "error", "message": str(e)}

    def get_sessions(self, limit: int = 10) -> dict:
        """Retrieve past sessions."""
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.row_factory = sqlite3.Row
                rows = conn.execute(
                    "SELECT id, session_id, title, summary, created_at FROM research_sessions ORDER BY updated_at DESC LIMIT ?",
                    (limit,)
                ).fetchall()
                sessions = [dict(row) for row in rows]
                return {"status": "success", "sessions": sessions, "count": len(sessions)}
        except Exception as e:
            return {"status": "error", "message": str(e)}

    def get_all_notes_count(self) -> int:
        """Get total count of saved notes."""
        try:
            with sqlite3.connect(self.db_path) as conn:
                result = conn.execute("SELECT COUNT(*) FROM research_notes").fetchone()
                return result[0]
        except:
            return 0
