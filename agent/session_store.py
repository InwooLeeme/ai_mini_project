"""Wave 12 — 프로세스 밖(SQLite 파일)에 두는 세션 저장소.

서버가 재시작돼도(새 프로세스, 새 인스턴스) 같은 session.db 파일을 다시 열므로
대화 이력이 유지된다. in-memory dict였다면 재시작 즉시 소실됐을 상태다.
"""
import json
import sqlite3
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from uuid import uuid4

DB_PATH = Path(__file__).parent.parent / "session.db"


@dataclass(frozen=True)
class PendingTarget:
    """질문 내용이 같아도 서로 다른 확인 요청을 구분한다."""
    request_id: str
    query: str


@dataclass(frozen=True)
class LastDiagnosis:
    """후속 질문이 이어받을 마지막 진단. 관측값은 달라지므로 저장하지 않는다."""
    targets: tuple[str, ...]
    query: str


class SqliteSessionStore:
    def __init__(self, db_path: Path = DB_PATH):
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS messages ("
            " thread_id TEXT, role TEXT, content TEXT, created TEXT, validation_status TEXT)"
        )
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS last_diagnoses ("
            " thread_id TEXT PRIMARY KEY, targets TEXT NOT NULL, query TEXT NOT NULL)"
        )
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS runs ("
            " created TEXT NOT NULL, thread_id TEXT NOT NULL, query TEXT NOT NULL,"
            " status TEXT NOT NULL, prompt_version TEXT NOT NULL, metrics TEXT NOT NULL)"
        )
        # 이전 버전의 질문을 보존하면서 식별자 열을 추가한다. 초기화끼리 경합하지 않게 잠근다.
        try:
            self.conn.execute("BEGIN IMMEDIATE")
            self.conn.execute(
                "CREATE TABLE IF NOT EXISTS pending_targets ("
                " thread_id TEXT PRIMARY KEY, query TEXT NOT NULL, request_id TEXT NOT NULL)"
            )
            columns = {row[1] for row in self.conn.execute("PRAGMA table_info(messages)")}
            if "validation_status" not in columns:
                self.conn.execute("ALTER TABLE messages ADD COLUMN validation_status TEXT")
            columns = {row[1] for row in self.conn.execute("PRAGMA table_info(pending_targets)")}
            if "request_id" not in columns:
                self.conn.execute("ALTER TABLE pending_targets ADD COLUMN request_id TEXT")
                for (thread_id,) in self.conn.execute("SELECT thread_id FROM pending_targets").fetchall():
                    self.conn.execute("UPDATE pending_targets SET request_id=? WHERE thread_id=?",
                                      (uuid4().hex, thread_id))
            self.conn.commit()
        except Exception:
            self.conn.rollback()
            self.conn.close()
            raise

    def load(self, thread_id: str) -> list[dict]:
        rows = self.conn.execute(
            "SELECT role, content FROM messages WHERE thread_id=? ORDER BY rowid",
            (thread_id,),
        ).fetchall()
        return [{"role": r, "content": c} for r, c in rows]

    def transcript(self, thread_id: str) -> list[dict]:
        """화면 복원용 이력. 모델 입력인 load()와 달리 답변의 검증 상태를 포함한다."""
        rows = self.conn.execute(
            "SELECT role, content, validation_status FROM messages WHERE thread_id=? ORDER BY rowid",
            (thread_id,),
        ).fetchall()
        return [{"role": r, "content": c, **({"validation_status": v} if v else {})}
                for r, c, v in rows]

    def append(self, thread_id: str, role: str, content: str,
               validation_status: str | None = None) -> None:
        self.conn.execute(
            "INSERT INTO messages (thread_id, role, content, created, validation_status)"
            " VALUES (?,?,?,?,?)",
            (thread_id, role, content, datetime.now().isoformat(), validation_status),
        )
        self.conn.commit()

    def record_run(self, thread_id: str, query: str, status: str, version: str, metrics: dict) -> None:
        """요청별 비용·시간·반려 사유. evaluation/run_report.py가 읽는다."""
        self.conn.execute(
            "INSERT INTO runs VALUES (?,?,?,?,?,?)",
            (datetime.now().isoformat(), thread_id, query, status, version,
             json.dumps(metrics, ensure_ascii=False)))
        self.conn.commit()

    def threads(self, prefix: str) -> list[dict]:
        """접두사가 같은 대화를 최근 순으로, 첫 질문을 제목 삼아 돌려준다."""
        rows = self.conn.execute(
            "SELECT thread_id, MAX(created),"
            " (SELECT content FROM messages f WHERE f.thread_id=m.thread_id AND f.role='user'"
            "  ORDER BY rowid LIMIT 1)"
            " FROM messages m WHERE substr(thread_id, 1, length(?))=?"
            " GROUP BY thread_id ORDER BY MAX(rowid) DESC",
            (prefix, prefix),
        ).fetchall()
        return [{"thread_id": t, "updated": u, "title": title or ""} for t, u, title in rows]

    def close(self) -> None:
        self.conn.close()

    def pending_target(self, thread_id: str) -> PendingTarget | None:
        """확인 대기 중인 원래 질문과 요청 식별자를 함께 가져온다."""
        row = self.conn.execute(
            "SELECT request_id, query FROM pending_targets WHERE thread_id=?", (thread_id,),
        ).fetchone()
        return PendingTarget(*row) if row else None

    def set_pending_target(self, thread_id: str, query: str) -> None:
        """재시작 뒤에도 대상 선택으로 원래 질문을 이어갈 수 있도록 저장한다."""
        self.conn.execute(
            "INSERT INTO pending_targets (thread_id, query, request_id) VALUES (?, ?, ?) "
            "ON CONFLICT(thread_id) DO UPDATE SET query=excluded.query, request_id=excluded.request_id",
            (thread_id, query, uuid4().hex),
        )
        self.conn.commit()

    def clear_pending_target(self, thread_id: str, *, expected_request_id: str | None = None) -> None:
        """진단 완료 시 그 요청만 지운다. 같은 문장의 새 확인 요청도 보존한다."""
        if expected_request_id is None:
            self.conn.execute("DELETE FROM pending_targets WHERE thread_id=?", (thread_id,))
        else:
            self.conn.execute("DELETE FROM pending_targets WHERE thread_id=? AND request_id=?",
                              (thread_id, expected_request_id))
        self.conn.commit()

    def last_diagnosis(self, thread_id: str) -> LastDiagnosis | None:
        """이 대화에서 마지막으로 진단한 대상과 증상이 담긴 질문을 가져온다."""
        row = self.conn.execute(
            "SELECT targets, query FROM last_diagnoses WHERE thread_id=?", (thread_id,),
        ).fetchone()
        return LastDiagnosis(tuple(json.loads(row[0])), row[1]) if row else None

    def set_last_diagnosis(self, thread_id: str, targets: list[str], query: str) -> None:
        self.conn.execute(
            "INSERT INTO last_diagnoses (thread_id, targets, query) VALUES (?, ?, ?) "
            "ON CONFLICT(thread_id) DO UPDATE SET targets=excluded.targets, query=excluded.query",
            (thread_id, json.dumps(targets), query),
        )
        self.conn.commit()
