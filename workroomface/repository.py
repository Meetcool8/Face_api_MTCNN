from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator

import numpy as np

from .config import Settings

try:
    import pyodbc
except ModuleNotFoundError:  # pragma: no cover - depends on deployment image.
    pyodbc = None  # type: ignore[assignment]


class RepositoryError(Exception):
    pass


@dataclass
class FaceRecord:
    user_id: str
    filename: str
    original_path: str
    cropped_path: str
    user_dir: str
    embedding: np.ndarray
    last_confidence: float | None = None
    image_hash: str | None = None
    model_version: str | None = None
    embedding_dim: int = 512


class SqlServerFaceRepository:
    table_name = "tblUserFaceDetail"
    sequence_name = "WorkRoomFaceUserIdSeq"

    def __init__(self, settings: Settings):
        self.settings = settings
        self._columns_cache: set[str] | None = None
        self._sequence_exists_cache: bool | None = None

    @contextmanager
    def connect(self) -> Iterator[object]:
        if pyodbc is None:
            raise RepositoryError("pyodbc is not installed.")
        try:
            conn = pyodbc.connect(
                self.connection_string(),
                timeout=self.settings.db_timeout_seconds,
            )
        except Exception as exc:  # pyodbc raises driver-specific errors.
            raise RepositoryError("Database connection failed.") from exc
        try:
            yield conn
        finally:
            conn.close()

    def connection_string(self) -> str:
        parts = [
            f"Driver={self.settings.db_driver}",
            f"Server={self.settings.db_server}",
            f"Database={self.settings.db_name}",
        ]
        if self.settings.db_trusted_connection:
            parts.append("Trusted_Connection=yes")
        else:
            parts.append(f"UID={self.settings.db_username}")
            parts.append(f"PWD={self.settings.db_password}")
        if self.settings.db_encrypt:
            parts.append(f"Encrypt={self.settings.db_encrypt}")
        if self.settings.db_trust_server_certificate:
            parts.append(f"TrustServerCertificate={self.settings.db_trust_server_certificate}")
        return ";".join(parts) + ";"

    def ping(self) -> bool:
        try:
            with self.connect() as conn:
                cursor = conn.cursor()
                cursor.execute("SELECT 1")
                cursor.fetchone()
            return True
        except RepositoryError:
            return False
        except Exception:
            return False

    def schema_issues(self) -> list[str]:
        required = {"user_id", "embedding"}
        try:
            with self.connect() as conn:
                cursor = conn.cursor()
                columns = self._table_columns(cursor)
        except RepositoryError as exc:
            return [str(exc)]
        except Exception:
            return ["Unable to inspect database schema."]

        if not columns:
            return [f"{self.table_name} table was not found."]
        missing = sorted(required - columns)
        return [f"Missing required column: {column}" for column in missing]

    def load_all(self) -> dict[str, FaceRecord]:
        with self.connect() as conn:
            cursor = conn.cursor()
            columns = self._table_columns(cursor)
            if not columns:
                raise RepositoryError(f"{self.table_name} table was not found.")

            select_columns = [
                "user_id",
                "filename",
                "original_path",
                "cropped_path",
                "user_dir",
                "embedding",
                "last_confidence",
            ]
            optional_columns = ["image_hash", "model_version", "embedding_dim"]
            select_columns.extend(column for column in optional_columns if column in columns)

            cursor.execute(
                f"SELECT {', '.join(select_columns)} FROM {self.table_name} ORDER BY created_at"
            )
            records: dict[str, FaceRecord] = {}
            for row in cursor.fetchall():
                data = dict(zip(select_columns, row))
                embedding_bytes = data.get("embedding")
                if not embedding_bytes:
                    continue
                embedding = np.frombuffer(bytes(embedding_bytes), dtype=np.float32)
                if embedding.shape[0] != 512:
                    continue
                user_id = str(data["user_id"])
                records[user_id] = FaceRecord(
                    user_id=user_id,
                    filename=data.get("filename") or "",
                    original_path=data.get("original_path") or "",
                    cropped_path=data.get("cropped_path") or "",
                    user_dir=data.get("user_dir") or "",
                    embedding=embedding,
                    last_confidence=data.get("last_confidence"),
                    image_hash=data.get("image_hash"),
                    model_version=data.get("model_version"),
                    embedding_dim=int(data.get("embedding_dim") or embedding.shape[0]),
                )
            return records

    def allocate_user_id(self) -> str:
        with self.connect() as conn:
            cursor = conn.cursor()
            if self._sequence_exists(cursor):
                cursor.execute(f"SELECT NEXT VALUE FOR dbo.{self.sequence_name}")
                value = int(cursor.fetchone()[0])
                return f"{self.settings.id_prefix}{value}"

            prefix = self.settings.id_prefix
            start_index = len(prefix) + 1
            cursor.execute(
                f"""
                SELECT ISNULL(MAX(TRY_CONVERT(INT, SUBSTRING(user_id, ?, 32))), 0) + 1
                FROM {self.table_name} WITH (UPDLOCK, HOLDLOCK)
                WHERE user_id LIKE ?
                  AND TRY_CONVERT(INT, SUBSTRING(user_id, ?, 32)) IS NOT NULL
                """,
                start_index,
                f"{prefix}%",
                start_index,
            )
            value = int(cursor.fetchone()[0])
            conn.commit()
            return f"{prefix}{value}"

    def save_user(self, record: FaceRecord) -> None:
        with self.connect() as conn:
            cursor = conn.cursor()
            columns = self._table_columns(cursor)
            embedding_bytes = record.embedding.astype(np.float32).tobytes()

            cursor.execute(
                f"SELECT user_id FROM {self.table_name} WITH (UPDLOCK, HOLDLOCK) WHERE user_id = ?",
                record.user_id,
            )
            exists = cursor.fetchone() is not None
            base_values = {
                "filename": record.filename,
                "original_path": record.original_path,
                "cropped_path": record.cropped_path,
                "user_dir": record.user_dir,
                "embedding": embedding_bytes,
                "last_confidence": record.last_confidence,
                "image_hash": record.image_hash,
                "model_version": record.model_version,
                "embedding_dim": record.embedding_dim,
            }

            if exists:
                update_columns = [
                    column
                    for column in base_values
                    if column in columns and column != "embedding_dim"
                ]
                assignments = ", ".join(f"{column} = ?" for column in update_columns)
                if "updated_at" in columns:
                    assignments += ", updated_at = GETDATE()"
                values = [base_values[column] for column in update_columns]
                values.append(record.user_id)
                cursor.execute(
                    f"UPDATE {self.table_name} SET {assignments} WHERE user_id = ?",
                    *values,
                )
            else:
                insert_columns = ["user_id"] + [column for column in base_values if column in columns]
                placeholders = ", ".join("?" for _ in insert_columns)
                values = [
                    record.user_id if column == "user_id" else base_values[column]
                    for column in insert_columns
                ]
                cursor.execute(
                    f"""
                    INSERT INTO {self.table_name} ({', '.join(insert_columns)})
                    VALUES ({placeholders})
                    """,
                    *values,
                )
            conn.commit()

    def delete_user(self, user_id: str) -> bool:
        with self.connect() as conn:
            cursor = conn.cursor()
            cursor.execute(f"DELETE FROM {self.table_name} WHERE user_id = ?", user_id)
            deleted = cursor.rowcount > 0
            conn.commit()
            return deleted

    def clear_all(self) -> None:
        with self.connect() as conn:
            cursor = conn.cursor()
            cursor.execute(f"DELETE FROM {self.table_name}")
            conn.commit()

    def update_verification(self, user_id: str, confidence: float) -> None:
        with self.connect() as conn:
            cursor = conn.cursor()
            columns = self._table_columns(cursor)
            assignments = ["last_confidence = ?"]
            if "last_verified_at" in columns:
                assignments.append("last_verified_at = GETDATE()")
            if "updated_at" in columns:
                assignments.append("updated_at = GETDATE()")
            cursor.execute(
                f"UPDATE {self.table_name} SET {', '.join(assignments)} WHERE user_id = ?",
                confidence,
                user_id,
            )
            conn.commit()

    def stats(self) -> dict[str, object]:
        with self.connect() as conn:
            cursor = conn.cursor()
            cursor.execute(f"SELECT COUNT(*) FROM {self.table_name}")
            total_users = int(cursor.fetchone()[0])

            cursor.execute(
                f"""
                SELECT COUNT(*) FROM {self.table_name}
                WHERE last_verified_at >= DATEADD(day, -7, GETDATE())
                """
            )
            recent = int(cursor.fetchone()[0])

            cursor.execute(
                f"SELECT AVG(last_confidence) FROM {self.table_name} WHERE last_confidence IS NOT NULL"
            )
            avg = cursor.fetchone()[0]

            cursor.execute(
                f"SELECT TOP 5 user_id, created_at FROM {self.table_name} ORDER BY created_at DESC"
            )
            latest = [
                {"user_id": str(row[0]), "created_at": row[1].isoformat()}
                for row in cursor.fetchall()
            ]
            return {
                "total_users": total_users,
                "recent_verifications_7days": recent,
                "average_confidence": round(float(avg), 4) if avg is not None else None,
                "latest_users": latest,
            }

    def _table_columns(self, cursor: object) -> set[str]:
        if self._columns_cache is not None:
            return self._columns_cache
        cursor.execute(
            """
            SELECT LOWER(COLUMN_NAME)
            FROM INFORMATION_SCHEMA.COLUMNS
            WHERE TABLE_NAME = ?
            """,
            self.table_name,
        )
        self._columns_cache = {str(row[0]) for row in cursor.fetchall()}
        return self._columns_cache

    def _sequence_exists(self, cursor: object) -> bool:
        if self._sequence_exists_cache is not None:
            return self._sequence_exists_cache
        try:
            cursor.execute(
                """
                SELECT COUNT(*)
                FROM sys.sequences
                WHERE name = ? AND SCHEMA_NAME(schema_id) = 'dbo'
                """,
                self.sequence_name,
            )
            self._sequence_exists_cache = int(cursor.fetchone()[0]) > 0
        except Exception:
            self._sequence_exists_cache = False
        return self._sequence_exists_cache
