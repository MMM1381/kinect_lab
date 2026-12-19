"""Transactional local records and ordinary artifact files for a lab workspace."""
from contextlib import contextmanager, closing
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import shutil
import sqlite3
from uuid import uuid4


def identifier():
    return uuid4().hex


def now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


class Records:
    def __init__(self, connection):
        self.connection = connection

    def get(self, kind, record_id):
        row = self.connection.execute('SELECT payload FROM records WHERE kind=? AND id=?', (kind, record_id)).fetchone()
        if row is None:
            raise ValueError(f'{kind.replace("_", " ").capitalize()} not found')
        return json.loads(row[0])

    def list(self, kind, workspace_id=None):
        query = 'SELECT payload FROM records WHERE kind=?'
        args = [kind]
        if workspace_id is not None:
            query += ' AND workspace_id=?'
            args.append(workspace_id)
        return [json.loads(row[0]) for row in self.connection.execute(query+' ORDER BY created DESC, rowid DESC', args)]

    def put(self, kind, value, replace=False):
        payload = json.dumps(value, allow_nan=False)
        if replace:
            count = self.connection.execute('UPDATE records SET payload=? WHERE kind=? AND id=?',
                                            (payload, kind, value['id'])).rowcount
            if count != 1:
                raise ValueError('Record no longer exists')
        else:
            self.connection.execute('INSERT INTO records VALUES(?,?,?,?,?)',
                                    (kind, value['id'], value.get('workspace_id'), value['created_at'], payload))
        return value


class LabStore:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.database = self.root/'lab.sqlite3'
        with closing(self.connect()) as connection:
            connection.execute('PRAGMA journal_mode=WAL')
            connection.execute('CREATE TABLE IF NOT EXISTS records '
                               '(kind TEXT, id TEXT PRIMARY KEY, workspace_id TEXT, created TEXT, payload TEXT)')
            connection.execute('CREATE INDEX IF NOT EXISTS records_owner ON records(kind,workspace_id)')

    def connect(self):
        return sqlite3.connect(self.database, timeout=20)

    @contextmanager
    def transaction(self):
        connection = self.connect()
        try:
            connection.execute('BEGIN IMMEDIATE')
            yield Records(connection)
            connection.commit()
        except BaseException:
            connection.rollback()
            raise
        finally:
            connection.close()

    def get(self, kind, record_id):
        with closing(self.connect()) as connection:
            return Records(connection).get(kind, record_id)

    def list(self, kind, workspace_id=None):
        with closing(self.connect()) as connection:
            return Records(connection).list(kind, workspace_id)

    def save(self, kind, value, replace=False):
        with self.transaction() as records:
            return records.put(kind, value, replace)

    def directory(self, workspace_id, category, record_id):
        if not all(re.fullmatch(r'[a-zA-Z0-9_-]+', part) for part in (workspace_id, category, record_id)):
            raise ValueError('Invalid artifact identifier')
        return self.root/'workspaces'/workspace_id/category/record_id

    def artifact(self, relative):
        path = (self.root/relative).resolve()
        if not path.is_relative_to(self.root) or not path.is_file():
            raise ValueError('Artifact not found')
        return path

    def relative(self, path):
        return str(Path(path).resolve().relative_to(self.root))

    def delete_workspace(self, workspace_id):
        """Delete every record for a workspace and its on-disk directory."""
        import shutil

        self.get("workspace", workspace_id)  # raises if unknown
        workspaces_root = (self.root / "workspaces").resolve()
        directory = (workspaces_root / workspace_id).resolve()
        if directory == workspaces_root or not directory.is_relative_to(workspaces_root):
            raise ValueError("Refusing to delete a workspace outside the workspaces root")
        with self.transaction() as records:
            records.connection.execute(
                "DELETE FROM records WHERE workspace_id=? OR (kind='workspace' AND id=?)",
                (workspace_id, workspace_id),
            )
        if directory.exists():
            shutil.rmtree(directory)
        return [w["id"] for w in self.list("workspace")]

