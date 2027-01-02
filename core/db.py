import json
import sqlite3
import uuid
from pathlib import Path

from core.formulas import FormulaSpec


class FormulaStorage:
    def __init__(self, db_path=None):
        if db_path:
            self.db_path = Path(db_path)
        else:
            self.db_path = Path.home() / ".formula3d" / "library.db"

        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.create_table()

    def connect(self):
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def create_table(self):
        # создаем таблицу, если ее еще нет
        conn = self.connect()
        try:
            cur = conn.cursor()
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS custom_formulas (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    code TEXT NOT NULL,
                    params_json TEXT NOT NULL,
                    param_names_json TEXT NOT NULL,
                    active_params INTEGER NOT NULL,
                    ranges_json TEXT NOT NULL,
                    domain_json TEXT NOT NULL,
                    meta_json TEXT NOT NULL,
                    description TEXT NOT NULL DEFAULT '',
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
                """
            )
            conn.commit()
        finally:
            conn.close()

    def load_custom_formulas(self):
        # достаем сохраненные пользователем формулы
        conn = self.connect()
        try:
            cur = conn.cursor()
            rows = cur.execute(
                "SELECT * FROM custom_formulas ORDER BY created_at DESC"
            ).fetchall()
        finally:
            conn.close()

        ans = []
        for row in rows:
            ranges_raw = json.loads(row["ranges_json"])
            ranges = tuple(tuple(pair) for pair in ranges_raw)

            spec = FormulaSpec(
                id=row["id"],
                name=row["name"],
                kind=row["kind"],
                code=row["code"],
                params=tuple(json.loads(row["params_json"])),
                param_names=tuple(json.loads(row["param_names_json"])),
                active_params=int(row["active_params"]),
                ranges=ranges,
                domain=tuple(json.loads(row["domain_json"])),
                meta=json.loads(row["meta_json"]),
                description=row["description"],
                is_custom=True,
            )
            ans.append(spec)

        return ans

    def save_custom_formula(self, spec):
        # для новой формулы генерируем свой id
        if spec.id and spec.id.startswith("custom_"):
            formula_id = spec.id
        else:
            formula_id = f"custom_{uuid.uuid4().hex[:8]}"

        saved = FormulaSpec(
            id=formula_id,
            name=spec.name,
            kind=spec.kind,
            code=spec.code,
            params=tuple(float(v) for v in spec.params),
            param_names=tuple(spec.param_names),
            active_params=int(spec.active_params),
            ranges=tuple((float(lo), float(hi)) for lo, hi in spec.ranges),
            domain=tuple(float(v) for v in spec.domain),
            meta=dict(spec.meta),
            description=spec.description,
            is_custom=True,
        )

        conn = self.connect()
        try:
            cur = conn.cursor()
            cur.execute(
                """
                INSERT OR REPLACE INTO custom_formulas (
                    id, name, kind, code, params_json, param_names_json,
                    active_params, ranges_json, domain_json, meta_json, description
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    saved.id,
                    saved.name,
                    saved.kind,
                    saved.code,
                    json.dumps(saved.params),
                    json.dumps(saved.param_names, ensure_ascii=False),
                    saved.active_params,
                    json.dumps(saved.ranges),
                    json.dumps(saved.domain),
                    json.dumps(saved.meta, ensure_ascii=False),
                    saved.description,
                ),
            )
            conn.commit()
        finally:
            conn.close()

        return saved

    def delete_custom_formula(self, formula_id):
        # удаляем формулу по id
        conn = self.connect()
        try:
            cur = conn.cursor()
            cur.execute("DELETE FROM custom_formulas WHERE id = ?", (formula_id,))
            conn.commit()
        finally:
            conn.close()
