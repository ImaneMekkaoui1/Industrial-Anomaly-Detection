"""Short SQLite transactions. Earlier Streamlit rows remain readable without images."""
import csv
import io
import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from backend.schemas import Feedback, Summary

FIELDS = ", ".join(Summary.model_fields)


class Store:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("""CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL,
                filename TEXT NOT NULL, predicted_class TEXT NOT NULL,
                predicted_label TEXT NOT NULL, confidence REAL NOT NULL,
                top3_json TEXT NOT NULL, inference_time_ms REAL NOT NULL,
                total_processing_time_ms REAL NOT NULL, feedback_status TEXT,
                feedback_true_class TEXT, feedback_comment TEXT)""")
            db.execute("""CREATE TABLE IF NOT EXISTS analysis (
                id INTEGER PRIMARY KEY REFERENCES predictions(id),
                message TEXT, architecture TEXT, original BLOB, gradcam BLOB)""")
            db.execute("CREATE INDEX IF NOT EXISTS by_date ON predictions(created_at)")
            db.execute("CREATE INDEX IF NOT EXISTS by_class ON predictions(predicted_class)")

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        try:
            with db:
                yield db
        finally:
            db.close()

    def save(self, result, original, gradcam, architecture):
        now = datetime.now().astimezone().isoformat(timespec="seconds")
        with self.connect() as db:
            pk = db.execute("""INSERT INTO predictions
                (created_at,filename,predicted_class,predicted_label,confidence,top3_json,
                 inference_time_ms,total_processing_time_ms)
                VALUES (?,?,?,?,?,?,?,?)""", (
                now, result["image_info"]["filename"], result["predicted_class"],
                result["predicted_label"], result["confidence"], json.dumps(result["top_3"]),
                result["inference_time_ms"], result["total_processing_time_ms"]
            )).lastrowid
            db.execute("INSERT INTO analysis VALUES (?,?,?,?,?)",
                       (pk, result["message"], architecture, original, gradcam))
        return {"id": pk, "created_at": now, **result}

    def detail(self, pk):
        import base64
        with self.connect() as db:
            row = db.execute(f"""SELECT {FIELDS},top3_json,original,gradcam,message,architecture
                FROM predictions LEFT JOIN analysis USING(id) WHERE id=?""", (pk,)).fetchone()
        if row is None:
            return None
        data = dict(row)
        data["top_3"] = json.loads(data.pop("top3_json"))
        for key in ("original", "gradcam"):
            blob = data.pop(key)
            data[key + "_base64"] = base64.b64encode(blob).decode() if blob else None
        return data

    def review(self, pk: int, feedback: Feedback):
        with self.connect() as db:
            row = db.execute("SELECT predicted_class FROM predictions WHERE id=?", (pk,)).fetchone()
            if not row:
                return None
            expected = row[0] if feedback.status == "correct" else feedback.true_class
            if not expected or (feedback.status == "incorrect" and expected == row[0]):
                raise ValueError("Sélectionnez une autre classe pour corriger la prédiction.")
            db.execute("""UPDATE predictions SET feedback_status=?,feedback_true_class=?,
                          feedback_comment=? WHERE id=?""",
                       (feedback.status, expected, feedback.comment.strip(), pk))
            return dict(db.execute(f"SELECT {FIELDS} FROM predictions WHERE id=?", (pk,)).fetchone())

    def search(self, filters, limit=25, offset=0):
        where, args = filters
        with self.connect() as db:
            total = db.execute(f"SELECT count(*) FROM predictions {where}", args).fetchone()[0]
            rows = db.execute(f"""SELECT {FIELDS} FROM predictions {where}
                ORDER BY id DESC LIMIT ? OFFSET ?""", (*args, limit, offset))
            return {"total": total, "items": [dict(r) for r in rows]}

    def export(self, filters):
        where, args = filters
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow([*Summary.model_fields, "top3_json"])
        yield "\ufeff" + buf.getvalue()
        with self.connect() as db:
            for row in db.execute(f"SELECT {FIELDS},top3_json FROM predictions {where} ORDER BY id DESC", args):
                buf.seek(0)
                buf.truncate()
                writer.writerow([safe_cell(x) for x in row])
                yield buf.getvalue()

    def stats(self, labels):
        counts = dict.fromkeys(labels, 0)
        with self.connect() as db:
            db.execute("BEGIN")
            counts.update(db.execute("SELECT predicted_class,count(*) FROM predictions GROUP BY 1"))
            avg = db.execute("SELECT avg(total_processing_time_ms) FROM predictions").fetchone()[0]
            days = db.execute("""SELECT substr(created_at,1,10) AS day,count(*) AS count
                                 FROM predictions GROUP BY 1 ORDER BY 1""")
            return {"total": sum(counts.values()), "counts": counts,
                    "average_ms": avg, "timeline": [dict(r) for r in days]}


def safe_cell(value):
    if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + value
    return value
