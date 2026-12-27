import os, uuid
from datetime import datetime, timezone
from pathlib import Path
from fastapi import BackgroundTasks, FastAPI, HTTPException, UploadFile
from sqlalchemy import JSON, DateTime, String, create_engine, select
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column

engine = create_engine(os.getenv("DATABASE_URL", "sqlite:///runs.db"))
UPLOADS = Path(os.getenv("UPLOAD_DIR", "uploads"))
UPLOADS.mkdir(exist_ok=True)
MAX_BYTES = 200 * 1024 * 1024

class Base(DeclarativeBase):
    pass

class Run(Base):
    __tablename__ = "runs"
    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    filename: Mapped[str] = mapped_column(String(255))
    status: Mapped[str] = mapped_column(String(20), default="processing")
    result: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    error: Mapped[str | None] = mapped_column(String(500), nullable=True)
    created: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))

Base.metadata.create_all(engine)
app = FastAPI(title="Conveyor counter")
_model = None

def run_count(path):
    global _model
    line, axis = float(os.getenv("LINE", "0.5")), os.getenv("AXIS", "x")
    weights = Path(os.getenv("WEIGHTS", "models/best.pth"))
    if not weights.exists():  # no trained model yet: count anything that moves
        from ml.motion import count_moving
        return count_moving(path, line, axis)
    from ml.count import count_video  # imported late so tests do not need PyTorch
    from ml.detector import load
    _model = _model or load(weights)
    return count_video(_model, path, line, axis)

def process(run_id, path):
    with Session(engine) as db:
        run = db.get(Run, run_id)
        try:
            run.result, run.status = run_count(path), "done"
        except Exception as e:
            run.error, run.status = str(e)[:500], "failed"
        finally:
            path.unlink(missing_ok=True)
        db.commit()

def as_dict(r):
    return {k: getattr(r, k) for k in ("id", "filename", "status", "result", "error", "created")}

@app.post("/api/runs", status_code=202)
def create_run(file: UploadFile, tasks: BackgroundTasks):
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in {".mp4", ".mov", ".avi", ".mkv"}:
        raise HTTPException(400, "Upload an MP4, MOV, AVI or MKV video")
    run_id = uuid.uuid4().hex
    path, size = UPLOADS / f"{run_id}{suffix}", 0
    with path.open("wb") as out:
        while chunk := file.file.read(1024 * 1024):
            size += len(chunk)
            if size > MAX_BYTES:
                out.close(); path.unlink()
                raise HTTPException(413, "Video is larger than 200 MB")
            out.write(chunk)
    with Session(engine) as db:
        db.add(Run(id=run_id, filename=file.filename[:255]))
        db.commit()
    tasks.add_task(process, run_id, path)
    return {"id": run_id}

@app.get("/api/runs")
def list_runs():
    with Session(engine) as db:
        return [as_dict(r) for r in db.scalars(select(Run).order_by(Run.created.desc()).limit(50))]
