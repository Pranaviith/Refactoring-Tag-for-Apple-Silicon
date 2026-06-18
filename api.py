"""Tag-Forge REST API."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

import service

app = FastAPI(title="Tag-Forge API", version="1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class StartRequest(BaseModel):
    input_folder: str
    tags: str | list[str] = Field(default=service.DEFAULT_TAGS)
    threshold: float = Field(default=service.DEFAULT_THRESHOLD, ge=0.0, le=1.0)
    output_root: str = Field(default=service.DEFAULT_OUTPUT)
    use_sam2: bool = True


class ExportRequest(BaseModel):
    output_root: str = Field(default=service.DEFAULT_OUTPUT)
    tags: str | list[str] = Field(default=service.DEFAULT_TAGS)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/pipeline/status")
def pipeline_status():
    return service.get_status()


@app.post("/pipeline/start")
def pipeline_start(req: StartRequest):
    result = service.start_pipeline(
        req.input_folder,
        req.tags,
        req.threshold,
        req.output_root,
        req.use_sam2,
    )
    if not result["ok"]:
        raise HTTPException(status_code=400, detail=result["message"])
    return result


@app.post("/export")
def export_dataset(req: ExportRequest):
    data = service.build_export(req.output_root, req.tags)
    if not data["zip_path"]:
        raise HTTPException(status_code=404, detail="No final dataset to export.")
    return data


@app.get("/export/download")
def download_latest(output_root: str = service.DEFAULT_OUTPUT):
    root = Path(output_root)
    zips = sorted(root.glob("Dataset_v*.zip"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not zips:
        raise HTTPException(status_code=404, detail="No export zip found.")
    return FileResponse(zips[0], filename=zips[0].name, media_type="application/zip")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=False)
