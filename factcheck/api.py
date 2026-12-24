"""FastAPI service: POST /verify (one claim) and POST /check (whole draft)."""
from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from .checker import FactChecker
from .report import to_html

DEFAULT_DATA = Path(__file__).resolve().parent.parent / "data"


class ClaimIn(BaseModel):
    claim: str = Field(..., min_length=3, max_length=1000)


class DraftIn(BaseModel):
    text: str = Field(..., min_length=1, max_length=20000)


def create_app(data_dir: str | Path = DEFAULT_DATA, checker: FactChecker | None = None) -> FastAPI:
    fc = checker or FactChecker.from_data_dir(data_dir)
    app = FastAPI(title="Claim Fact-Checker", version="1.0.0",
                  description="Verifies marketing claims against approved (fictional) spec sheets.")

    @app.get("/health")
    def health():
        return {"status": "ok", "documents": len(fc.documents), "sentences": len(fc.retriever.sentences)}

    @app.post("/verify")
    def verify(body: ClaimIn):
        if not body.claim.strip():
            raise HTTPException(status_code=422, detail="claim is blank")
        return fc.verify(body.claim.strip()).to_dict()

    @app.post("/check")
    def check(body: DraftIn):
        return fc.check_draft(body.text)

    @app.post("/check/html", response_class=HTMLResponse)
    def check_html(body: DraftIn):
        return to_html(fc.check_draft(body.text))

    return app
