import os

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import ValidationError

load_dotenv()

from app.schemas import AnalyzeTicketRequest, AnalyzeTicketResponse
from app.investigator import analyze_ticket

app = FastAPI(
    title="QueueStorm Investigator",
    version="1.0.0",
    description="AI/API SupportOps investigator for digital finance tickets.",
)


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/analyze-ticket", response_model=AnalyzeTicketResponse)
async def analyze_ticket_endpoint(req: AnalyzeTicketRequest):
    if not req.complaint or not req.complaint.strip():
        raise HTTPException(
            status_code=422,
            detail="complaint must not be empty",
        )

    use_llm = os.getenv("USE_LLM", "false").lower() == "true"

    try:
        result = await analyze_ticket(req, use_llm=use_llm)
        return AnalyzeTicketResponse(**result)

    except ValidationError:
        raise HTTPException(
            status_code=500,
            detail="internal response schema validation failed",
        )

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="internal analysis error",
        )


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """
    Prevents stack traces/secrets from leaking.
    """
    return JSONResponse(
        status_code=500,
        content={"detail": "internal server error"},
    )
