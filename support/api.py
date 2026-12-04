
import os
import secrets
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, StringConstraints

from support.models import load_model
from support.settings import ARTIFACTS, DB, MODEL
from support.workflow import Store, process

class Ticket(BaseModel):
    text: Annotated[
        str,
        StringConstraints(
            strip_whitespace=True,
            min_length=3,
            max_length=2000
        )
    ]
    order_id: Annotated[
        str,
        StringConstraints(pattern=r"^ORD-\d{4}$")
    ] | None = None

class Review(BaseModel):
    approve: bool

def create_app(store=None, model=None, graph=None, keys=None):
    if keys is None:
        # Local accounts for testing with simulated customer records.
        keys = {
            "alice": os.getenv("SUPPORT_ALICE_KEY", "alice-local"),
            "bob": os.getenv("SUPPORT_BOB_KEY", "bob-local"),
            "reviewer": os.getenv("SUPPORT_REVIEWER_KEY", "reviewer-local"),
        }

    if not all(keys.values()) or len(set(keys.values())) != len(keys):
        raise ValueError("API keys must be unique and non-empty")

    if graph is None:
        graph = os.getenv("SUPPORT_GRAPH", "0") == "1"

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.store = store if store is not None else Store(DB)

        if model is not None:
            app.state.model = model
        else:
            model_type = os.getenv("SUPPORT_MODEL", "demo")
            base_model = os.getenv("SUPPORT_BASE_MODEL", MODEL)
            adapter_path = Path(
                os.getenv("SUPPORT_ADAPTER", str(ARTIFACTS / "adapter"))
            )
            revision = os.getenv("SUPPORT_REVISION")

            app.state.model = load_model(
                model_type,
                base_model,
                adapter_path,
                revision
            )

        yield

    app = FastAPI(title="Support Ticket API", lifespan=lifespan)

    def identity(x_api_key: Annotated[str, Header()] = ""):
        for person, key in keys.items():
            if secrets.compare_digest(x_api_key.encode(), key.encode()):
                return person

        raise HTTPException(status_code=401, detail="Invalid API key")

    def customer(person=Depends(identity)):
        if person == "reviewer":
            raise HTTPException(
                status_code=403,
                detail="Customer key required"
            )

        return person

    def reviewer(person=Depends(identity)):
        if person != "reviewer":
            raise HTTPException(
                status_code=403,
                detail="Reviewer key required"
            )

        return person

    @app.get("/health")
    def health():
        return {
            "status": "ok",
            "model": app.state.model.name,
            "graph": graph,
            "simulation": True,
        }

    @app.post("/tickets", status_code=201)
    def submit(ticket: Ticket, person=Depends(customer)):
        try:
            return process(
                app.state.store,
                app.state.model,
                person,
                ticket.text,
                ticket.order_id,
                graph
            )
        except ValueError as exc:
            raise HTTPException(
                status_code=422,
                detail=str(exc)
            ) from exc

    @app.get("/tickets/{case_id}")
    def get_ticket(case_id: str, person=Depends(identity)):
        owner = None if person == "reviewer" else person

        try:
            return app.state.store.case(case_id, owner)
        except LookupError as exc:
            raise HTTPException(
                status_code=404,
                detail=str(exc)
            ) from exc

    @app.get("/reviews")
    def pending(person=Depends(reviewer)):
        return app.state.store.pending()

    @app.post("/reviews/{case_id}")
    def review(case_id: str, decision: Review, person=Depends(reviewer)):
        try:
            return app.state.store.review(
                case_id,
                person,
                decision.approve
            )
        except LookupError as exc:
            raise HTTPException(
                status_code=404,
                detail=str(exc)
            ) from exc
        except ValueError as exc:
            raise HTTPException(
                status_code=409,
                detail=str(exc)
            ) from exc

    @app.get("/metrics")
    def metrics(person=Depends(reviewer)):
        return app.state.store.metrics()

    return app

app = create_app()


