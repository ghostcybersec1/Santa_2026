"""Local FastAPI contract for aggregate evaluation and interactive arithmetic."""

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal
import json
from threading import BoundedSemaphore

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, model_validator
from src.inference_pipeline.solve import Calculator
from src.solver.engine import Puzzle, replay

Number = Annotated[int, Field(strict=True, ge=1, le=10**18)]
Register = Annotated[int, Field(strict=True, ge=0, lt=48)]
Instruction = tuple[Literal["+", "-", "*", "/"], Register, Register, Register]


class Inputs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    starting_values: list[Number] = Field(min_length=1, max_length=8)
    targets: list[Number] = Field(min_length=1, max_length=32)
    value_limit: Number

    @model_validator(mode="after")
    def check(self):
        if max(self.starting_values + self.targets) > self.value_limit:
            raise ValueError("A starting value or target exceeds the limit")
        if any(len(a) != len(set(a)) for a in (self.starting_values, self.targets)):
            raise ValueError("Use distinct starts and distinct targets")
        return self

    def puzzle(self):
        return Puzzle(
            "interactive",
            tuple(self.starting_values),
            tuple(sorted(self.targets)),
            self.value_limit,
        )


class Verification(Inputs):
    program: list[Instruction] = Field(max_length=4096)


class Step(BaseModel):
    step: int
    left: int
    op: str
    right: int
    destination: int
    result: int
    hit: bool


class Solution(BaseModel):
    instructions: int
    baseline: int
    program: list[Instruction]
    selector: str
    policies: list[str]
    method: str
    targets: int
    initial_hits: list[int]
    trace: list[Step]


def create_app(root=Path(".")):
    slots = BoundedSemaphore(2)

    @asynccontextmanager
    async def lifespan(app):
        app.state.calculator = Calculator(root)
        yield

    service = FastAPI(
        title="Santa 2026 · Elf Calculator",
        version="1.0.0",
        lifespan=lifespan,
        description="Verified puzzle programs and aggregate experiments. Integer inputs only.",
    )

    @service.get("/health")
    def health(request: Request):
        calc = request.app.state.calculator
        return {"status": "ok", "selector": calc.mode, "evidence": calc.summary is not None}

    @service.get("/v1/summary")
    def summary(request: Request):
        result = request.app.state.calculator.summary
        if not result:
            raise HTTPException(503, "Run the batch to build local evidence")
        return result

    @service.post("/v1/solve", response_model=Solution)
    def solve(data: Inputs, request: Request):
        if not slots.acquire(blocking=False):
            raise HTTPException(429, "Two solves are already running")
        try:
            return request.app.state.calculator.solve(data.puzzle())
        finally:
            slots.release()

    @service.post("/v1/verify")
    def verify(data: Verification):
        program = [list(row) for row in data.program]
        if len(json.dumps(program, separators=(",", ":")).encode()) > 131072:
            raise HTTPException(422, "Program exceeds the decoded field size")
        try:
            return {"valid": True, "instructions": replay(data.puzzle(), program)}
        except ValueError as e:
            raise HTTPException(422, str(e)) from e

    return service


app = create_app()
