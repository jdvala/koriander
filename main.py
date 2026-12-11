import sys
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI
from pydantic import BaseModel

from koriander.pipeline import KorianderPipeline
from koriander.schema import ParsedGermanAddress
from koriander.settings import settings

pipeline_instance: KorianderPipeline | None = None


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncGenerator[None, None]:
    global pipeline_instance
    pipeline_instance = KorianderPipeline()
    try:
        yield
    finally:
        pipeline_instance.close()
        pipeline_instance = None


app = FastAPI(title="Koriander German Address Parser", lifespan=lifespan)


class ParseRequest(BaseModel):
    address: str


@app.post("/parse", response_model=ParsedGermanAddress)
def parse_endpoint(req: ParseRequest) -> ParsedGermanAddress:
    if pipeline_instance is None:
        raise RuntimeError("Koriander pipeline is not initialized")
    return pipeline_instance.parse(req.address)


def main() -> None:
    if len(sys.argv) >= 3 and sys.argv[1] == "parse":
        pipe = KorianderPipeline()
        try:
            result = pipe.parse(sys.argv[2])
            print(result.model_dump_json(indent=2))
        finally:
            pipe.close()
    elif len(sys.argv) >= 2 and sys.argv[1] == "serve":
        uvicorn.run("main:app", host=settings.api_host, port=settings.api_port, reload=False)
    else:
        print(
            'Usage:\n  uv run main.py parse "Kirchstr. 8, 97209 Veitshöchheim"\n  uv run main.py serve'
        )


if __name__ == "__main__":
    main()
