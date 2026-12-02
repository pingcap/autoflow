import asyncio
import hmac
import logging
import os
import re
from contextlib import asynccontextmanager, contextmanager
from threading import BoundedSemaphore, Lock
from typing import Annotated

import uvicorn
from fastapi import APIRouter, FastAPI, HTTPException
from pydantic import BaseModel, Field, TypeAdapter, model_validator
from starlette.responses import JSONResponse

if __package__:
    from .limits import MAX_BODY_BYTES, MAX_CHARACTERS, MAX_ITEMS, MAX_TEXT
    from .model_manifest import EMBEDDING_MODELS, RERANKER_MODELS
else:
    from limits import MAX_BODY_BYTES, MAX_CHARACTERS, MAX_ITEMS, MAX_TEXT
    from model_manifest import EMBEDDING_MODELS, RERANKER_MODELS


logging.basicConfig(
    format="%(asctime)s - %(name)s:%(lineno)d - %(levelname)s - %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)


PRE_LOAD_DEFAULT_EMBEDDING_MODEL = TypeAdapter(bool).validate_python(
    os.getenv("PRE_LOAD_DEFAULT_EMBEDDING_MODEL", "true")
)
PRE_LOAD_DEFAULT_RERANKER_MODEL = TypeAdapter(bool).validate_python(
    os.getenv("PRE_LOAD_DEFAULT_RERANKER_MODEL", "false")
)
DEFAULT_EMBEDDING_MODEL = os.getenv(
    "DEFAULT_EMBEDDING_MODEL", next(iter(EMBEDDING_MODELS))
)
DEFAULT_RERANKER_MODEL = os.getenv(
    "DEFAULT_RERANKER_MODEL", next(iter(RERANKER_MODELS))
)
if (
    DEFAULT_EMBEDDING_MODEL not in EMBEDDING_MODELS
    or DEFAULT_RERANKER_MODEL not in RERANKER_MODELS
):
    raise ValueError("Default models must be listed in the image's model manifest")

router = APIRouter()


@router.get("/healthz")
def healthz():
    return "OK"


EMBEDDING_MODEL_DICT = {}
RERANKER_MODEL_DICT = {}
MODEL_LOCK = Lock()
INFERENCE_SLOT = BoundedSemaphore(1)


@contextmanager
def inference_slot():
    if not INFERENCE_SLOT.acquire(blocking=False):
        raise HTTPException(429, "Model service is busy", headers={"Retry-After": "1"})
    try:
        yield
    finally:
        INFERENCE_SLOT.release()


def get_embedding_model(model_name):
    if model_name not in EMBEDDING_MODELS:
        raise HTTPException(400, "Embedding model is not approved")
    with MODEL_LOCK:
        if model_name not in EMBEDDING_MODEL_DICT:
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(
                model_name_or_path=model_name,
                revision=EMBEDDING_MODELS[model_name],
                trust_remote_code=False,
                local_files_only=True,
            )
            EMBEDDING_MODEL_DICT[model_name] = model
        return EMBEDDING_MODEL_DICT[model_name]


def get_reranker_model(model_name):
    if model_name not in RERANKER_MODELS:
        raise HTTPException(400, "Reranker model is not approved")
    with MODEL_LOCK:
        if model_name not in RERANKER_MODEL_DICT:
            from sentence_transformers import CrossEncoder

            RERANKER_MODEL_DICT[model_name] = CrossEncoder(
                model_name_or_path=model_name,
                revision=RERANKER_MODELS[model_name],
                model_kwargs={"torch_dtype": "auto", "use_safetensors": True},
                trust_remote_code=False,
                local_files_only=True,
            )
        return RERANKER_MODEL_DICT[model_name]


Text = Annotated[str, Field(min_length=1, max_length=MAX_TEXT)]
Texts = Annotated[list[Text], Field(min_length=1, max_length=MAX_ITEMS)]


class EmbeddingRequest(BaseModel):
    sentences: Texts
    model: str = Field(default=DEFAULT_EMBEDDING_MODEL, max_length=128)
    normalize_embeddings: bool = True

    @model_validator(mode="after")
    def validate_batch_size(self):
        if sum(map(len, self.sentences)) > MAX_CHARACTERS:
            raise ValueError("Embedding batch is too large")
        return self


class EmbeddingResponse(BaseModel):
    model: str
    embeddings: list[list]


@router.post("/embedding")
def get_texts_embedding(request: EmbeddingRequest) -> EmbeddingResponse:
    with inference_slot():
        embed_model = get_embedding_model(model_name=request.model)
        embeddings = embed_model.encode(
            sentences=request.sentences,
            batch_size=4,
            normalize_embeddings=request.normalize_embeddings,
        )
        return EmbeddingResponse(
            model=request.model,
            embeddings=embeddings.tolist(),
        )


class RerankerRequest(BaseModel):
    model: str = Field(default=DEFAULT_RERANKER_MODEL, max_length=128)
    query: Text
    passages: Texts

    @model_validator(mode="after")
    def validate_batch_size(self):
        if (
            len(self.query) * len(self.passages) + sum(map(len, self.passages))
            > MAX_CHARACTERS
        ):
            raise ValueError("Reranking batch is too large")
        return self


class RerankerResponse(BaseModel):
    model: str
    scores: list[float]


@router.post("/reranker")
def reranker_texts(request: RerankerRequest) -> RerankerResponse:
    with inference_slot():
        reranker_model = get_reranker_model(request.model)
        sentence_pairs = [(request.query, p) for p in request.passages]
        scores = reranker_model.predict(
            sentence_pairs, batch_size=4, convert_to_tensor=True
        )
        return RerankerResponse(model=request.model, scores=scores.tolist())


@asynccontextmanager
async def lifespan(app: FastAPI):
    token = os.environ.get("SIDECAR_AUTH_TOKEN", "")
    if not re.fullmatch(r"[A-Za-z0-9._~+/-]{32,128}={0,2}", token):
        raise RuntimeError(
            "Set a random SIDECAR_AUTH_TOKEN before starting the model service"
        )
    app.state.authorization = ("Bearer " + token).encode("ascii")
    if PRE_LOAD_DEFAULT_EMBEDDING_MODEL:
        logger.info(f"Loading default embedding model: {DEFAULT_EMBEDDING_MODEL}")
        get_embedding_model(DEFAULT_EMBEDDING_MODEL)
        logger.info("Default embedding model loaded")
    if PRE_LOAD_DEFAULT_RERANKER_MODEL:
        logger.info(f"Loading default reranker model: {DEFAULT_RERANKER_MODEL}")
        get_reranker_model(DEFAULT_RERANKER_MODEL)
        logger.info("Default reranker model loaded")
    yield


class InferenceAuthentication:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or (
            scope["method"] == "GET" and scope["path"] == "/api/v1/healthz"
        ):
            return await self.app(scope, receive, send)

        expected = getattr(scope["app"].state, "authorization", None)
        credentials = [
            value for name, value in scope["headers"] if name == b"authorization"
        ]
        if (
            expected is None
            or len(credentials) != 1
            or not hmac.compare_digest(credentials[0], expected)
        ):
            response = JSONResponse(
                {"detail": "Authentication required"},
                status_code=401,
                headers={"WWW-Authenticate": "Bearer"},
            )
            return await response(scope, receive, send)
        if scope["method"] != "POST":
            return await self.app(scope, receive, send)
        body = bytearray()
        try:
            async with asyncio.timeout(15):
                while True:
                    message = await receive()
                    if message["type"] == "http.disconnect":
                        return
                    chunk = message.get("body", b"")
                    if len(chunk) + len(body) > MAX_BODY_BYTES:
                        return await JSONResponse(
                            {"detail": "Request body too large"}, 413
                        )(scope, receive, send)
                    body.extend(chunk)
                    if not message.get("more_body", False):
                        break
        except TimeoutError:
            return await JSONResponse({"detail": "Request body timed out"}, 408)(
                scope, receive, send
            )

        buffered = bytes(body)

        async def bounded_receive():
            nonlocal buffered
            if buffered is None:
                return await receive()
            message = {"type": "http.request", "body": buffered, "more_body": False}
            buffered = None
            return message

        return await self.app(scope, bounded_receive, send)


app = FastAPI(lifespan=lifespan)
app.add_middleware(InferenceAuthentication)
app.include_router(router=router, prefix="/api/v1")


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=5001, reload=True)
