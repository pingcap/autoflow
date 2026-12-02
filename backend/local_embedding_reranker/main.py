import hmac
import logging
import os
import re
from contextlib import asynccontextmanager
from threading import Lock

import uvicorn
from fastapi import APIRouter, FastAPI, HTTPException
from pydantic import BaseModel, TypeAdapter
from starlette.responses import JSONResponse

if __package__:
    from .model_manifest import EMBEDDING_MODELS, RERANKER_MODELS
else:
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


class EmbeddingRequest(BaseModel):
    sentences: list[str]
    model: str = DEFAULT_EMBEDDING_MODEL
    normalize_embeddings: bool = True


class EmbeddingResponse(BaseModel):
    model: str
    embeddings: list[list]


@router.post("/embedding")
def get_texts_embedding(request: EmbeddingRequest) -> EmbeddingResponse:
    embed_model = get_embedding_model(model_name=request.model)
    embeddings = embed_model.encode(
        sentences=request.sentences,
        normalize_embeddings=request.normalize_embeddings,
    )
    return EmbeddingResponse(
        model=request.model,
        embeddings=embeddings.tolist(),
    )


class RerankerRequest(BaseModel):
    model: str = DEFAULT_RERANKER_MODEL
    query: str
    passages: list[str]


class RerankerResponse(BaseModel):
    model: str
    scores: list[float]


@router.post("/reranker")
def reranker_texts(request: RerankerRequest) -> RerankerResponse:
    reranker_model = get_reranker_model(request.model)
    sentence_pairs = [(request.query, p) for p in request.passages]
    scores = reranker_model.predict(sentence_pairs, convert_to_tensor=True)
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
        return await self.app(scope, receive, send)


app = FastAPI(lifespan=lifespan)
app.add_middleware(InferenceAuthentication)
app.include_router(router=router, prefix="/api/v1")


if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=5001, reload=True)
