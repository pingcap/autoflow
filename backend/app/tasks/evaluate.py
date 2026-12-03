import logging
from uuid import uuid4

from llama_index.core.base.llms.types import ChatMessage

from app.celery import app as celery_app
from llama_index.llms.openai import OpenAI
from llama_index.embeddings.openai import OpenAIEmbedding
from ragas import EvaluationDataset, evaluate
from ragas.embeddings import LlamaIndexEmbeddingsWrapper
from ragas.llms import LlamaIndexLLMWrapper
from ragas.metrics import FactualCorrectness, SemanticSimilarity
from sqlalchemy.exc import InterfaceError, OperationalError
from sqlmodel import Session, select, update
from celery.utils.log import get_task_logger
from tenacity import Retrying, stop_after_attempt, wait_fixed

from app.core.config import settings, Environment
from app.core.db import engine
from app.models import (
    EvaluationTask,
    EvaluationStatus,
    EvaluationTaskItem,
)
from app.models.evaluation_task import EVALUATION_FAILURE
from dotenv import load_dotenv

from app.rag.chat.chat_flow import ChatFlow
from app.rag.chat.stream_protocol import ChatEvent
from app.rag.types import ChatEventType, ChatMessageSate

load_dotenv()

logger = get_task_logger(__name__)

if settings.ENVIRONMENT == Environment.LOCAL:
    logger.setLevel(logging.DEBUG)

    for handler in logger.handlers:
        handler.setLevel(logging.DEBUG)


@celery_app.task
def add_evaluation_task(evaluation_task_id: int):
    logger.info(
        f"[add_evaluation_task] Enter with evaluation task #{evaluation_task_id}"
    )

    with Session(engine, expire_on_commit=False) as session:
        evaluation_task = session.get(EvaluationTask, evaluation_task_id)
        if evaluation_task is None:
            logger.error(f"Evaluation task #{evaluation_task_id} is not found")
            return

        # get eval items
        eval_item_stmt = select(EvaluationTaskItem).where(
            EvaluationTaskItem.evaluation_task_id == evaluation_task_id,
            EvaluationTaskItem.status == EvaluationStatus.NOT_START,
        )
        eval_item_list = session.exec(eval_item_stmt).all()
        logger.info(f"[add_evaluation_task] get {len(eval_item_list)} evaluation items")
        for eval_item in eval_item_list:
            logger.debug(type(eval_item))
            logger.debug(
                f"[add_evaluation_task] deal with evaluation item #{eval_item.id}"
            )
            add_evaluation_task_item.delay(eval_item.id)


def active_claim(item_id: int, task_id: str):
    return (
        EvaluationTaskItem.id == item_id,
        EvaluationTaskItem.status == EvaluationStatus.EVALUATING,
        EvaluationTaskItem.worker_task_id == task_id,
    )


def claim_is_active(item_id: int, task_id: str) -> bool:
    with Session(engine) as session:
        return (
            session.exec(
                select(EvaluationTaskItem.id).where(*active_claim(item_id, task_id))
            ).first()
            is not None
        )


def write_claimed_item(item_id: int, task_id: str, **values) -> bool:
    with Session(engine) as session:
        result = session.exec(
            update(EvaluationTaskItem)
            .where(*active_claim(item_id, task_id))
            .values(**values)
        )
        session.commit()
        return result.rowcount == 1


@celery_app.task(
    bind=True, autoretry_for=(InterfaceError, OperationalError), retry_backoff=True
)
def add_evaluation_task_item(self, evaluation_task_item_id: int):
    task_id = self.request.id or str(uuid4())
    with Session(engine, expire_on_commit=False) as session:
        result = session.exec(
            update(EvaluationTaskItem)
            .where(
                EvaluationTaskItem.id == evaluation_task_item_id,
                EvaluationTaskItem.status == EvaluationStatus.NOT_START,
            )
            .values(status=EvaluationStatus.EVALUATING, worker_task_id=task_id)
        )
        session.commit()
        claimed = result.rowcount == 1
        item = (
            session.get(EvaluationTaskItem, evaluation_task_item_id)
            if claimed
            else None
        )

    if not claimed:
        if self.request.retries or (self.request.delivery_info or {}).get(
            "redelivered"
        ):
            # A lost delivery may already have spent provider quota. Surface the
            # interruption only for its own live claim; do not repeat the call.
            write_claimed_item(
                evaluation_task_item_id,
                task_id,
                status=EvaluationStatus.ERROR,
                error_msg=EVALUATION_FAILURE,
                worker_task_id=None,
            )
        return
    if item is None or item.status != EvaluationStatus.EVALUATING:
        return

    try:
        if not item.response:
            for attempt in Retrying(
                stop=stop_after_attempt(2), wait=wait_fixed(5), reraise=True
            ):
                if not claim_is_active(item.id, task_id):
                    return
                with attempt:
                    response, _ = generate_answer_by_autoflow(
                        [ChatMessage(role="assistant", content=item.query)],
                        item.chat_engine,
                    )
            if not response:
                raise ValueError("Autoflow response is empty")
            if not write_claimed_item(item.id, task_id, response=response):
                return
            item.response = response
        if not claim_is_active(item.id, task_id):
            return
        factual, similarity = evaluate_task(item)
    except (InterfaceError, OperationalError):
        raise
    except Exception:
        if write_claimed_item(
            item.id,
            task_id,
            status=EvaluationStatus.ERROR,
            error_msg=EVALUATION_FAILURE,
            worker_task_id=None,
        ):
            logger.error("Evaluation failed for item #%s", item.id)
        return

    if write_claimed_item(
        item.id,
        task_id,
        status=EvaluationStatus.DONE,
        error_msg=None,
        factual_correctness=factual,
        semantic_similarity=similarity,
        worker_task_id=None,
    ):
        logger.info("Completed evaluation item #%s", item.id)


def evaluate_task(evaluation_task_item: EvaluationTaskItem):
    ragas_list = [
        {
            "user_input": evaluation_task_item.query,
            "reference": evaluation_task_item.reference,
            "response": evaluation_task_item.response,
        }
    ]

    ragas_dataset = EvaluationDataset.from_list(ragas_list)

    evaluator_llm = LlamaIndexLLMWrapper(
        OpenAI(
            model="gpt-4o",
            api_key=settings.EVALUATION_OPENAI_API_KEY.get_secret_value()
            if settings.EVALUATION_OPENAI_API_KEY
            else None,
        )
    )
    evaluator_embeddings = LlamaIndexEmbeddingsWrapper(
        OpenAIEmbedding(
            model="text-embedding-3-large",
            api_key=settings.EVALUATION_OPENAI_API_KEY.get_secret_value()
            if settings.EVALUATION_OPENAI_API_KEY
            else None,
        )
    )

    factual_correctness = FactualCorrectness(llm=evaluator_llm)
    semantic_similarity = SemanticSimilarity(embeddings=evaluator_embeddings)

    eval_result = evaluate(
        dataset=ragas_dataset,
        metrics=[factual_correctness, semantic_similarity],
        raise_exceptions=True,
        show_progress=False,
    )
    result_list = eval_result.to_pandas().to_dict(orient="records")
    if len(result_list) != 1:
        raise ValueError("Expected one evaluation result")
    return (
        result_list[0][f"{factual_correctness.name}(mode={factual_correctness.mode})"],
        result_list[0][semantic_similarity.name],
    )


def generate_answer_by_autoflow(
    messages: list[ChatMessage], chat_engine: str
) -> (str, list):
    with Session(engine, expire_on_commit=False) as session:
        chat_svc = ChatFlow(
            db_session=session,
            user=None,
            browser_id="",
            origin="evaluation",
            trusted_evaluation=True,
            chat_messages=messages,
            engine_name=chat_engine,
        )

        sources, answer = [], ""
        for m in chat_svc.chat():
            if not isinstance(m, ChatEvent):
                continue
            if m.event_type == ChatEventType.MESSAGE_ANNOTATIONS_PART:
                if m.payload.state == ChatMessageSate.SOURCE_NODES:
                    sources = m.payload.context
            elif m.event_type == ChatEventType.TEXT_PART:
                answer += m.payload
            elif m.event_type == ChatEventType.ERROR_PART:
                raise Exception(m.payload)
            else:
                pass

    return answer, sources


def parse_langfuse_trace_id_from_url(trace_url: str) -> str:
    # Example trace_url: https://us.cloud.langfuse.com/trace/87e7eb2e-b789-4b23-af60-fbcf0fd517a1
    return trace_url.split("/")[-1]
