import json
import logging
from tempfile import SpooledTemporaryFile
from typing import List, Optional, Type

from llama_index.core import VectorStoreIndex
from llama_index.core.embeddings.utils import EmbedType
from llama_index.core.llms.llm import LLM
from llama_index.core.node_parser import SentenceSplitter
from llama_index.core.schema import TransformComponent
from llama_index.core.utils import iter_batch

from sqlmodel import SQLModel, Session, select, update
from app.models.knowledge_base import (
    ChunkSplitter,
    ChunkingMode,
    KnowledgeBase,
    SentenceSplitterOptions,
    GeneralChunkingConfig,
    ChunkSplitterConfig,
    MarkdownNodeParserOptions,
    AdvancedChunkingConfig,
)
from app.rag.knowledge_base.index_store import (
    get_kb_tidb_vector_store,
    get_kb_tidb_graph_store,
)
from app.rag.indices.knowledge_graph import KnowledgeGraphIndex
from app.models import Document, DocIndexTaskStatus
from app.repositories import knowledge_base_repo
from app.repositories.chunk import ChunkRepo
from app.repositories.graph import get_kb_graph_repo
from app.rag.node_parser.file.markdown import MarkdownNodeParser
from app.types import MimeTypes
from app.rag.llms.dspy import get_dspy_lm_by_llama_llm

logger = logging.getLogger(__name__)


class IndexService:
    """
    Service class for building RAG indexes (vector index and knowledge graph index).
    """

    def __init__(
        self,
        llm: LLM,
        embed_model: Optional[EmbedType] = None,
        knowledge_base: Optional[KnowledgeBase] = None,
    ):
        self._llm = llm
        self._dspy_lm = get_dspy_lm_by_llama_llm(llm)
        self._embed_model = embed_model
        self._knowledge_base = knowledge_base

    # TODO: move to ./indices/vector_search
    def build_vector_index_for_document(
        self, session: Session, db_document: Document, attempt: str
    ) -> bool:
        """Prepare replacement chunks and publish them if this attempt still owns the document."""
        # Keep provider calls outside the write transaction. Large documents spill
        # to a private temporary file, which is closed on success or failure.
        kb = self._knowledge_base
        with SpooledTemporaryFile(
            max_size=4 * 1024 * 1024, mode="w+t", encoding="utf-8"
        ) as staged:
            vector_store = get_kb_tidb_vector_store(session, kb, staged_rows=staged)
            vector_index = VectorStoreIndex.from_vector_store(
                vector_store,
                embed_model=self._embed_model,
                transformations=self._get_transformations(db_document),
            )
            vector_index.insert(
                db_document.to_llama_document(), source_uri=db_document.source_uri
            )
            staged.seek(0)

            knowledge_base_repo.lock_active_ids(session, [kb.id])
            # A force-retry can take ownership while this worker is embedding.
            # Publish the chunks and the completion record in one transaction.
            claimed = session.exec(
                update(Document)
                .where(
                    Document.id == db_document.id,
                    Document.knowledge_base_id == kb.id,
                    Document.index_status == DocIndexTaskStatus.RUNNING,
                    Document.index_result == attempt,
                )
                .values(index_status=DocIndexTaskStatus.COMPLETED, index_result=None)
            )
            if claimed.rowcount != 1:
                return False

            graph = get_kb_graph_repo(kb)
            chunk = graph.chunk_model
            # Graph writers take the same chunk locks before creating relationships.
            old_ids = session.exec(
                select(chunk.id)
                .where(chunk.document_id == db_document.id)
                .with_for_update()
            ).all()
            if old_ids:
                graph.delete_document_relationships(session, db_document.id)
                ChunkRepo(chunk).delete_by_document(session, db_document.id)

            for batch in iter_batch(map(json.loads, staged), 128):
                if any(str(row["document_id"]) != str(db_document.id) for row in batch):
                    raise ValueError("Chunk belongs to a different document")
                session.bulk_insert_mappings(chunk, batch)
            session.commit()
            return True

    def _get_transformations(
        self, db_document: Type[Document]
    ) -> List[TransformComponent]:
        transformations = []

        chunking_config_dict = self._knowledge_base.chunking_config
        mode = (
            chunking_config_dict["mode"]
            if "mode" in chunking_config_dict
            else ChunkingMode.GENERAL
        )

        if mode == ChunkingMode.ADVANCED:
            chunking_config = AdvancedChunkingConfig.model_validate(
                chunking_config_dict
            )
            rules = chunking_config.rules
        else:
            chunking_config = GeneralChunkingConfig.model_validate(chunking_config_dict)
            rules = {
                MimeTypes.PLAIN_TXT: ChunkSplitterConfig(
                    splitter=ChunkSplitter.SENTENCE_SPLITTER,
                    splitter_options=SentenceSplitterOptions(
                        chunk_size=chunking_config.chunk_size,
                        chunk_overlap=chunking_config.chunk_overlap,
                        paragraph_separator=chunking_config.paragraph_separator,
                    ),
                ),
                MimeTypes.MARKDOWN: ChunkSplitterConfig(
                    splitter=ChunkSplitter.MARKDOWN_NODE_PARSER,
                    splitter_options=MarkdownNodeParserOptions(
                        chunk_size=chunking_config.chunk_size,
                    ),
                ),
            }

        # Chunking
        mime_type = db_document.mime_type
        if mime_type not in rules:
            raise RuntimeError(
                f"Can not chunking for the document in {db_document.mime_type} format"
            )

        rule = rules[mime_type]
        match rule.splitter:
            case ChunkSplitter.MARKDOWN_NODE_PARSER:
                options = MarkdownNodeParserOptions.model_validate(
                    rule.splitter_options
                )
                transformations.append(MarkdownNodeParser(**options.model_dump()))
            case ChunkSplitter.SENTENCE_SPLITTER:
                options = SentenceSplitterOptions.model_validate(rule.splitter_options)
                transformations.append(SentenceSplitter(**options.model_dump()))
            case _:
                raise ValueError(f"Unsupported chunking splitter type: {rule.splitter}")

        return transformations

    # TODO: move to ./indices/knowledge_graph
    def build_kg_index_for_chunk(self, session: Session, db_chunk: Type[SQLModel]):
        """Build knowledge graph index from chunk.

        Build knowledge graph index will do the following:
        1. load TextNode from `chunks` table.
        2. extract entities and relations from TextNode.
        3. insert entities and relations into `entities` and `relations` table.
        """

        graph_store = get_kb_tidb_graph_store(session, self._knowledge_base)
        graph_index: KnowledgeGraphIndex = KnowledgeGraphIndex.from_existing(
            dspy_lm=self._dspy_lm,
            kg_store=graph_store,
        )

        node = db_chunk.to_llama_text_node()
        logger.info(f"Start building knowledge graph index for chunk #{db_chunk.id}.")
        graph_index.insert_nodes([node])
        logger.info(f"Finish building knowledge graph index for chunk #{db_chunk.id}.")
        graph_store.close_session()

        return
