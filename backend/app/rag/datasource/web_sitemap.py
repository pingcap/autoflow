import time
from typing import Generator
from pydantic import BaseModel, Field, field_validator

from app.core.config import settings
from app.models import Document
from app.rag.datasource.base import BaseDataSource
from app.rag.datasource.web_base import SOURCE_TIMEOUT_SECONDS, load_web_documents
from app.security.crawl_http import (
    checked_url,
    checked_source_url,
    private_source_origins,
    origin,
    CrawlRejected,
)
from app.security.crawler import crawl


class WebSitemapConfig(BaseModel):
    url: str = Field(min_length=1, max_length=512)

    @field_validator("url")
    @classmethod
    def validate_url(cls, value):
        return checked_source_url(value, settings.CRAWLER_ALLOWED_PRIVATE_ORIGINS)


def extract_urls_from_sitemap(sitemap_url: str) -> list[str]:
    return crawl(
        sitemap_url,
        kind="sitemap",
        private_origins=settings.CRAWLER_ALLOWED_PRIVATE_ORIGINS,
    )


class WebSitemapDataSource(BaseDataSource):
    def validate_config(self):
        self.config = WebSitemapConfig.model_validate(self.config).model_dump()

    def load_documents(self) -> Generator[Document, None, None]:
        deadline = time.monotonic() + SOURCE_TIMEOUT_SECONDS
        source_url = self.config["url"]
        approved = private_source_origins(
            source_url, settings.CRAWLER_ALLOWED_PRIVATE_ORIGINS
        )
        urls = extract_urls_from_sitemap(source_url)
        if approved and any(origin(checked_url(url)) not in approved for url in urls):
            raise CrawlRejected(
                "A private sitemap must reference documents at its own origin"
            )
        yield from load_web_documents(
            self.knowledge_base_id,
            self.data_source_id,
            urls,
            approved,
            deadline=deadline,
        )
