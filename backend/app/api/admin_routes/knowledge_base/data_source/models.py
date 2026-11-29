from pydantic import BaseModel, field_validator, model_validator

from app.models import DataSourceType


class KBDataSource(BaseModel):
    """
    Represents a linked data source for a knowledge base.
    """

    id: int
    name: str
    data_source_type: DataSourceType
    config: dict | list


class KBDataSourceMutable(BaseModel):
    name: str

    @field_validator("name")
    def name_must_not_be_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Please provide a name for the data source")
        return v


class KBDataSourceCreate(KBDataSourceMutable):
    data_source_type: DataSourceType
    config: dict | list

    @model_validator(mode="after")
    def validate_web_source(self):
        from app.rag.datasource.web_single_page import WebSinglePageConfig
        from app.rag.datasource.web_sitemap import WebSitemapConfig

        if self.data_source_type == DataSourceType.WEB_SINGLE_PAGE:
            self.config = WebSinglePageConfig.model_validate(self.config).model_dump()
        elif self.data_source_type == DataSourceType.WEB_SITEMAP:
            self.config = WebSitemapConfig.model_validate(self.config).model_dump()
        return self


class KBDataSourceUpdate(KBDataSourceMutable):
    pass
