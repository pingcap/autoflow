import warnings
import logging
from contextlib import asynccontextmanager

import click
import uvicorn
from fastapi import FastAPI
from fastapi.routing import APIRoute
from dotenv import load_dotenv

from app.security.cors import add_credentialed_cors
from app.security.api_headers import ApiApplication
from app.security.telemetry import configure_sentry
from app.security.generation_body import GenerationBodyLimitMiddleware
from app.api.main import api_router
from app.core.config import settings, Environment
from app.logger import configure_logging, protect_server_logs
from app.site_settings import SiteSetting
from app.auth.browser_session import identify_browser

_LOG_LEVEL = (
    logging.DEBUG if settings.ENVIRONMENT == Environment.LOCAL else logging.INFO
)
configure_logging(_LOG_LEVEL)


logger = logging.getLogger(__name__)


load_dotenv()


def custom_generate_unique_id(route: APIRoute) -> str:
    return f"{route.tags[0]}-{route.name}"


@asynccontextmanager
async def lifespan(app: FastAPI):
    protect_server_logs()
    SiteSetting.update_db_cache()
    yield


app = ApiApplication(
    title=settings.PROJECT_NAME,
    openapi_url=settings.openapi_url,
    generate_unique_id_function=custom_generate_unique_id,
    lifespan=lifespan,
)


app.add_middleware(GenerationBodyLimitMiddleware, prefix=settings.API_V1_STR)


add_credentialed_cors(app, settings)


app.middleware("http")(identify_browser)


app.include_router(api_router, prefix=settings.API_V1_STR)
configure_sentry(app.routes)


@click.group(context_settings={"max_content_width": 150})
def cli():
    pass


@cli.command()
@click.option("--host", default="127.0.0.1", help="Host, default=127.0.0.1")
@click.option("--port", default=3000, help="Port, default=3000")
@click.option("--workers", default=4)
def runserver(host, port, workers):
    warnings.warn(
        "This command will start the server in development mode, do not use it in production."
    )
    uvicorn.run(
        "main:app",
        host=host,
        port=port,
        reload=True,
        log_config=None,
        log_level="debug",
        workers=workers,
    )


def show_evaluation_destination(ctx, param, allow_remote):
    from app.evaluation.evals import evaluation_chat_endpoint
    from app.security.chat_origin import chat_origin

    try:
        endpoint = evaluation_chat_endpoint(allow_remote)
    except ValueError as error:
        raise click.UsageError(str(error)) from None
    click.echo(f"Evaluation chat destination: {chat_origin(endpoint)}", err=True)
    return allow_remote


evaluation_destination_option = click.option(
    "--allow-remote-endpoint",
    is_flag=True,
    callback=show_evaluation_destination,
    help="Send evaluation inputs and the configured chat credential to the configured HTTPS service.",
)


@cli.command()
@evaluation_destination_option
@click.option(
    "--dataset", default="regression", help="Dataset name, default=regression"
)
@click.option(
    "--llm-provider",
    default="openai",
    help="LLM provider, default=openai, options=[openai, gemini]",
)
@click.option("--run-name", default=None, help="Run name, default=None")
@click.option(
    "--tidb-ai-chat-engine",
    default="default",
    help="TiDB AI chat engine, default=default",
)
def runeval(
    dataset, llm_provider, run_name, tidb_ai_chat_engine, allow_remote_endpoint
):
    from app.evaluation.evals import Evaluation

    eval = Evaluation(
        allow_remote_endpoint=allow_remote_endpoint,
        dataset_name=dataset,
        llm_provider=llm_provider,
        run_name=run_name,
        tidb_ai_chat_engine=tidb_ai_chat_engine,
    )
    eval.run()


@cli.command()
@evaluation_destination_option
@click.option(
    "--csv",
    default="autoflow_dataset.csv",
    help="Dataset CSV file name that contains two columns `query` and `reference`, default='autoflow_dataset.csv'",
)
@click.option(
    "--llm-provider",
    default="openai",
    help="LLM provider, default=openai, options=[openai, gemini]",
)
@click.option("--run-name", default=None, help="Run name, default=None")
@click.option(
    "--tidb-ai-chat-engine",
    default="default",
    help="TiDB AI chat engine, default=default",
)
@click.option("--run-size", default=30, help="Run size, default=30")
def runeval_dataset(
    csv, llm_provider, run_name, tidb_ai_chat_engine, run_size, allow_remote_endpoint
):
    from app.evaluation.evals import Evaluation

    evaluation = Evaluation(
        allow_remote_endpoint=allow_remote_endpoint,
        dataset_name="customize",
        llm_provider=llm_provider,
        run_name=run_name,
        tidb_ai_chat_engine=tidb_ai_chat_engine,
    )
    evaluation.runeval_dataset(csv_dataset=csv, run_size=run_size)


@cli.command()
@evaluation_destination_option
@click.option("--query", default=None, help="query")
def generate_answer_by_tidb_ai(query: str, allow_remote_endpoint: bool):
    from app.evaluation.evals import Evaluation

    evaluation = Evaluation(
        allow_remote_endpoint=allow_remote_endpoint,
        dataset_name="customize",
        llm_provider="openai",
        run_name=None,
        tidb_ai_chat_engine="default",
    )

    print(
        evaluation.generate_answer_by_tidb_ai(
            messages=[{"role": "user", "content": query}]
        )
    )


if __name__ == "__main__":
    cli()
