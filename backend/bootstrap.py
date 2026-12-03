import asyncio
import sys
from sqlmodel import select, func
from sqlmodel.ext.asyncio.session import AsyncSession
from colorama import Fore, Style
import click

from app.auth.passwords import PASSWORD_REQUIREMENT, valid_new_password
from app.core.db import get_db_async_session_context
from app.models import User, ChatEngine


def admin_password(value: str | None) -> str:
    if value is None:
        if not sys.stdin.isatty():
            raise click.ClickException(
                "Provide an administrator password with --password-stdin."
            )
        value = click.prompt(
            "Administrator password", hide_input=True, confirmation_prompt=True
        )
    if not valid_new_password(value):
        raise click.ClickException(PASSWORD_REQUIREMENT)
    return value


async def ensure_admin_user(
    session: AsyncSession, email: str | None = None, password: str | None = None
) -> bool:
    result = await session.exec(select(User).where(User.is_superuser == True))
    user = result.first()
    if not user:
        from app.auth.users import create_user

        admin_email = email or "admin@example.com"
        await create_user(
            session,
            email=admin_email,
            password=admin_password(password),
            is_active=True,
            is_verified=True,
            is_superuser=True,
        )
        click.echo("Admin user created.")
        return True
    click.echo("Admin user already exists, skipping...")
    return False


async def reset_admin_password(
    session: AsyncSession, new_password: str | None = None, *, email: str | None = None
) -> None:
    from app.auth.users import update_user_password

    # Read the password before taking a database lock at an interactive prompt.
    password = admin_password(new_password)
    query = select(User.id).where(User.is_superuser.is_(True))
    if email is not None:
        query = query.where(func.lower(User.email) == email.strip().lower())
    ids = (await session.exec(query.order_by(User.id).limit(2).with_for_update())).all()
    if not ids:
        raise click.ClickException(
            "No administrator matches the password reset target."
        )
    if len(ids) != 1:
        raise click.ClickException(
            "Multiple administrators match. Specify a unique --email."
        )
    await update_user_password(session, user_id=ids[0], new_password=password)
    click.echo("Admin user password reset.")


async def ensure_default_chat_engine(session: AsyncSession) -> None:
    result = await session.scalar(func.count(ChatEngine.id))
    if result == 0:
        from app.rag.chat.config import ChatEngineConfig

        chat_engine = ChatEngine(
            name="default",
            engine_options=ChatEngineConfig().model_dump(),
            is_default=True,
        )
        session.add(chat_engine)
        await session.commit()
        print("Default chat engine created.")
    else:
        print(Fore.YELLOW + "Default chat engine already exists, skipping...")


async def bootstrap(
    email: str | None = None, password: str | None = None, reset_password: bool = False
) -> None:
    async with get_db_async_session_context() as session:
        if reset_password:
            await reset_admin_password(session, password, email=email)
        else:
            await ensure_admin_user(session, email, password)
        await ensure_default_chat_engine(session)


@click.command()
@click.option(
    "--email", default=None, help="Administrator email for creation or password reset."
)
@click.option(
    "--password",
    default=None,
    help="Admin password. Prefer the terminal prompt or --password-stdin.",
)
@click.option(
    "--password-stdin", is_flag=True, help="Read one password line from standard input."
)
@click.option("--reset-password", "-r", is_flag=True, help="Reset admin user password.")
def main(
    email: str | None, password: str | None, password_stdin: bool, reset_password: bool
):
    """Bootstrap the application with optional admin credentials."""
    if password_stdin:
        if password is not None:
            raise click.UsageError("Choose one password input method.")
        password = click.get_text_stream("stdin").readline().rstrip("\r\n")
        if not password:
            raise click.UsageError("Expected a password on standard input.")
    print(Fore.GREEN + "Bootstrapping the application..." + Style.RESET_ALL)
    asyncio.run(bootstrap(email, password, reset_password))
    print(Fore.GREEN + "Bootstrapping completed." + Style.RESET_ALL)


if __name__ == "__main__":
    main()
