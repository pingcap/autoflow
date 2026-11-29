"""Password policy for newly issued account credentials."""

PASSWORD_REQUIREMENT = (
    "Use a password of 16 to 1024 characters that is not all whitespace."
)


def valid_new_password(value: str) -> bool:
    return 16 <= len(value) <= 1024 and not value.isspace()
