from typing import Optional


def namespace_suffix(namespace: Optional[str], longest_table: str) -> str:
    """Keep generated TiDB table identifiers within the 64-character limit."""
    if namespace is None or namespace == "":
        return ""
    max_length = 64 - len(longest_table) - 1
    if not isinstance(namespace, str) or len(namespace) > max_length or not all(
        char.isalnum() or char in "_-" for char in namespace
    ):
        raise ValueError(f"Store namespace must be 1 to {max_length} letters, digits, underscores or hyphens")
    return f"_{namespace}"
