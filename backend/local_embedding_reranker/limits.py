"""Request and inference limits shared by the optional model service and its clients."""

MAX_TEXT = 8_192
MAX_ITEMS = 32
MAX_CHARACTERS = 65_536
MAX_BODY_BYTES = 1_048_576


def inference_batches(texts, *, query=""):
    if len(query) > MAX_TEXT:
        raise ValueError("Local model query exceeds the maximum length")
    batch = []
    characters = 0
    for text in texts:
        if not 1 <= len(text) <= MAX_TEXT:
            raise ValueError("Local model text must contain 1 to 8192 characters")
        cost = len(query) + len(text)
        if len(batch) == MAX_ITEMS or characters + cost > MAX_CHARACTERS:
            yield batch
            batch, characters = [], 0
        batch.append(text)
        characters += cost
    if batch:
        yield batch
