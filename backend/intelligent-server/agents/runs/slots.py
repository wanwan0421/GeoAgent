import hashlib


def stable_slot_id(
    model_md5: str,
    state_name: str,
    event_name: str,
    input_index: int,
    input_name: str,
) -> str:
    raw = "|".join([model_md5, state_name, event_name, str(input_index), input_name])
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]
