import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI


load_dotenv(Path(__file__).resolve().parents[2] / ".env")
AIHUBMIX_API_KEY = os.getenv("AIHUBMIX_API_KEY")
AIHUBMIX_BASE_URL = os.getenv("AIHUBMIX_BASE_URL")
AIHUBMIX_REQUEST_TIMEOUT = float(os.getenv("AIHUBMIX_REQUEST_TIMEOUT", "60"))

contract_model = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=1.0,
    max_retries=0,
    streaming=True,
    stream_usage=True,
    openai_api_key=AIHUBMIX_API_KEY,
    openai_api_base=AIHUBMIX_BASE_URL,
    request_timeout=AIHUBMIX_REQUEST_TIMEOUT,
)

repair_model = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0,
    max_retries=0,
    streaming=False,
    stream_usage=True,
    openai_api_key=AIHUBMIX_API_KEY,
    openai_api_base=AIHUBMIX_BASE_URL,
    request_timeout=AIHUBMIX_REQUEST_TIMEOUT,
)
