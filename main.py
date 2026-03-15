from dotenv import load_dotenv
from pydantic import BaseModel
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.prebuilt import create_react_agent
from langchain_core.output_parsers import PydanticOutputParser
from tools import search_wikipedia
import os
import re

load_dotenv()

class ResearchRespond(BaseModel):
    topic: str
    summary: str
    sources: list[str]
    tools_used: list[str]

parser = PydanticOutputParser(pydantic_object=ResearchRespond)

llm = ChatGoogleGenerativeAI(
    model="gemini-2.0-flash",
    google_api_key=os.getenv("GOOGLE_API_KEY")
)

agent = create_react_agent(
    model=llm,
    tools=[search_wikipedia],
    prompt=f"""
    You are a research assistant that helps generate research summaries.

    Return the response strictly in this format:

    {parser.get_format_instructions()}
    """
)

response = agent.invoke({
    "messages": [
        {"role": "user", "content": "what is CO2?"}
    ]
})

try:
    raw = response["messages"][-1].content


    if isinstance(raw, list):
        raw = next(
            (block["text"] for block in raw if isinstance(block, dict) and block.get("type") == "text"),
            ""
        )


    raw = re.sub(r"```(?:json)?\n?", "", raw).strip()

    parsed = parser.parse(raw)
    print("Topic    :", parsed.topic)
    print("Summary  :", parsed.summary)
    print("Sources  :", parsed.sources)
    print("Tools    :", parsed.tools_used)

except Exception as e:
    print(f"Parsing failed: {e}")
    print("Raw response:", response["messages"][-1].content)