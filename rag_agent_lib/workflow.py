from typing import Annotated, Sequence, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.output_parsers import PydanticOutputParser
from langchain_google_genai import GoogleGenerativeAI
from langgraph.graph import END, START, StateGraph, add_messages
from pydantic import BaseModel

from rag_agent_lib.validation import validate_generated_code


class DiffuserCodeOutput(BaseModel):
    description: str
    code: str
    explanation: str


class AgentState(TypedDict):
    error: str
    messages: Annotated[Sequence[BaseMessage], add_messages]
    output: str
    description: str
    explanation: str
    iterations: int


def build_system_message(context: str, parser: PydanticOutputParser) -> SystemMessage:
    return SystemMessage(
        content=f"""<instructions>
You are an expert coding assistant specializing in the Hugging Face `diffusers` library.
Your task is to answer the user's question by generating a complete, executable Python script.

Use only the relevant documentation excerpts below. If the excerpts are insufficient, make a conservative implementation and explain the assumption.

Relevant `diffusers` documentation:
-------
{context}
-------

You must respond in JSON with the following fields:
{parser.get_format_instructions()}

Strictly follow this structure:
1. `description`: A one-line summary of what the script does.
2. `code`: A full working Python script with no markdown formatting.
3. `explanation`: A short paragraph explaining key parameters and decisions.
</instructions>"""
    )


def build_agent(
    llm: GoogleGenerativeAI,
    parser: PydanticOutputParser,
    code_check_mode: str,
    code_timeout: int,
    max_iterations: int,
    reflect_on_error: bool,
):
    def generate(state: AgentState) -> AgentState:
        print("Generating code solution")

        messages = list(state["messages"])
        iterations = state["iterations"]

        if state["error"] == "yes":
            messages.append(HumanMessage(content="Try again. Fix the code and follow the structure."))

        response_text = llm.invoke(messages)
        parsed = parser.parse(response_text)

        messages.append(AIMessage(content=response_text))
        iterations += 1

        return {
            "output": parsed.code,
            "description": parsed.description,
            "explanation": parsed.explanation,
            "iterations": iterations,
            "messages": messages,
            "error": "",
        }

    def code_check(state: AgentState) -> AgentState:
        print(f"Checking generated code with mode: {code_check_mode}")

        messages = list(state["messages"])
        success, result = validate_generated_code(
            state["output"],
            mode=code_check_mode,
            timeout_seconds=code_timeout,
        )

        if not success:
            print("Code validation failed:", result)
            messages.append(HumanMessage(content=f"Your solution failed validation:\n{result}"))
            return {
                "output": state["output"],
                "description": state["description"],
                "explanation": state["explanation"],
                "messages": messages,
                "iterations": state["iterations"],
                "error": "yes",
            }

        print("Code validation passed")
        return {
            "output": state["output"],
            "description": state["description"],
            "explanation": state["explanation"],
            "messages": messages,
            "iterations": state["iterations"],
            "error": "no",
        }

    def reflect(state: AgentState) -> AgentState:
        print("Reflecting on the error")

        messages = list(state["messages"])
        messages.append(HumanMessage(content="Reflect on the validation error and explain how to fix it."))
        reflection = llm.invoke(messages)
        messages.append(AIMessage(content=reflection))

        return {
            "output": state["output"],
            "description": state["description"],
            "explanation": state["explanation"],
            "messages": messages,
            "iterations": state["iterations"],
            "error": state["error"],
        }

    def should_continue(state: AgentState) -> str:
        if state["error"] == "no" or state["iterations"] >= max_iterations:
            print("Decision: Finish")
            return "end"

        print("Decision: Retry solution")
        return "reflect" if reflect_on_error else "generate"

    workflow = StateGraph(AgentState)
    workflow.add_node("generate", generate)
    workflow.add_node("check_code", code_check)
    workflow.add_node("reflect", reflect)
    workflow.add_edge(START, "generate")
    workflow.add_edge("generate", "check_code")
    workflow.add_conditional_edges(
        "check_code",
        should_continue,
        {"end": END, "reflect": "reflect", "generate": "generate"},
    )
    workflow.add_edge("reflect", "generate")

    return workflow.compile()
