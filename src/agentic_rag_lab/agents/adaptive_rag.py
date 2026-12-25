from __future__ import annotations

from typing import Any, Literal, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from ..llm import MeteredLLM
from ..mcp_client import MCPToolClient
from ..models import AgentAnswer, Usage
from .baselines import _evidence_text, parse_answer


class QueryPlan(BaseModel):
    query: str = Field(description="One focused search query to start investigating the question")
    rationale: str = Field(description="Brief reason for choosing this first query")


class EvidenceAssessment(BaseModel):
    sufficient: bool = Field(description="Whether the evidence is enough to answer accurately and cite sources")
    missing_information: str = Field(default="", description="What essential fact or bridge is still missing")
    next_query: str = Field(default="", description="A focused follow-up search query when evidence is insufficient")


class Verification(BaseModel):
    supported: bool = Field(description="Whether every factual claim in the candidate answer is supported by evidence")
    issues: list[str] = Field(default_factory=list, description="Unsupported claims, citation problems, or omissions")
    corrected_answer: str = Field(default="", description="A concise corrected answer with exact title citations")


class AdaptiveState(TypedDict, total=False):
    question: str
    pending_query: str
    queries: list[str]
    retrieval_rounds: int
    evidence: list[dict[str, Any]]
    assessment: dict[str, Any]
    candidate_raw: str
    revisions: int
    verification: dict[str, Any]
    notes: list[str]


PLAN_SYSTEM = """You plan retrieval for a multi-hop fact question.
Choose one focused first search query. Prefer entity names and key relations from the question.
Do not answer the question and do not invent evidence. You must call the QueryPlan tool."""

GRADE_SYSTEM = """You are an evidence gatekeeper. Decide whether the retrieved evidence is sufficient to
answer the question accurately and cite all necessary sources. Multi-hop questions may require facts
from two different documents. If evidence is insufficient, identify the missing bridge and write one
focused follow-up search query. Do not rely on outside knowledge. You must call EvidenceAssessment."""

ANSWER_SYSTEM = """Answer the question using only the evidence below. Give only the exact short answer
on the first line, without explanation. For yes/no questions use exactly one lowercase word: yes or no.
On the next line write exactly: Sources: [Exact Title 1]; [Exact Title 2]. Cite every
document actually used. Never use outside knowledge."""

VERIFY_SYSTEM = """You are a strict citation verifier. Check the candidate answer against the evidence.
Confirm that the answer addresses the question and every factual claim is supported by the cited
documents. Treat missing support as unsupported. If incorrect, provide issues and a concise corrected
answer using only evidence. You must call Verification."""

REVISE_SYSTEM = """Revise the candidate answer using only the supplied evidence and fix every issue
listed by the verifier. Output only the exact short answer (for yes/no, exactly yes or no) and a Sources line in this exact form:
Sources: [Exact Title 1]; [Exact Title 2]"""


class AdaptiveRagAgent:
    """Plan → retrieve → grade evidence → retry/answer → verify/review state machine."""

    def __init__(
        self,
        llm: MeteredLLM,
        mcp: MCPToolClient,
        usage: Usage,
        *,
        top_k: int = 4,
        max_retrieval_rounds: int = 3,
        max_revisions: int = 1,
    ) -> None:
        self.llm = llm
        self.mcp = mcp
        self.usage = usage
        self.top_k = top_k
        self.max_retrieval_rounds = max_retrieval_rounds
        self.max_revisions = max_revisions
        self.steps: list[dict[str, Any]] = []
        self.retrieved_titles: list[str] = []
        self.first_round_titles: list[str] = []
        self.queries: list[str] = []
        self.notes: list[str] = []
        self.graph = self._compile()

    def _compile(self):
        graph = StateGraph(AdaptiveState)
        graph.add_node("plan", self._plan)
        graph.add_node("retrieve", self._retrieve)
        graph.add_node("grade", self._grade)
        graph.add_node("answer", self._answer)
        graph.add_node("verify", self._verify)
        graph.add_node("revise", self._revise)
        graph.add_edge(START, "plan")
        graph.add_edge("plan", "retrieve")
        graph.add_edge("retrieve", "grade")
        graph.add_conditional_edges(
            "grade",
            self._after_grade,
            {"retrieve": "retrieve", "answer": "answer"},
        )
        graph.add_edge("answer", "verify")
        graph.add_conditional_edges(
            "verify",
            self._after_verify,
            {"revise": "revise", "finish": END},
        )
        graph.add_edge("revise", "verify")
        return graph.compile()

    def _after_grade(self, state: AdaptiveState) -> Literal["retrieve", "answer"]:
        assessment = state.get("assessment", {})
        if assessment.get("sufficient"):
            return "answer"
        if state.get("retrieval_rounds", 0) >= self.max_retrieval_rounds:
            return "answer"
        return "retrieve"

    def _after_verify(self, state: AdaptiveState) -> Literal["revise", "finish"]:
        verification = state.get("verification", {})
        if verification.get("supported"):
            return "finish"
        if state.get("revisions", 0) >= self.max_revisions:
            self.notes.append("verification_not_fully_supported")
            return "finish"
        return "revise"

    async def _plan(self, state: AdaptiveState) -> dict[str, Any]:
        plan, reply = await self.llm.invoke_structured(
            [SystemMessage(content=PLAN_SYSTEM), HumanMessage(content=f"Question: {state['question']}")],
            QueryPlan,
        )
        self.steps.append(
            {
                "type": "llm",
                "node": "plan",
                "latency_ms": round(reply.elapsed_ms, 2),
                "query": plan.query,
                "rationale": plan.rationale,
            }
        )
        return {"pending_query": plan.query.strip(), "queries": [], "retrieval_rounds": 0, "evidence": [], "revisions": 0, "notes": []}

    async def _retrieve(self, state: AdaptiveState) -> dict[str, Any]:
        query = state.get("pending_query", "").strip() or state["question"]
        payload, elapsed_ms = await self.mcp.call_tool(
            "search_corpus", {"query": query, "top_k": self.top_k}
        )
        self.usage.add_tool(elapsed_ms)
        hits = list(payload.get("hits", []))
        titles = [str(hit.get("title", "")) for hit in hits]
        if not self.first_round_titles and titles:
            self.first_round_titles = list(titles)
        self.queries.append(query)
        for title in titles:
            if title and title not in self.retrieved_titles:
                self.retrieved_titles.append(title)
        evidence = list(state.get("evidence", []))
        seen = {item["doc_id"] for item in evidence}
        for hit in hits:
            if hit["doc_id"] not in seen:
                evidence.append(hit)
                seen.add(hit["doc_id"])
        round_number = state.get("retrieval_rounds", 0) + 1
        self.steps.append(
            {
                "type": "tool",
                "node": "retrieve",
                "name": "search_corpus",
                "round": round_number,
                "query": query,
                "latency_ms": round(elapsed_ms, 2),
                "titles": titles,
            }
        )
        return {"evidence": evidence, "retrieval_rounds": round_number, "queries": self.queries}

    async def _grade(self, state: AdaptiveState) -> dict[str, Any]:
        prompt = f"Question: {state['question']}\n\nRetrieved evidence:\n{_evidence_text(state.get('evidence', []))}"
        assessment, reply = await self.llm.invoke_structured(
            [SystemMessage(content=GRADE_SYSTEM), HumanMessage(content=prompt)], EvidenceAssessment
        )
        rounds = state.get("retrieval_rounds", 0)
        next_query = assessment.next_query.strip()
        if not assessment.sufficient and rounds >= self.max_retrieval_rounds:
            self.notes.append("max_retrieval_rounds_reached")
        if not assessment.sufficient and not next_query:
            missing = assessment.missing_information.strip() or "additional supporting facts"
            next_query = f"{state['question']} {missing}"
        self.steps.append(
            {
                "type": "llm",
                "node": "grade",
                "round": rounds,
                "latency_ms": round(reply.elapsed_ms, 2),
                "sufficient": assessment.sufficient,
                "missing_information": assessment.missing_information,
                "next_query": assessment.next_query,
            }
        )
        return {"assessment": assessment.model_dump(), "pending_query": next_query}

    async def _answer(self, state: AdaptiveState) -> dict[str, Any]:
        prompt = f"Question: {state['question']}\n\nEvidence:\n{_evidence_text(state.get('evidence', []))}"
        reply = await self.llm.invoke([SystemMessage(content=ANSWER_SYSTEM), HumanMessage(content=prompt)])
        self.steps.append(
            {
                "type": "llm",
                "node": "answer",
                "latency_ms": round(reply.elapsed_ms, 2),
            }
        )
        return {"candidate_raw": reply.content}

    async def _verify(self, state: AdaptiveState) -> dict[str, Any]:
        prompt = (
            f"Question: {state['question']}\n\nCandidate answer:\n{state.get('candidate_raw', '')}"
            f"\n\nEvidence:\n{_evidence_text(state.get('evidence', []))}"
        )
        verification, reply = await self.llm.invoke_structured(
            [SystemMessage(content=VERIFY_SYSTEM), HumanMessage(content=prompt)], Verification
        )
        self.steps.append(
            {
                "type": "llm",
                "node": "verify",
                "revision": state.get("revisions", 0),
                "latency_ms": round(reply.elapsed_ms, 2),
                "supported": verification.supported,
                "issues": verification.issues,
            }
        )
        return {"verification": verification.model_dump()}

    async def _revise(self, state: AdaptiveState) -> dict[str, Any]:
        verification = state.get("verification", {})
        prompt = (
            f"Question: {state['question']}\n\nCandidate answer:\n{state.get('candidate_raw', '')}"
            f"\n\nVerifier issues: {verification.get('issues', [])}"
            f"\n\nEvidence:\n{_evidence_text(state.get('evidence', []))}"
        )
        reply = await self.llm.invoke([SystemMessage(content=REVISE_SYSTEM), HumanMessage(content=prompt)])
        revisions = state.get("revisions", 0) + 1
        self.steps.append(
            {
                "type": "llm",
                "node": "revise",
                "revision": revisions,
                "latency_ms": round(reply.elapsed_ms, 2),
            }
        )
        return {"candidate_raw": reply.content, "revisions": revisions}

    async def answer(self, question: str, known_titles: set[str]) -> AgentAnswer:
        final_state = await self.graph.ainvoke({"question": question}, config={"recursion_limit": 20})
        raw = str(final_state.get("candidate_raw", ""))
        answer, citations = parse_answer(raw, known_titles)
        return AgentAnswer(
            method="adaptive_rag",
            answer=answer,
            citations=citations,
            usage=self.usage,
            retrieved_titles=self.retrieved_titles,
            first_round_titles=self.first_round_titles,
            queries=self.queries,
            steps=self.steps,
            notes=self.notes,
        )
