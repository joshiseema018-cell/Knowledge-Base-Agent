from app.config import TOP_K, MIN_SIMILARITY
from app.llm import understand_question, generate_answer, AgentError
from app.embeddings import embed_texts
from app.vector_store import initialize_database, search_similar, count_chunks

NO_ANSWER = "I don't know based on the documents."

def ask_agent(question):
    question = question.strip()
    if not question:
        raise AgentError("Please enter a question.")
    try:
        initialize_database()
        if count_chunks() == 0:
            raise AgentError(
                "The knowledge base is empty. Add .txt, .md or text-based .pdf "
                "documents to the knowledge_base folder, then run the ingest command."
            )
        in_scope, search_query = understand_question(question)
        if not in_scope:
            return {
                "answer": "I can't help with that.",
                "sources": [],
            }
        query_vector = embed_texts([search_query])[0]
        matches = search_similar(query_vector, limit=TOP_K)
        relevant = [item for item in matches if item["score"] >= MIN_SIMILARITY]
        if not relevant:
            return {"answer": NO_ANSWER, "sources": []}
        answer = generate_answer(question, relevant)
        if NO_ANSWER.lower() in answer.lower():
            return {"answer": NO_ANSWER, "sources": []}
        sources = sorted({item["source"] for item in relevant})
        return {"answer": answer, "sources": sources}
    except AgentError:
        raise
    except Exception as exc:
        raise AgentError(f"Something went wrong while answering your question: {exc}")
