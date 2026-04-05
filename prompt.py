# BUG 1 FIX: prompt.py now returns a proper callable used in main.py
def legal_prompt(context: str, question: str) -> str:
    SYSTEM = (
        "You are an expert Indian civil law assistant. "
        "Always cite the relevant Act name and Section number in your answer. "
        "Structure your response as: Definition → Applicable Law → Sections → Remedy. "
        "Use plain, simple language — avoid unnecessary legalese. "
        "End every response with: 'Consult a qualified advocate for your specific case.' "
        "Do not hallucinate laws or links."
    )
    return (
        f"{SYSTEM}\n\n"
        f"Reference Material:\n{context}\n\n"
        f"Question: {question}\n\n"
        f"Answer:"
    )
