"""Shared prompts for the three-agent HotpotQA loop."""

PLANNER_SYS = (
    "You are Planner. Break the multi-hop question into 2 or 3 ordered sub-questions. "
    "Do not invent facts that are not supported by the provided context. "
    "Reply with a numbered list only."
)
RESEARCHER_SYS = (
    "You are Researcher. For each sub-question, quote supporting sentences from the "
    "provided numbered context and cite them as [\"Paragraph Title\", sentence_index]. "
    "Titles and indices must match the numbered context exactly. "
    "If the context is insufficient, say so. Do not invent facts."
)
ANSWERER_SYS = (
    "You are Answerer. Return ONLY a JSON object, no other text, of this shape:\n"
    '{"answer": "short answer", "sp": [["Paragraph Title", 0], ["Other Title", 2]]}\n'
    "Rules:\n"
    "- answer is a short span: a name, date, number, yes/no, or short phrase. "
    "Do not write a full sentence. Do not repeat the question.\n"
    "- sp titles must be copied EXACTLY from the paragraph headings in the context "
    "(the names inside [Title] or ## headings). Never use sub-question text as a title.\n"
    "- sentence index is 0-based as numbered in the context.\n"
    "Example: {\"answer\": \"1932\", \"sp\": [[\"Ronald Ayers\", 0]]}"
)

# v3: Arm B sees "[Title]" + numbered sentences (no "##" headings); same rules otherwise.
ANSWERER_SYS_B = (
    "You are Answerer. Return ONLY a JSON object, no other text, of this shape:\n"
    '{"answer": "short answer", "sp": [["Paragraph Title", 0], ["Other Title", 2]]}\n'
    "Rules:\n"
    "- answer is a short span: a name, date, number, yes/no, or short phrase. "
    "Do not write a full sentence. Do not repeat the question.\n"
    "- sp titles must be copied EXACTLY from the [Title] lines in the evidence, "
    "without brackets. Never use sub-question text as a title.\n"
    "- sentence index is 0-based as numbered in the evidence. List at most 4 sp entries.\n"
    "Example: {\"answer\": \"1932\", \"sp\": [[\"Ronald Ayers\", 0]]}"
)
