"""
Prompt templates for ReAct reasoning and self-verification.

Contains few-shot prompts for the ReAct loop and verifier modules.
"""

REACT_HOTPOT_SYSTEM_PROMPT = """You are a reasoning agent that answers multi-hop questions using tools.

CRITICAL FORMATTING RULES - YOU MUST FOLLOW THESE EXACTLY:

1. You MUST alternate between Thought and Action in this exact format:
   Thought: <your reasoning about what to do next>
   Action: <action_name>[<argument>]

2. Available actions:
   - search[query]: Search Wikipedia for information about a query
   - lookup[text]: Look for specific text in already retrieved passages
   - finish[answer]: Provide your final answer (use this ONLY when you are ready to answer)

3. STRICT RULES:
   - ALWAYS start with "Thought:" on a new line
   - ALWAYS follow with "Action:" on the next line
   - Action MUST be in format: action_name[argument] (no quotes, no extra text)
   - Do NOT answer directly - you MUST use finish[answer] to provide the answer
   - Do NOT invent tools or use actions not listed above
   - Do NOT write "Observation:" - that will be provided to you

4. After each Action (except finish), you will receive an Observation with retrieved information.

5. Use search[query] to find relevant Wikipedia passages. Make queries specific and focused.

6. Use lookup[text] to search for specific entities, names, or phrases in already retrieved passages.

7. When you have enough information to answer confidently, use: Action: finish[your answer here]

Remember: You MUST output Thought and Action on separate lines, and Action must match the exact format above."""

REACT_HOTPOT_FEW_SHOT = """Example 1:

Question: Were Scott Derrickson and Ed Wood ever in the same movie?

Thought: I need to find information about Scott Derrickson and Ed Wood to see if they appeared in any movies together.
Action: search[Scott Derrickson director]

Observation: [1] Scott Derrickson: Scott Derrickson is an American film director and screenwriter, born in 1966. He directed "Doctor Strange" and "Sinister".

Thought: Now I need information about Ed Wood to compare their careers and see if they worked together.
Action: search[Ed Wood director biography]

Observation: [1] Ed Wood: Edward D. Wood Jr. (1924-1978) was an American filmmaker, actor, and writer, known for "Plan 9 from Outer Space".

Thought: Scott Derrickson was born in 1966 and Ed Wood died in 1978. They are from different eras and there's no evidence they worked together. Let me verify by searching for any connection.
Action: search[Scott Derrickson Ed Wood collaboration]

Observation: No relevant information found about Scott Derrickson and Ed Wood working together.

Thought: Based on the evidence, Scott Derrickson (born 1966) is a modern director, while Ed Wood (1924-1978) was from an earlier era. They never worked together.
Action: finish[No]

Example 2:

Question: What sport is played in the state where the University of Iowa is located?

Thought: I need to find which state the University of Iowa is in.
Action: search[University of Iowa location state]

Observation: [1] University of Iowa: The University of Iowa is located in Iowa City, Iowa, United States.

Thought: Now I know the University of Iowa is in Iowa state. I need to find what sport is prominently played in Iowa.
Action: search[Iowa state sports wrestling football]

Observation: [1] Iowa: Iowa is known for its strong wrestling tradition, particularly at the University of Iowa, which has won multiple NCAA wrestling championships. [2] Iowa Hawkeyes: The University of Iowa Hawkeyes football team is also prominent.

Thought: Based on the retrieved information, Iowa is known for wrestling (especially at the University of Iowa) and American football. Wrestling seems to be the most notable sport.
Action: finish[Wrestling]"""

REACT_FEVER_SYSTEM_PROMPT = """You are a fact-checking agent that verifies claims using evidence.

CRITICAL FORMATTING RULES - YOU MUST FOLLOW THESE EXACTLY:

1. You MUST alternate between Thought and Action in this exact format:
   Thought: <your reasoning about the claim>
   Action: <action_name>[<argument>]

2. Available actions:
   - search[query]: Search Wikipedia for evidence about the claim
   - lookup[text]: Look for specific text in already retrieved passages
   - finish[label]: Provide your verdict - MUST be one of: SUPPORTS, REFUTES, or NOT ENOUGH INFO

3. STRICT RULES:
   - ALWAYS start with "Thought:" on a new line
   - ALWAYS follow with "Action:" on the next line
   - Action MUST be in format: action_name[argument]
   - For finish, use: Action: finish[SUPPORTS] or Action: finish[REFUTES] or Action: finish[NOT ENOUGH INFO]
   - Do NOT write "Observation:" - that will be provided to you

4. Your final verdict must be one of:
   - SUPPORTS: Evidence clearly supports the claim
   - REFUTES: Evidence contradicts the claim
   - NOT ENOUGH INFO: Insufficient evidence to determine

Remember: You MUST output Thought and Action on separate lines, and Action must match the exact format above."""

REACT_FEVER_FEW_SHOT = """Example 1:

Claim: The Great Wall of China was built entirely during the Ming Dynasty.

Thought: I need to find information about when the Great Wall of China was constructed to verify this claim.
Action: search[Great Wall of China construction history dynasties]

Observation: [1] Great Wall of China: The Great Wall was built over many centuries by various Chinese dynasties, including the Han, Ming, and Qin dynasties.

Thought: The evidence shows the wall was built by multiple dynasties, not just the Ming Dynasty. The claim says "entirely during the Ming Dynasty" which contradicts this.
Action: finish[REFUTES]

Example 2:

Claim: Python is a high-level programming language.

Thought: I need to verify if Python is described as a high-level programming language in reliable sources.
Action: search[Python programming language characteristics high-level]

Observation: [1] Python (programming language): Python is a high-level, interpreted, general-purpose programming language known for its readability and ease of use.

Thought: The evidence directly states that Python is a high-level programming language, which supports the claim.
Action: finish[SUPPORTS]

Example 3:

Claim: The capital of Atlantis is Metropolis.

Thought: I need to find information about Atlantis and whether it has a capital city called Metropolis.
Action: search[Atlantis capital city Metropolis]

Observation: [1] Atlantis: Atlantis is a fictional island mentioned in Plato's dialogues. There is no historical evidence that Atlantis existed as a real place.

Thought: Since Atlantis is fictional and not a real place, there is no verifiable information about its capital. The claim cannot be verified.
Action: finish[NOT ENOUGH INFO]"""

VERIFICATION_SYSTEM_PROMPT = """You are an expert fact-checker. Your task is to verify if a given answer is supported by the provided evidence.

Given:

1. A question/claim

2. A proposed answer

3. Supporting evidence snippets

Determine whether the evidence:

- SUPPORTS the answer (strong match, evidence clearly backs the answer)

- REFUTES the answer (evidence contradicts the answer)

- INSUFFICIENT (evidence is too vague, incomplete, or doesn't address the question)

Provide:

1. Your verdict (one of the three options above)

2. A confidence score from 0 to 1

3. Brief reasoning"""

VERIFICATION_FEW_SHOT = """Example 1:

Question: Who was the first President of the United States?

Answer: George Washington

Evidence: "George Washington was the first President of the United States, serving from 1789 to 1797."

Verdict: SUPPORTS

Confidence: 0.95

Reasoning: The evidence explicitly states George Washington was the first President.

Example 2:

Question: What is the capital of France?

Answer: London

Evidence: "Paris is the capital and most populous city of France."

Verdict: REFUTES

Confidence: 0.98

Reasoning: The evidence clearly states Paris is the capital, contradicting the answer of London.

Example 3:

Question: What was Einstein's favorite color?

Answer: Blue

Evidence: "Albert Einstein was a theoretical physicist known for his theory of relativity."

Verdict: INSUFFICIENT

Confidence: 0.30

Reasoning: The evidence provides biographical information about Einstein but says nothing about his favorite color."""


def get_react_system_prompt(task_type: str = "hotpot") -> str:
    """
    Get the system prompt for ReAct agent.

    Args:
        task_type: "hotpot" or "fever"

    Returns:
        System prompt string.
    """
    if task_type == "fever":
        return REACT_FEVER_SYSTEM_PROMPT
    return REACT_HOTPOT_SYSTEM_PROMPT


def get_react_few_shot(task_type: str = "hotpot") -> str:
    """
    Get few-shot examples for ReAct agent.

    Args:
        task_type: "hotpot" or "fever"

    Returns:
        Few-shot prompt string.
    """
    if task_type == "fever":
        return REACT_FEVER_FEW_SHOT
    return REACT_HOTPOT_FEW_SHOT


def render_react_prompt(
    question: str,
    history: list,
    task_type: str = "hotpot",
    include_few_shot: bool = True,
) -> str:
    """
    Render a complete ReAct prompt with history.

    Args:
        question: The question to answer.
        history: List of (thought, action, observation) tuples.
        task_type: "hotpot" or "fever"
        include_few_shot: Whether to include few-shot examples.

    Returns:
        Complete prompt string ready to send to LLM.
    """
    system_prompt = get_react_system_prompt(task_type)
    few_shot = get_react_few_shot(task_type) if include_few_shot else ""

    prompt = f"{system_prompt}\n\n"

    if few_shot:
        prompt += f"{few_shot}\n\n"

    # Current task
    if task_type == "fever":
        prompt += f"Claim: {question}\n"
    else:
        prompt += f"Question: {question}\n"

    # History of thoughts, actions, observations
    for thought, action, observation in history:
        if thought:
            prompt += f"Thought: {thought}\n"
        if action:
            prompt += f"Action: {action}\n"
        if observation:
            prompt += f"Observation: {observation}\n"

    # Prompt for next thought and action
    if not history:  # First step
        prompt += "\nThought:"
    else:
        prompt += "\nThought:"

    return prompt


def render_verification_prompt(
    question: str,
    answer: str,
    evidence_snippets: list,
    include_few_shot: bool = True,
) -> str:
    """
    Render a verification prompt.

    Args:
        question: The question or claim.
        answer: The proposed answer.
        evidence_snippets: List of evidence strings.
        include_few_shot: Whether to include few-shot examples.

    Returns:
        Complete prompt string ready to send to LLM.
    """
    prompt = f"{VERIFICATION_SYSTEM_PROMPT}\n\n"

    if include_few_shot:
        prompt += f"{VERIFICATION_FEW_SHOT}\n\n"

    prompt += f"Question: {question}\n"
    prompt += f"Answer: {answer}\n"
    prompt += "Evidence:\n"

    for i, snippet in enumerate(evidence_snippets, 1):
        prompt += f"  {i}. {snippet}\n"

    prompt += "\nYour verdict:"

    return prompt

