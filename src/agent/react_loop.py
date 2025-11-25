"""
ReAct reasoning loop: Thought → Action → Observation.

Orchestrates the interaction between LLM, retrieval, and action execution.
"""

import re
from dataclasses import dataclass, field
from typing import List, Optional

from src.agent.actions import (
    ReActActions,
    format_lookup_results_for_display,
    format_passages_for_display,
    parse_action_string,
)
from src.agent.prompt_templates import render_react_prompt
from src.agent.self_verification import SelfVerifier
from src.llm.llm_base import LLMClient
from src.retrieval.dense_index_faiss import RetrievalResult
from src.utils.config import AgentConfig


@dataclass
class ReActStep:
    """A single step in the ReAct loop."""

    step_number: int
    thought: str
    action: str
    action_type: str  # "search", "lookup", or "finish"
    observation: str


@dataclass
class ReActTrajectory:
    """Complete trajectory of a ReAct reasoning session."""

    question: str
    task_type: str  # "hotpot" or "fever"
    steps: List[ReActStep] = field(default_factory=list)
    final_answer: Optional[str] = None
    success: bool = False
    total_steps: int = 0
    verification_label: Optional[str] = None
    verification_confidence: Optional[float] = None
    abstained: bool = False
    retrieved_passages: List[RetrievalResult] = field(default_factory=list)

    def add_step(self, step: ReActStep) -> None:
        """Add a step to the trajectory."""
        self.steps.append(step)

    def to_dict(self) -> dict:
        """Convert trajectory to dictionary for serialization."""
        retrieved_passages = []
        for passage in self.retrieved_passages:
            retrieved_passages.append(
                {
                    "doc_id": passage.doc_id,
                    "title": passage.title,
                    "text": passage.text,
                    "score": passage.score,
                    "sentence_idx": getattr(passage, "sentence_idx", None),
                }
            )

        return {
            "question": self.question,
            "task_type": self.task_type,
            "steps": [
                {
                    "step_number": s.step_number,
                    "thought": s.thought,
                    "action": s.action,
                    "action_type": s.action_type,
                    "observation": s.observation[:500],  # Truncate for logging
                }
                for s in self.steps
            ],
            "final_answer": self.final_answer,
            "success": self.success,
            "total_steps": self.total_steps,
            "verification_label": self.verification_label,
            "verification_confidence": self.verification_confidence,
            "abstained": self.abstained,
            "num_retrieved_passages": len(self.retrieved_passages),
            "retrieved_passages": retrieved_passages,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ReActTrajectory":
        """Reconstruct a trajectory from a serialized dictionary."""
        steps = [
            ReActStep(
                step_number=step.get("step_number", idx + 1),
                thought=step.get("thought", ""),
                action=step.get("action", ""),
                action_type=step.get("action_type", ""),
                observation=step.get("observation", ""),
            )
            for idx, step in enumerate(data.get("steps", []))
        ]

        trajectory = cls(
            question=data.get("question", ""),
            task_type=data.get("task_type", "hotpot"),
            steps=steps,
            final_answer=data.get("final_answer"),
            success=data.get("success", False),
            total_steps=data.get("total_steps", len(steps)),
            verification_label=data.get("verification_label"),
            verification_confidence=data.get("verification_confidence"),
            abstained=data.get("abstained", False),
        )

        retrieved = []
        for passage in data.get("retrieved_passages", []):
            retrieved.append(
                RetrievalResult(
                    doc_id=passage.get("doc_id"),
                    title=passage.get("title", ""),
                    text=passage.get("text", ""),
                    score=passage.get("score", 0.0),
                    sentence_idx=passage.get("sentence_idx"),
                )
            )
        trajectory.retrieved_passages = retrieved

        return trajectory


class ReActLoop:
    """Controller for the ReAct reasoning loop."""

    def __init__(
        self,
        llm_client: LLMClient,
        actions: ReActActions,
        max_steps: int = 10,
        task_type: str = "hotpot",
        verifier: Optional[SelfVerifier] = None,
        config: Optional[AgentConfig] = None,
    ):
        """
        Initialize ReAct loop.

        Args:
            llm_client: LLMClient instance for text generation.
            actions: ReActActions instance for executing search/lookup.
            max_steps: Maximum number of steps before stopping.
            task_type: "hotpot" for QA or "fever" for fact verification.
            verifier: Optional SelfVerifier for answer verification.
            config: Optional AgentConfig for settings.
        """
        self.llm_client = llm_client
        self.actions = actions
        self.max_steps = max_steps
        self.task_type = task_type
        self.verifier = verifier
        self.config = config

    def run(self, question: str) -> ReActTrajectory:
        """
        Run ReAct loop for a question.

        Args:
            question: Question or claim to reason about.

        Returns:
            ReActTrajectory with all steps and final answer.
        """
        trajectory = ReActTrajectory(question=question, task_type=self.task_type)

        # Clear context for fresh reasoning
        self.actions.clear_context()

        # Initialize history for prompt rendering
        history = []

        for step_num in range(1, self.max_steps + 1):
            # Render prompt
            prompt = render_react_prompt(
                question=question,
                history=history,
                task_type=self.task_type,
                include_few_shot=(step_num == 1),  # Few-shot only on first step
            )

            # Get LLM response
            try:
                # Log first prompt for debugging (only on first step)
                if step_num == 1 and self.config and getattr(self.config, "verbose", False):
                    print("\n" + "=" * 80)
                    print("FIRST PROMPT SENT TO LLM:")
                    print("=" * 80)
                    print(prompt[:1000] + "..." if len(prompt) > 1000 else prompt)
                    print("=" * 80 + "\n")

                llm_output = self.llm_client.generate(
                    prompt=prompt,
                    max_tokens=512,  # Sufficient for multi-step reasoning
                    temperature=0.1,  # Very low temperature for structured output
                    stop_sequences=[
                        "\nObservation:",
                        "\n\nObservation:",
                        "\n\nQuestion:",
                        "\n\nClaim:",
                    ],  # Max 4 for Groq
                )

                # Log first response for debugging
                if step_num == 1 and self.config and getattr(self.config, "verbose", False):
                    print("\n" + "=" * 80)
                    print("FIRST LLM RESPONSE:")
                    print("=" * 80)
                    print(llm_output[:500] + "..." if len(llm_output) > 500 else llm_output)
                    print("=" * 80 + "\n")
            except Exception as e:
                # If LLM fails, try to abstain gracefully
                observation = f"Error calling LLM: {str(e)}"
                history.append(("Failed to get LLM response", None, observation))
                trajectory.add_step(
                    ReActStep(
                        step_number=step_num,
                        thought="Error occurred",
                        action="N/A",
                        action_type="error",
                        observation=observation,
                    )
                )
                break

            repair_attempted = False
            repair_failure = None
            invalid_step = False

            while True:
                # Parse thought and action
                thought, action = self._parse_llm_output(llm_output)

                # Validate thought is not empty
                if not thought or thought.strip() == "":
                    thought = "No thought provided"

                try:
                    action_type, action_arg = parse_action_string(action)
                    break
                except ValueError as e:
                    if not repair_attempted:
                        try:
                            llm_output = self._attempt_format_repair(
                                question=question,
                                history=history,
                                previous_output=llm_output,
                                error_message=str(e),
                            )
                            repair_attempted = True
                            continue
                        except Exception as repair_error:
                            repair_attempted = True
                            repair_failure = repair_error
                    else:
                        repair_failure = None

                    observation = (
                        f"Invalid action format: {str(e)}. Please format as: "
                        "Action: search[query] or Action: finish[answer]"
                    )
                    if repair_attempted and repair_failure:
                        observation += f" (Auto-repair failed: {repair_failure})"

                    history.append((thought, action, observation))
                    trajectory.add_step(
                        ReActStep(
                            step_number=step_num,
                            thought=thought,
                            action=action,
                            action_type="invalid",
                            observation=observation,
                        )
                    )
                    invalid_step = True
                    break

            if invalid_step:
                continue

            # Execute action
            observation = self._execute_action(action_type, action_arg, trajectory)

            # Add to history
            history.append((thought, action, observation))

            # Add step to trajectory
            trajectory.add_step(
                ReActStep(
                    step_number=step_num,
                    thought=thought,
                    action=action,
                    action_type=action_type,
                    observation=observation,
                )
            )

            # Check if we're done
            if action_type == "finish":
                trajectory.final_answer = self._extract_answer_from_finish(action_arg)
                trajectory.success = True

                # Run verification if enabled
                if self.verifier and self.config and self.config.use_verification:
                    evidence_texts = [
                        p.text for p in trajectory.retrieved_passages[:5]
                    ]
                    if evidence_texts:
                        verification_result = self.verifier.verify(
                            question=question,
                            answer=trajectory.final_answer,
                            evidence_snippets=evidence_texts,
                            task_type=self.task_type,
                        )

                        # Store verification in trajectory
                        trajectory.verification_label = verification_result.label.value
                        trajectory.verification_confidence = verification_result.confidence

                        # Check if should abstain
                        if self.verifier.should_abstain(verification_result):
                            trajectory.abstained = True
                            # Could implement retry logic here if needed
                        else:
                            trajectory.abstained = False

                break

        trajectory.total_steps = len(trajectory.steps)

        # If no finish action, use last thought as answer
        if trajectory.final_answer is None and trajectory.steps:
            trajectory.final_answer = "Unable to determine answer"

        return trajectory

    def _parse_llm_output(self, output: str) -> tuple[str, str]:
        """
        Parse LLM output into thought and action.

        Expected format:
        Thought: <thought text>
        Action: <action>

        Args:
            output: Raw LLM output string.

        Returns:
            Tuple of (thought, action).
        """
        thought = ""
        action = ""

        # Extract the LAST Thought: block (most recent)
        thought_matches = list(re.finditer(r"Thought:\s*(.*?)(?=Action:|$)", output, re.DOTALL))
        if thought_matches:
            thought = thought_matches[-1].group(1).strip()

        # Extract the LAST Action: block (most recent)
        action_matches = list(re.finditer(r"Action:\s*(.*?)(?=Observation:|$)", output, re.DOTALL))
        if action_matches:
            action = action_matches[-1].group(1).strip()
        else:
            # Try to extract any bracketed action
            bracket_match = re.search(r"(\w+)\[([^\]]+)\]", output)
            if bracket_match:
                action = bracket_match.group(0)

        # Clean up whitespace
        thought = re.sub(r"\s+", " ", thought).strip()
        action = action.strip()

        return thought, action

    def _execute_action(
        self, action_type: str, action_arg: str, trajectory: ReActTrajectory
    ) -> str:
        """
        Execute an action and return observation.

        Args:
            action_type: One of "search", "lookup", "finish".
            action_arg: Argument for the action.
            trajectory: Current trajectory to store evidence.

        Returns:
            Observation string to append to history.
        """
        try:
            if action_type == "search":
                # Use config from actions if available
                top_k = 5  # Default
                if self.actions.config:
                    top_k = self.actions.config.top_k_reranked
                result = self.actions.search(action_arg, top_k=top_k)
                
                # Store retrieved passages in trajectory without duplicates
                existing_keys = {
                    (p.doc_id, getattr(p, "sentence_idx", None))
                    for p in trajectory.retrieved_passages
                }
                for passage in result.passages:
                    key = (passage.doc_id, getattr(passage, "sentence_idx", None))
                    if key in existing_keys:
                        continue
                    trajectory.retrieved_passages.append(passage)
                    existing_keys.add(key)
                
                if not result.passages:
                    observation = "No relevant passages found. Try a different query."
                else:
                    observation = format_passages_for_display(result.passages, max_length=300)

            elif action_type == "lookup":
                result = self.actions.lookup(action_arg)
                observation = format_lookup_results_for_display(
                    result.matches, max_results=3
                )

            elif action_type == "finish":
                observation = f"Finished with answer: {action_arg}"

            else:
                observation = f"Unknown action type: {action_type}"

        except Exception as e:
            observation = f"Error executing action: {str(e)}"

        return observation

    def _extract_answer_from_finish(self, action_arg: str) -> str:
        """
        Extract clean answer from finish[answer] action.

        Args:
            action_arg: Raw argument from finish action.

        Returns:
            Cleaned answer string.
        """
        answer = action_arg.strip()

        # Remove surrounding quotes
        if (answer.startswith('"') and answer.endswith('"')) or (
            answer.startswith("'") and answer.endswith("'")
        ):
            answer = answer[1:-1]

        # Remove any nested brackets if present
        answer = re.sub(r"^\[(.*)\]$", r"\1", answer)

        return answer.strip()

    def _attempt_format_repair(
        self,
        question: str,
        history: list,
        previous_output: str,
        error_message: str,
    ) -> str:
        """
        Ask the LLM to repair a malformed Thought/Action pair.

        Args:
            question: Original question or claim.
            history: Prior (thought, action, observation) tuples.
            previous_output: The malformed response.
            error_message: Parser error for logging context.

        Returns:
            New LLM output string adhering to the required format.
        """
        last_observation = ""
        if history:
            _, _, last_obs = history[-1]
            if last_obs:
                last_observation = last_obs

        repair_prompt = (
            "You must strictly follow the Thought/Action format described below.\n\n"
            "FORMAT RULES:\n"
            "Thought: <describe reasoning>\n"
            "Action: <search|lookup|finish>[argument]\n\n"
            f"Question/Claim: {question}\n"
        )

        if last_observation:
            repair_prompt += f"Most recent observation: {last_observation}\n\n"

        repair_prompt += (
            f"The previous response could not be parsed ({error_message}). "
            "Rewrite ONLY the next Thought and Action lines so they obey the format. "
            "Do not add any other text.\n\n"
            f"Previous response:\n{previous_output}\n\n"
            "Corrected response:\nThought:"
        )

        return self.llm_client.generate(
            prompt=repair_prompt,
            max_tokens=256,
            temperature=0.0,
            stop_sequences=["\nObservation:", "\n\nObservation:"],
        )

