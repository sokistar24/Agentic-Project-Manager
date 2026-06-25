from openai import OpenAI
import numpy as np
import pandas as pd
import re
import csv
import uuid
from datetime import datetime


# DirectPromptAgent class definition
class DirectPromptAgent:
    """Relays a prompt straight to the LLM with no system prompt, context, or tools."""

    def __init__(self, openai_api_key):
        # Initialize the agent
        # Store the OpenAI API key
        self.openai_api_key = openai_api_key

    def respond(self, prompt):
        # Generate a response using the OpenAI API
        client = OpenAI(api_key=self.openai_api_key)
        response = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "user", "content": prompt}  # user prompt only, no system prompt
            ],
            temperature=0
        )
        # Return only the text content
        return response.choices[0].message.content

        

# AugmentedPromptAgent class definition
class AugmentedPromptAgent:
    """Responds in line with a predefined persona supplied via the system prompt."""

    def __init__(self, openai_api_key, persona):
        """Initialize the agent with given attributes."""
        self.openai_api_key = openai_api_key
        self.persona = persona  # store the persona

    def respond(self, input_text):
        """Generate a response using OpenAI API."""
        client = OpenAI(api_key=self.openai_api_key)

        # Call OpenAI's chat completion API
        response = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                # System prompt: assume the persona and forget prior context
                {"role": "system",
                "content": f"{self.persona} Always obey this persona's formatting rules in every reply. Forget all previous context."},
                {"role": "user", "content": input_text}
            ],
            temperature=0.0
        )

        return response.choices[0].message.content  # text only


# KnowledgeAugmentedPromptAgent class definition
class KnowledgeAugmentedPromptAgent:
    """Responds using an explicitly supplied knowledge base and persona, ignoring the model's own knowledge."""

    def __init__(self, openai_api_key, persona, knowledge):
        """Initialize the agent with provided attributes."""
        self.persona = persona
        self.knowledge = knowledge  # store the knowledge
        self.openai_api_key = openai_api_key

    def respond(self, input_text):
        """Generate a response using the OpenAI API."""
        client = OpenAI(api_key=self.openai_api_key)
        response = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                # System message: persona + injected knowledge + final instruction
                {"role": "system",
                 "content": f"You are {self.persona} knowledge-based assistant. "
                            f"Forget all previous context. "
                            f"Use only the following knowledge to answer, do not use "
                            f"your own knowledge: {self.knowledge} "
                            f"Answer the prompt based on this knowledge, not your own."},
                # User message
                {"role": "user", "content": input_text}
            ],
            temperature=0
        )
        return response.choices[0].message.content


# RAGKnowledgePromptAgent class definition
class RAGKnowledgePromptAgent:
    """
    An agent that uses Retrieval-Augmented Generation (RAG) to find knowledge from a large corpus
    and leverages embeddings to respond to prompts based solely on retrieved information.
    """

    def __init__(self, openai_api_key, persona, chunk_size=2000, chunk_overlap=100):
        """
        Initializes the RAGKnowledgePromptAgent with API credentials and configuration settings.

        Parameters:
        openai_api_key (str): API key for accessing OpenAI.
        persona (str): Persona description for the agent.
        chunk_size (int): The size of text chunks for embedding. Defaults to 2000.
        chunk_overlap (int): Overlap between consecutive chunks. Defaults to 100.
        """
        self.persona = persona
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.openai_api_key = openai_api_key
        self.unique_filename = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}.csv"

    def get_embedding(self, text):
        """
        Fetches the embedding vector for given text using OpenAI's embedding API.

        Parameters:
        text (str): Text to embed.

        Returns:
        list: The embedding vector.
        """
        client = OpenAI(api_key=self.openai_api_key)
        response = client.embeddings.create(
            model="text-embedding-3-large",
            input=text,
            encoding_format="float"
        )
        return response.data[0].embedding

    def calculate_similarity(self, vector_one, vector_two):
        """
        Calculates cosine similarity between two vectors.

        Parameters:
        vector_one (list): First embedding vector.
        vector_two (list): Second embedding vector.

        Returns:
        float: Cosine similarity between vectors.
        """
        vec1, vec2 = np.array(vector_one), np.array(vector_two)
        return np.dot(vec1, vec2) / (np.linalg.norm(vec1) * np.linalg.norm(vec2))

    def chunk_text(self, text):
        """
        Splits text into manageable overlapping chunks.

        Parameters:
        text (str): Text to split into chunks.

        Returns:
        list: List of dictionaries containing chunk metadata.
        """

        if not isinstance(text, str):
            raise TypeError("text must be a string")

        if self.chunk_size <= 0:
            raise ValueError("chunk_size must be greater than zero")

        if self.chunk_overlap < 0:
            raise ValueError("chunk_overlap cannot be negative")

        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")

        # Preserve line breaks so they can be used as natural separators.
        text = re.sub(r"[ \t]+", " ", text)
        text = re.sub(r"\n\s*\n+", "\n\n", text)
        text = text.strip()

        if not text:
            return []

        if len(text) <= self.chunk_size:
            chunks = [{
                "chunk_id": 0,
                "text": text,
                "chunk_size": len(text),
                "start_char": 0,
                "end_char": len(text)
            }]
        else:
            chunks = []
            start = 0
            chunk_id = 0

            while start < len(text):
                proposed_end = min(start + self.chunk_size, len(text))
                end = proposed_end

                # Look for a natural break, but avoid producing a very small chunk.
                if proposed_end < len(text):
                    section = text[start:proposed_end]
                    minimum_break_position = int(self.chunk_size * 0.5)

                    paragraph_break = section.rfind("\n\n")
                    sentence_break = section.rfind(". ")

                    if paragraph_break >= minimum_break_position:
                        end = start + paragraph_break + 2
                    elif sentence_break >= minimum_break_position:
                        end = start + sentence_break + 2

                chunks.append({
                    "chunk_id": chunk_id,
                    "text": text[start:end].strip(),
                    "chunk_size": end - start,
                    "start_char": start,
                    "end_char": end
                })

                # The entire text has now been processed.
                if end >= len(text):
                    break

                next_start = end - self.chunk_overlap

                # Defensive check against an infinite loop.
                if next_start <= start:
                    next_start = end

                start = next_start
                chunk_id += 1

        with open(
            f"chunks-{self.unique_filename}",
            "w",
            newline="",
            encoding="utf-8"
        ) as csvfile:

            fieldnames = [
                "chunk_id",
                "text",
                "chunk_size",
                "start_char",
                "end_char"
            ]

            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(chunks)

        return chunks

    def calculate_embeddings(self):
        """
        Calculates embeddings for each chunk and stores them in a CSV file.

        Returns:
        DataFrame: DataFrame containing text chunks and their embeddings.
        """
        df = pd.read_csv(f"chunks-{self.unique_filename}", encoding='utf-8')
        df['embeddings'] = df['text'].apply(self.get_embedding)
        df.to_csv(f"embeddings-{self.unique_filename}", encoding='utf-8', index=False)
        return df

    def find_prompt_in_knowledge(self, prompt):
        """
        Finds and responds to a prompt based on similarity with embedded knowledge.

        Parameters:
        prompt (str): User input prompt.

        Returns:
        str: Response derived from the most similar chunk in knowledge.
        """
        prompt_embedding = self.get_embedding(prompt)
        df = pd.read_csv(f"embeddings-{self.unique_filename}", encoding='utf-8')
        df['embeddings'] = df['embeddings'].apply(lambda x: np.array(eval(x)))
        df['similarity'] = df['embeddings'].apply(lambda emb: self.calculate_similarity(prompt_embedding, emb))

        best_chunk = df.loc[df['similarity'].idxmax(), 'text']

        client = OpenAI(api_key=self.openai_api_key)
        response = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system", "content": f"You are {self.persona}, a knowledge-based assistant. Forget previous context."},
                {"role": "user", "content": f"Answer based only on this information: {best_chunk}. Prompt: {prompt}"}
            ],
            temperature=0
        )

        return response.choices[0].message.content

# EvaluationAgent class definition
class EvaluationAgent:
    """Evaluates a worker agent's responses against criteria, iterating with corrections until they pass."""

    def __init__(self, openai_api_key, persona, evaluation_criteria,
                 worker_agent, max_interactions):
        """Initialize the evaluation agent."""
        self.openai_api_key = openai_api_key
        self.persona = persona
        self.evaluation_criteria = evaluation_criteria
        self.worker_agent = worker_agent          # the agent being evaluated
        self.max_interactions = max_interactions  # iteration cap

    def evaluate(self, initial_prompt):
        client = OpenAI(api_key=self.openai_api_key)
        prompt_to_evaluate = initial_prompt

        # Loop bounded by max_interactions
        for i in range(self.max_interactions):
            print(f"\n--- Interaction {i + 1} ---")

            # Get the worker agent's response
            response_from_worker = self.worker_agent.respond(prompt_to_evaluate)
            print(f"Worker response: {response_from_worker}")

            # Build the evaluation prompt and call the API (temperature=0)
            eval_prompt = (
                f"Does the following answer meet this criteria: "
                f"{self.evaluation_criteria}\n"
                f"Answer: {response_from_worker}\n"
                f"Respond with 'Yes' or 'No', and the reason why."
            )
            evaluation = client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[
                    {"role": "system", "content": self.persona},
                    {"role": "user", "content": eval_prompt}
                ],
                temperature=0
            ).choices[0].message.content
            print(f"Evaluation: {evaluation}")

            # if it passes, stop
            if evaluation.lower().startswith("yes"):
                print("Final solution accepted.")
                # Return the result dictionary
                return {
                    "final_response": response_from_worker,
                    "evaluation": evaluation,
                    "iterations": i + 1
                }

            # Otherwise generate a correction instruction (temperature=0)
            instruction_prompt = (
                f"The following answer did not meet the criteria: "
                f"{self.evaluation_criteria}\n"
                f"Answer: {response_from_worker}\n"
                f"Evaluation feedback: {evaluation}\n"
                f"Provide clear instructions on how to correct the answer."
            )
            instructions = client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[
                    {"role": "system", "content": self.persona},
                    {"role": "user", "content": instruction_prompt}
                ],
                temperature=0
            ).choices[0].message.content
            print(f"Instructions: {instructions}")

            # feed the correction back into the worker for the next loop
            prompt_to_evaluate = (
                f"The original prompt was: {initial_prompt}\n"
                f"The previous answer was: {response_from_worker}\n"
                f"Apply these corrections: {instructions}"
            )

        # max interactions hit without acceptance
        return {
            "final_response": response_from_worker,
            "evaluation": evaluation,
            "iterations": self.max_interactions
        }

class RoutingAgent:
    """Routes a prompt to the most semantically similar agent using embedding cosine similarity."""

    def __init__(self, openai_api_key, agents):
        # Initialize the agent with given attributes
        self.openai_api_key = openai_api_key
        self.agents = agents  # hold the routable agents

    def get_embedding(self, text):
        client = OpenAI(api_key=self.openai_api_key)
        # Embedding via text-embedding-3-large
        response = client.embeddings.create(
            model="text-embedding-3-large",
            input=text
        )
        embedding = response.data[0].embedding
        return embedding

    # Route a user prompt to the best-matching agent
    def route(self, user_input):
        # Embedding of the user prompt
        input_emb = self.get_embedding(user_input)
        best_agent = None
        best_score = -1

        for agent in self.agents:
            # Embedding of the agent description
            agent_emb = self.get_embedding(agent["description"])
            if agent_emb is None:
                continue

            similarity = np.dot(input_emb, agent_emb) / (
                np.linalg.norm(input_emb) * np.linalg.norm(agent_emb)
            )
            print(similarity)

            # Keep the highest-scoring agent
            if similarity > best_score:
                best_score = similarity
                best_agent = agent

        if best_agent is None:
            return "Sorry, no suitable agent could be selected."

        print(f"[Router] Best agent: {best_agent['name']} (score={best_score:.3f})")
        return best_agent["func"](user_input)

class ActionPlanningAgent:
    """Extracts an ordered list of action steps from a prompt using its supplied knowledge."""

    def __init__(self, openai_api_key, knowledge):
        # Initialize attributes
        self.openai_api_key = openai_api_key
        self.knowledge = knowledge

    def extract_steps_from_prompt(self, prompt):
        # Instantiate the OpenAI client
        client = OpenAI(api_key=self.openai_api_key)

        # Call the API with the system + user prompt
        response = client.chat.completions.create(
            model="gpt-3.5-turbo",
            messages=[
                {"role": "system",
                 "content": "You are an action planning agent. Using your knowledge, "
                            "you extract from the user prompt the steps requested to "
                            "complete the action the user is asking for. You return the "
                            "steps as a list. Only return the steps in your knowledge. "
                            "Forget any previous context. This is your knowledge: "
                            f"{self.knowledge}"},
                {"role": "user", "content": prompt}
            ],
            temperature=0
        )

        # Extract the response text
        response_text = response.choices[0].message.content

        # Clean up: drop empty lines and surrounding whitespace
        steps = [line.strip() for line in response_text.split("\n") if line.strip()]

        return steps