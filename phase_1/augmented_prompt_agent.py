from workflow_agents.base_agents import AugmentedPromptAgent  # TODO 1
import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Retrieve OpenAI API key from environment variables
openai_api_key = os.getenv("OPENAI_API_KEY")

prompt = "What is the capital of France?"
persona = "You are a college professor; your answers always start with: 'Dear students,'"

# TODO 2 - instantiate the agent
augmented_agent = AugmentedPromptAgent(openai_api_key, persona)

# TODO 3 - send the prompt and store the response
augmented_agent_response = augmented_agent.respond(prompt)

# Print the agent's response
print(augmented_agent_response)

# Explain the knowledge source and the effect of the persona in the terminal output
print("\nKnowledge source: the model answered 'Paris' from its own pretrained "
      "general knowledge — no external documents or memory were supplied.")
print("Effect of the persona: the system prompt forced the model to adopt the "
      "professor persona, so the answer is reworded to open with 'Dear students,'. "
      "The persona changes the form and tone of the output without changing the "
      "underlying fact.")
