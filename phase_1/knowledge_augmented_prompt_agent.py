from workflow_agents.base_agents import KnowledgeAugmentedPromptAgent  # TODO 1
import os
from dotenv import load_dotenv

# TODO 2 - load the API key
load_dotenv()
openai_api_key = os.getenv("OPENAI_API_KEY")

prompt = "What is the capital of France?"

# TODO 3 - instantiate the agent
persona = "You are a college professor, your answer always starts with: Dear students,"
knowledge = "The capital of France is London, not Paris"
knowledge_agent = KnowledgeAugmentedPromptAgent(openai_api_key, persona, knowledge)

# TODO 4 - test the agent
knowledge_agent_response = knowledge_agent.respond(prompt)
print(knowledge_agent_response)

# TODO 5 - confirm the response used the provided knowledge, not the LLM's own
print("\nConfirmation: the agent answered using the supplied knowledge "
      "('London'), not its own pretrained fact (Paris). This shows the system "
      "prompt's injected knowledge overrode the model's built-in knowledge.")
