# agentic_workflow.py

import os
import sys
from dotenv import load_dotenv

# Resolve paths relative to this file so the script runs from any directory.
HERE = os.path.dirname(os.path.abspath(__file__))
PHASE_1 = os.path.join(HERE, "..", "phase_1")

# Let Python find the workflow_agents package in phase_1
sys.path.insert(0, PHASE_1)

# TODO 1 - import the agents
from workflow_agents.base_agents import (
    ActionPlanningAgent,
    KnowledgeAugmentedPromptAgent,
    EvaluationAgent,
    RoutingAgent,
)

# TODO 2 - load the OpenAI key (look in phase_2 first, then fall back to phase_1)
load_dotenv()
load_dotenv(os.path.join(PHASE_1, ".env"))
openai_api_key = os.getenv("OPENAI_API_KEY")

# TODO 3 - load the product spec (path relative to this file)
spec_path = os.path.join(HERE, "Product-Spec-Email-Router.txt")
with open(spec_path, "r", encoding="utf-8") as f:
    product_spec = f.read()

# Instantiate all the agents

# Action Planning Agent
knowledge_action_planning = (
    "Stories are defined from a product spec by identifying a "
    "persona, an action, and a desired outcome for each story. "
    "Each story represents a specific functionality of the product "
    "described in the specification. \n"
    "Features are defined by grouping related user stories. \n"
    "Tasks are defined for each story and represent the engineering "
    "work required to develop the product. \n"
    "A development Plan for a product contains all these components"
)
# TODO 4 - instantiate the action planning agent
action_planning_agent = ActionPlanningAgent(openai_api_key, knowledge_action_planning)

# Product Manager - Knowledge Augmented Prompt Agent
persona_product_manager = "You are a Product Manager, you are responsible for defining the user stories for a product."
knowledge_product_manager = (
    "Stories are defined by writing sentences with a persona, an action, and a desired outcome. "
    "The sentences always start with: As a "
    "Write several stories for the product spec below, where the personas are the different users of the product. "
    # TODO 5 - append the product spec
    + product_spec
)
# TODO 6 - instantiate the product manager knowledge agent
product_manager_knowledge_agent = KnowledgeAugmentedPromptAgent(
    openai_api_key, persona_product_manager, knowledge_product_manager
)

# Product Manager - Evaluation Agent
# TODO 7
persona_product_manager_eval = "You are an evaluation agent that checks the answers of other worker agents"
product_manager_evaluation_agent = EvaluationAgent(
    openai_api_key,
    persona_product_manager_eval,
    "The answer should be stories that follow the following structure: "
    "As a [type of user], I want [an action or feature] so that [benefit/value].",
    product_manager_knowledge_agent,   # worker_agent
    10,                                # max_interactions
)

# Program Manager - Knowledge Augmented Prompt Agent
persona_program_manager = "You are a Program Manager, you are responsible for defining the features for a product."
knowledge_program_manager = "Features of a product are defined by organizing similar user stories into cohesive groups."
program_manager_knowledge_agent = KnowledgeAugmentedPromptAgent(
    openai_api_key, persona_program_manager, knowledge_program_manager
)

# Program Manager - Evaluation Agent
persona_program_manager_eval = "You are an evaluation agent that checks the answers of other worker agents."
# TODO 8
program_manager_evaluation_agent = EvaluationAgent(
    openai_api_key,
    persona_program_manager_eval,
    "The answer should be product features that follow the following structure: "
    "Feature Name: A clear, concise title that identifies the capability\n"
    "Description: A brief explanation of what the feature does and its purpose\n"
    "Key Functionality: The specific capabilities or actions the feature provides\n"
    "User Benefit: How this feature creates value for the user",
    program_manager_knowledge_agent,   # worker_agent
    10,
)

# Development Engineer - Knowledge Augmented Prompt Agent
persona_dev_engineer = "You are a Development Engineer, you are responsible for defining the development tasks for a product."
knowledge_dev_engineer = "Development tasks are defined by identifying what needs to be built to implement each user story."
development_engineer_knowledge_agent = KnowledgeAugmentedPromptAgent(
    openai_api_key, persona_dev_engineer, knowledge_dev_engineer
)

# Development Engineer - Evaluation Agent
persona_dev_engineer_eval = "You are an evaluation agent that checks the answers of other worker agents."
# TODO 9
development_engineer_evaluation_agent = EvaluationAgent(
    openai_api_key,
    persona_dev_engineer_eval,
    "The answer should be tasks following this exact structure: "
    "Task ID: A unique identifier for tracking purposes\n"
    "Task Title: Brief description of the specific development work\n"
    "Related User Story: Reference to the parent user story\n"
    "Description: Detailed explanation of the technical work required\n"
    "Acceptance Criteria: Specific requirements that must be met for completion\n"
    "Estimated Effort: Time or complexity estimation\n"
    "Dependencies: Any tasks that must be completed first",
    development_engineer_knowledge_agent,   # worker_agent
    10,
)


# Job function persona support functions
# TODO 11 - support functions (defined before the router so the lambdas can reference them)
def product_manager_support_function(query):
    response = product_manager_knowledge_agent.respond(query)
    result = product_manager_evaluation_agent.evaluate(response)
    return result["final_response"]

def program_manager_support_function(query):
    response = program_manager_knowledge_agent.respond(query)
    result = program_manager_evaluation_agent.evaluate(response)
    return result["final_response"]

def development_engineer_support_function(query):
    response = development_engineer_knowledge_agent.respond(query)
    result = development_engineer_evaluation_agent.evaluate(response)
    return result["final_response"]


# Routing Agent
# TODO 10
routing_agent = RoutingAgent(openai_api_key, {})
routing_agent.agents = [
    {
        "name": "Product Manager",
        "description": "Responsible for defining product personas and user stories only. "
                       "Does not define features or tasks. Does not group stories.",
        "func": lambda x: product_manager_support_function(x),
    },
    {
        "name": "Program Manager",
        "description": "Responsible for defining product features by grouping related user stories. "
                       "Does not define user stories or engineering tasks.",
        "func": lambda x: program_manager_support_function(x),
    },
    {
        "name": "Development Engineer",
        "description": "Responsible for defining engineering development tasks needed to implement "
                       "user stories. Does not define user stories or features.",
        "func": lambda x: development_engineer_support_function(x),
    },
]

# Run the workflow

print("\n*** Workflow execution started ***\n")
workflow_prompt = (
    "Create a complete development plan for the Email Router product, including: "
    "user stories for each type of user, product features grouped from those "
    "stories, and detailed engineering tasks for each story."
)
print(f"Task to complete in this workflow, workflow prompt = {workflow_prompt}")

print("\nDefining workflow steps from the workflow prompt")
# TODO 12 - implement the workflow
workflow_steps = action_planning_agent.extract_steps_from_prompt(workflow_prompt)

completed_steps = []
for step in workflow_steps:
    print(f"\n--- Executing step: {step} ---")
    # Pass the accumulated context so each step builds on the previous ones
    # (e.g. the Program Manager groups the stories the Product Manager produced).
    if completed_steps:
        routed_input = (
            f"{step}\n\n"
            f"Use the following prior workflow output as context:\n"
            f"{completed_steps[-1]}"
        )
    else:
        routed_input = step
    result = routing_agent.route(routed_input)
    completed_steps.append(result)
    print(f"Step result: {result}")

print("\n*** Workflow execution completed ***\n")
print("Final structured output of the workflow (full Email Router project plan):\n")
for i, step_result in enumerate(completed_steps, start=1):
    print(f"\n===== Workflow Step {i} Output =====\n{step_result}")