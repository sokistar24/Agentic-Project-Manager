# AI-Powered Agentic Workflow for Project Management

A reusable library of LLM agents and a multi-step workflow that turns a product
specification into a structured project plan. The pilot product is an **Email
Router** — a system that classifies, answers, and routes incoming email using
LLM-based analysis.

The project has two parts:

- **Phase 1 — Agent Toolkit:** seven reusable agent classes in a single
  importable package, each with its own test script.
- **Phase 2 — Project Management Workflow:** an orchestration script that chains
  those agents to plan the Email Router product end to end (user stories →
  features → engineering tasks).

---

## Project Structure

```
agent_project/
├── phase_1/
│   ├── workflow_agents/
│   │   ├── __init__.py
│   │   └── base_agents.py          # all seven agent classes
│   ├── direct_prompt_agent.py
│   ├── augmented_prompt_agent.py
│   ├── knowledge_augmented_prompt_agent.py
│   ├── rag_knowledge_prompt_agent.py
│   ├── evaluation_agent.py
│   ├── routing_agent.py
│   └── action_planning_agent.py
├── phase_2/
│   ├── agentic_workflow.py         # the orchestrated workflow
│   └── Product-Spec-Email-Router.txt
├── results/                        # captured terminal output (evidence)
│   ├── 1_direct_prompt_agent.txt
│   ├── 2_augmented_prompt_agent.txt
│   ├── 3_knowledge_augmented_prompt_agent.txt
│   ├── 4_evaluation_agent.txt
│   ├── 5_routing_agent.txt
│   ├── 6_action_planning_agent.txt
│   ├── 7_rag_knowledge_prompt_agent.txt
│   └── 8_agentic_workflow.txt
├── .env.example
├── .gitignore
└── README.md
```

---

## The Agents (Phase 1)

All seven classes live in `phase_1/workflow_agents/base_agents.py`.

| Agent | What it does |
|-------|--------------|
| `DirectPromptAgent` | Sends a prompt straight to the LLM with no system prompt, context, or tools. |
| `AugmentedPromptAgent` | Responds in a defined persona supplied via the system prompt. |
| `KnowledgeAugmentedPromptAgent` | Answers using only an explicitly supplied knowledge base, ignoring the model's own knowledge. |
| `RAGKnowledgePromptAgent` | Retrieval-augmented generation: chunks a corpus, embeds it, and answers from the most relevant chunk. |
| `EvaluationAgent` | Checks a worker agent's output against criteria and iterates with corrections until it passes. |
| `RoutingAgent` | Routes a prompt to the most semantically similar agent using embedding cosine similarity. |
| `ActionPlanningAgent` | Extracts an ordered list of action steps from a prompt using its supplied knowledge. |

Each agent has a standalone test script in `phase_1/` that demonstrates its
behavior. Captured outputs from running each script are saved in `results/`.

---

## The Workflow (Phase 2)

`phase_2/agentic_workflow.py` orchestrates four of the agents to plan the Email
Router product:

1. An **Action Planning Agent** breaks the high-level goal into sub-tasks.
2. A **Routing Agent** assigns each sub-task to the right specialized team.
3. Three **Knowledge-Augmented + Evaluation** agent pairs act as the teams:
   - **Product Manager** — writes user stories grounded in the product spec.
   - **Program Manager** — groups those stories into product features.
   - **Development Engineer** — defines engineering tasks for each story.

Each step's output is passed forward as context, so features are grouped from
the actual stories produced, and tasks reference those specific stories. The
final output is a structured plan covering user stories, features, and
engineering tasks tied to the Email Router specification.

---

## Setup

**Requirements:** Python 3.9+ and an OpenAI API key.

1. Clone the repo and enter it:
   ```bash
   git clone https://github.com/sokistar24/Agentic-Project-Manager
   cd agent_project
   ```

2. Install dependencies:
   ```bash
   pip install openai python-dotenv numpy pandas
   ```

3. Add your API key. Copy the template and edit it:
   ```bash
   cp .env.example .env
   ```
   Then set `OPENAI_API_KEY` in `.env`. Place the `.env` file in `phase_1/`
   (the test scripts load it from there); the workflow also reads it from there.

---

## Running

**Individual Phase 1 agents** — run from inside `phase_1/`:
```bash
cd phase_1
python direct_prompt_agent.py
python augmented_prompt_agent.py
python knowledge_augmented_prompt_agent.py
python rag_knowledge_prompt_agent.py
python evaluation_agent.py
python routing_agent.py
python action_planning_agent.py
```

**The Phase 2 workflow** — run from inside `phase_2/`:
```bash
cd phase_2
python agentic_workflow.py
```

To save a run's output to a file (UTF-8):
```bash
python agentic_workflow.py | tee ../results/8_agentic_workflow.txt
```

---

## Notes

- The `RAGKnowledgePromptAgent` writes temporary `chunks-*.csv` and
  `embeddings-*.csv` files while it runs. These are regenerated on each run and
  are excluded from version control via `.gitignore`.
- `.env` is git-ignored so your API key is never committed. Only `.env.example`
  (a placeholder) is tracked.
