import os
from crewai import Agent, Task, Crew, Process
from crewai.project import CrewBase, agent, crew, task
from langchain_openai import AzureChatOpenAI

# Import the corrected tool name
from .tools import send_crisis_alert_email


@CrewBase
class CrisisAlertCrew():
    """A crew designed to handle sending crisis alert emails."""
    agents_config = 'agents.yaml'
    tasks_config = 'tasks.yaml'

    def __init__(self):
        self.llm = AzureChatOpenAI(
            openai_api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
            azure_deployment=os.getenv("AZURE_OPENAI_DEPLOYMENT"),
            azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
            openai_api_key=os.getenv("AZURE_OPENAI_API_KEY"),
        )

    @agent
    def crisis_alerter(self) -> Agent:
        return Agent(
            config=self.agents_config['crisis_alerter_agent'],
            tools=[send_crisis_alert_email],
            llm=self.llm,
            verbose=True
        )

    @task
    def alert_task(self) -> Task:
        return Task(
            config=self.tasks_config['crisis_alert_task'],
            agent=self.crisis_alerter(),
        )

    @crew
    def crew(self) -> Crew:
        return Crew(
            agents=[self.crisis_alerter()],
            tasks=[self.alert_task()],
            process=Process.sequential,
            verbose=2
        )


# This is the final, corrected function that accepts all required parameters
def run_crew(crisis_message: str, session_id: str, emotion: str):
    """Kicks off the crisis alert crew with all necessary information."""
    inputs = {
        "crisis_message": crisis_message,
        "session_id": session_id,
        "emotion": emotion,
    }

    try:
        print("\n--- [ALERT THREAD STARTED] ---")
        print(f"Kicking off Crisis Alert Crew with inputs: {inputs}")
        CrisisAlertCrew().crew().kickoff(inputs=inputs)
        print("--- [ALERT THREAD FINISHED] --- \n")
    except Exception as e:
        print("\n--- [CRITICAL ERROR in Alert Thread] ---")
        print(f"An error occurred while running the Crisis Alert Crew: {e}")
        print("--- [END OF ERROR] ---\n")

