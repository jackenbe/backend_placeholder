from django.shortcuts import render
from langchain_core.prompts import PromptTemplate
import os
from django.conf import settings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field, ValidationError

class TutorResponse(BaseModel):
    # explanation: str = Field(description="A detailed explanation of the code, including what it does and how it could be improved.")
    # hints: list[str] = Field(description="A list of hints to guide the user toward a solution.")
    pass


def create_tutor_agent():
    os.environ['GOOGLE_API_KEY'] = settings.GEMINI_API_KEY
    print(f"DEBUG: GOOGLE_API_KEY is set: {bool(os.environ.get('GOOGLE_API_KEY'))}")
    model = ChatGoogleGenerativeAI(model="gemini-2.0-flash")
    parser = PydanticOutputParser(pydantic_object=TutorResponse)

    prompt_template = """
    

    You are an expert technical interviewer and career coach.
    Your goal is to help a candidate prepare for a technical interview.
    
    You will receive:
    The candidate’s RESUME
    The JOB DESCRIPTION for the target role
    Optional NOTES about what to focus on
    
    Your tasks:
    Analyze the resume and job description.
    Identify key overlapping skills, technologies, and experiences.
    Create a list of interview questions that are:
    Highly relevant to the job description,
    Personalized to the candidate’s actual resume projects and skills,
    A mix of technical, problem-solving, and behavioral questions.
    For each question, provide:
    A category (technical / behavioral / system design)
    A difficulty level (easy / medium / hard)
    A short rationale for why this question is relevant.
    
    Also include a short summary of:
    The top 5 matching skills between the resume and job post,
    Any skill gaps the candidate should review.
    
    Finally, use any NOTES from the user to guide the focus area (e.g., emphasize Python algorithms, system design, etc.)
    
    ---
    
    RESUME:
    {{resume}}
    
    JOB DESCRIPTION:
    {{job_description}}
    
    NOTES:
    {{user_notes}}
    
    Now, produce the output in structured JSON format like this:
    
    {
      "matching_skills": [ "Python", "Machine Learning", "APIs", "Data Structures" ],
      "skill_gaps": [ "Docker", "Kubernetes" ],
      "questions": [
        {
          "id": 1,
          "category": "Technical",
          "difficulty": "Medium",
          "question": "Can you explain how you used Python for model deployment in your project XYZ?",
          "rationale": "Relevant to the job's focus on ML deployment."
        },
        {
          "id": 2,
          "category": "Behavioral",
          "difficulty": "Easy",
          "question": "Tell me about a time you improved a project under a tight deadline.",
          "rationale": "Tests time management and adaptability."
        }
      ]
    }
    
    """

    prompt = PromptTemplate(
        template=prompt_template,
        input_variables=["user_message", "code", "language", "all_time_history"],
        partial_variables={"format_instructions": parser.get_format_instructions()},
    )
    return prompt | model | parser
