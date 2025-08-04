from ibm_watsonx_ai.foundation_models import ModelInference
from ibm_watsonx_ai import Credentials
import os
from docling.document_converter import DocumentConverter
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("WATSONX_APIKEY")
PROJECT_ID = os.getenv("WATSONX_PROJECT_ID")  # Set this in your .env or manually
REGION = "us-south"

credentials = Credentials(api_key=API_KEY, url=f"https://us-south.ml.cloud.ibm.com")

source = "generic_resume_example.pdf"
converter = DocumentConverter()
result = converter.convert(source)
text = result.document.export_to_markdown()
#print(text)

prompt = f"""
You are an information extractor.

From the following resume text, extract and return only the user's skills formatted in English as a list with each skill formatted as a Python string. Do not include any explanation or commentary.

{text}

You should return ONLY a list similar to ["Python", "Presentations", "Communication", "Github"].
"""

parameters = {
    "decoding_method": "greedy", 
    "temperature": 0.2,
    "max_new_tokens": 512,
    "repetition_penalty": 1.1
}

model = ModelInference(
    model_id="meta-llama/llama-3-3-70b-instruct",
    params=parameters,
    credentials=credentials,
    project_id=PROJECT_ID
)

response = model.generate_text(
    prompt=prompt
)

print(response)