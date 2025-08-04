import os
import requests
from dotenv import load_dotenv
from docling.document_converter import DocumentConverter

load_dotenv()

API_KEY = os.getenv("WATSONX_APIKEY")
PROJECT_ID = os.getenv("WATSONX_PROJECT_ID")
REGION = "us-south"
MODEL_ID = "meta-llama/llama-3-3-70b-instruct"

iam_token_url = "https://iam.cloud.ibm.com/identity/token"
token_resp = requests.post(
    iam_token_url,
    data={
        "apikey": API_KEY,
        "grant_type": "urn:ibm:params:oauth:grant-type:apikey"
    },
    headers={"Content-Type": "application/x-www-form-urlencoded"}
)
iam_token = token_resp.json()["access_token"]

source = "generic_resume_example.pdf"
converter = DocumentConverter()
result = converter.convert(source)
text = result.document.export_to_markdown()

prompt = f"""
You are an information extractor.

From the following resume text, extract and return only the user's skills formatted in English as a list with each skill formatted as a Python string. Do not include any explanation or commentary.

{text}

You should return ONLY a list similar to ["Python", "Presentations", "Communication", "Github"].
"""

endpoint = f"https://{REGION}.ml.cloud.ibm.com/ml/v1/text/generation?version=2024-05-01"

payload = {
    "model_id": MODEL_ID,
    "input": prompt,
    "parameters": {
        "decoding_method": "greedy", 
        "temperature": 0.2,
        "max_new_tokens": 512,
        "repetition_penalty": 1.1
    },
    "project_id": PROJECT_ID
}

headers = {
    "Authorization": f"Bearer {iam_token}",
    "Content-Type": "application/json"
}

response = requests.post(endpoint, json=payload, headers=headers)

print(response.json()["results"][0]["generated_text"].strip())
