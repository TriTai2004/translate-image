import os
from dotenv import load_dotenv

# Load environment variables from the local .env file.
# This lets the app keep secrets/configuration out of source code.
load_dotenv()

# Read the OpenAI API key from the environment.
# Other modules import this value to create the OpenAI client.
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# Fail fast if the key is missing.
# This prevents the app from starting in a broken state and makes the error clear early.
if not OPENAI_API_KEY:
    raise ValueError("Missing OPENAI_API_KEY in .env")
