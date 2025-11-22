from dotenv import load_dotenv
import os
from openai import OpenAI

load_dotenv()
key = os.getenv('OPENAI_API_KEY')
if not key:
    print('NO_KEY')
    raise SystemExit(1)

client = OpenAI(api_key=key)
try:
    # harmless, inexpensive check
    models = client.models.list()
    count = len(models.data) if hasattr(models, 'data') else 'unknown'
    print('OK', count)
except Exception as e:
    # Print only that the call failed and the exception type/message, but never the key
    print('ERROR', str(e))
    raise SystemExit(2)
