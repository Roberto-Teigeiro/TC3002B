import secrets
import threading
import uvicorn
import httpx
from fastapi import FastAPI, Request, HTTPException, Depends
from fastapi.responses import Response
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
## Modelo local corria en un docker container de vllm, por lo que hacemos port forward para acceder y correr el benchmark desde donde sea
VLLM_BASE = "http://localhost:8000"
PROXY_PORT = 8001

# Generate a strong random API key (store this securely)
API_KEY = secrets.token_urlsafe(32)
print(f"Your API key: {API_KEY}")

app = FastAPI()
security = HTTPBearer()

async def verify_key(creds: HTTPAuthorizationCredentials = Depends(security)):
    if creds.credentials != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API key")
    return creds.credentials

@app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH", "OPTIONS", "HEAD"])
async def proxy(request: Request, path: str, _: str = Depends(verify_key)):
    url = f"{VLLM_BASE}/{path}"
    # Strip our auth header; forward everything else
    forward_headers = {
        k: v for k, v in request.headers.items()
        if k.lower() not in ("authorization", "host")
    }
    async with httpx.AsyncClient() as client:
        resp = await client.request(
            method=request.method,
            url=url,
            headers=forward_headers,
            content=await request.body(),
            params=request.query_params,
        )
    return Response(
        content=resp.content,
        status_code=resp.status_code,
        headers={k: v for k, v in resp.headers.items() if k.lower() != "transfer-encoding"},
    )

thread = threading.Thread(
    target=uvicorn.run,
    kwargs={"app": app, "host": "0.0.0.0", "port": PROXY_PORT, "log_level": "warning"},
    daemon=True,
)
thread.start()
print(f"Auth proxy running on port {PROXY_PORT} -> {VLLM_BASE}")
from pyngrok import ngrok, conf

# If you haven't authenticated yet, set your ngrok authtoken once:
conf.get_default().auth_token = "34iesz3PT7f3qYqHz2CeOmGEZt3_qwuxStwUr5suPaQKrF8k"
# Get a free token at https://dashboard.ngrok.com/get-started/your-authtoken

tunnel = ngrok.connect(PROXY_PORT, "http")
public_url = tunnel.public_url
print(f"\nPublic URL : {public_url}")
print(f"API Key    : {API_KEY}")
print(f"\nUse in your client:")
print(f'  client = OpenAI(base_url="{public_url}/v1", api_key="{API_KEY}")')
