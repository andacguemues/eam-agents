from fastapi import FastAPI

app = FastAPI(title="Hello Agent")

@app.get("/health")
def health():
    return {"status": "ok"}

@app.get("/hello")
def hello():
    return {"message": "Hello from my first agent!"}
