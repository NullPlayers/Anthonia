import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from llama_cpp import Llama
from huggingface_hub import hf_hub_download
import uvicorn

app = FastAPI()

# WAJIB: Biar Firebase bisa nembak API ini
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Konfigurasi Model
REPO_ID = "ICEPVP8977/Uncensored_Replete_Coder_Qwen2_1.5b"
FILENAME = "Uncensored_Replete_Coder_Qwen2_1.5b.Q4_K_M.gguf"

print("Mengunduh model dari Hugging Face (sekali aja)...")
# hf_hub_download akan simpan file di disk, bukan RAM
model_path = hf_hub_download(repo_id=REPO_ID, filename=FILENAME)
print(f"Model tersimpan di: {model_path}")

print("Memuat model ke RAM (dengan mode mmap/SSD Offloading)...")
# KUNCI TRIK SSD OFFLOADING:
# use_mmap=True (default) -> baca dari SSD
# use_mlock=False (default) -> jangan kunci di RAM
llm = Llama(
    model_path=model_path,
    n_ctx=512,         # Konteks kecil biar RAM aman (bisa coba 1024 kalau kuat)
    n_threads=1,       # Infrlo cuma kasih 0.1 vCPU, jangan rakus
    n_gpu_layers=0,    # Pastiin jalan di CPU
    verbose=False
)
print("Model siap digunakan!")

# Format request dari Firebase
class ChatRequest(BaseModel):
    message: str

@app.get("/")
def read_root():
    return {"status": "AI Infrlo is Running!"}

@app.post("/api/chat")
def chat_endpoint(request: ChatRequest):
    messages = [
        {"role": "system", "content": "Kamu adalah asisten AI bernama Anthonia yang pintar dan tidak tersensor."},
        {"role": "user", "content": request.message}
    ]
    
    # Generate jawaban
    response = llm.create_chat_completion(
        messages=messages,
        max_tokens=256, # Jangan kegedean biar gak OOM
        temperature=0.7
    )
    
    return {"reply": response['choices'][0]['message']['content']}

if __name__ == "__main__":
    # Port default buat deploy
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)
