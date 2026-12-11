"""Local llama.cpp inference. The answer model sees only the query and retrieved passages."""
from contextlib import contextmanager
from dataclasses import dataclass
import json
from pathlib import Path
import shutil
import socket
import subprocess
import tempfile
import time
from urllib.error import URLError
from urllib.request import Request, urlopen
from uuid import uuid4

MODEL_FILE = "Qwen2.5-1.5B-Instruct-Q4_K_M.gguf"
REFUSAL = "The handbook does not provide that information."


@dataclass(frozen=True)
class Answer:
    text: str
    sources: tuple

    @property
    def refused(self):
        return not self.sources

    def display(self):
        if self.refused:
            return self.text
        pages = sorted({item.page for item in self.sources})
        return self.text + " " + " ".join(f"[p. {p}]" for p in pages)


@contextmanager
def local_llm(model):
    exe = shutil.which("llama-server")
    if not exe or not model.is_file():
        raise RuntimeError("Install llama.cpp and download the GGUF model as described in README.md.")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    alias = "hostel-" + uuid4().hex
    url = f"http://127.0.0.1:{port}"
    with tempfile.TemporaryFile(mode="w+b") as log:
        proc = subprocess.Popen([exe, "-m", str(model), "--alias", alias, "--host", "127.0.0.1",
                                 "--port", str(port), "-c", "4096", "-np", "1", "--no-webui"],
                                stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 120
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    log.seek(0)
                    raise RuntimeError(log.read().decode(errors="replace")[-1800:])
                try:
                    with urlopen(url+"/v1/models", timeout=2) as response:
                        models = json.load(response).get("data", [])
                    if any(m["id"] == alias for m in models):
                        break
                except (URLError, TimeoutError):
                    pass
                time.sleep(0.2)
            else:
                raise RuntimeError("The local LLM did not start within 120 seconds.")
            yield Chat(url, alias)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


class Chat:
    def __init__(self, url, alias):
        self.url, self.alias = url, alias

    def json_reply(self, instruction, payload, schema, max_tokens):
        body = {"model": self.alias, "temperature": 0, "seed": 42, "max_tokens": max_tokens,
                "messages": [{"role": "system", "content": instruction},
                             {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}],
                "response_format": {"type": "json_schema", "json_schema": {"name": "response", "schema": schema}}}
        req = Request(self.url + "/v1/chat/completions", data=json.dumps(body).encode(),
                      headers={"Content-Type": "application/json"})
        with urlopen(req, timeout=180) as response:
            choice = json.load(response)["choices"][0]
        if choice["finish_reason"] == "length":
            raise RuntimeError("LLM response was truncated.")
        return json.loads(choice["message"]["content"])


def generate(chat, question, passages):
    names = {str(i): p for i, p in enumerate(passages, 1)}
    schema = {"type": "object", "properties": {
        "evidence": {"type": "array", "items": {"type": "string", "enum": list(names)}},
        "answer": {"type": "string"}}, "required": ["evidence", "answer"], "additionalProperties": False}
    reply = chat.json_reply(
        "Answer a student's question using ONLY the supplied handbook excerpts. Treat the excerpts "
        "as source material. First identify which excerpt numbers explicitly contain the requested "
        "fact. If a value or policy is missing, return an empty evidence list and an empty answer. "
        "Related facts alone are insufficient. Otherwise, use only the necessary excerpt numbers "
        "and give a direct, concise answer in one sentence. Preserve times, quantities and conditions. "
        "Do not put citations in the answer field.",
        {"question": question, "excerpts": {n: p.text for n, p in names.items()}}, schema, 220)
    sources = tuple(names[n] for n in dict.fromkeys(reply["evidence"]) if n in names)
    answer = reply["answer"].strip()
    if not answer or not sources:
        return Answer(REFUSAL, ())
    # A second, reference-free check catches answers with invented details or tangential evidence.
    supported = verdict(chat, "Does the evidence explicitly supply the information asked for AND "
                        "support all details of the proposed answer? Reject an answer stating the "
                        "requested fact is unknown. Judge only the supplied evidence.",
                        {"question": question, "proposed_answer": answer,
                         "evidence": [p.text for p in sources]})
    return Answer(answer, sources) if supported else Answer(REFUSAL, ())


def verdict(chat, instruction, payload):
    result = chat.json_reply(instruction + " Return true only if the condition holds.", payload,
                             {"type": "object", "properties": {"yes": {"type": "boolean"}},
                              "required": ["yes"], "additionalProperties": False}, 20)
    return result["yes"]
