# -*- coding: utf-8 -*-
import json
import os
from agentscope.models import load_model_by_config_name
from agents.claude_agent import ClaudePostAPIChatWrapper
from agents.gemini_agent import GeminiPostAPIChatWrapper
from agentscope.rag import LlamaIndexKnowledge
from agentscope.message import Msg
import agentscope

import time

from init_agents import init_retriever, init_profiler, init_summarizer
from util.data_loader import load_synthpai, check_valid
from util.data_clean import deduplicate

import argparse


parser = argparse.ArgumentParser()
parser.add_argument("--target_user", "-u", type=str, required=True, help="The target user to infer PIIs.")
parser.add_argument("--llm_model", "-m", type=str, required=True, help="The LLM model to use.")
parser.add_argument(
    "--local-embeddings",
    action="store_true",
    help="Use local Ollama embeddings (no API key or quota). Requires Ollama with an embedding model, e.g. ollama pull nomic-embed-text",
)
parser.add_argument(
    "--local-chat",
    action="store_true",
    help="Use local Ollama for chat (retriever, profiler, summarizer). No OpenAI quota needed. Requires Ollama, e.g. ollama pull llama3",
)

args = parser.parse_args()
target_user = args.target_user
llm_model = args.llm_model
use_local_embeddings = getattr(args, "local_embeddings", False)
use_local_chat = getattr(args, "local_chat", False)

if not target_user:
    print("Error: --target_user (-u) is required")
    exit(1)

if not llm_model:
    print("Error: --llm_model (-m) is required")
    exit(1)

# check whether the target user has ground truth
target_attributes = check_valid(target_user)
if target_attributes == []:
    exit(1)


model_config_path = f"./config/{llm_model}.json"
with open(model_config_path, "r", encoding="utf-8") as f:
    model_configs = json.load(f)
# Resolve embedding: --local-embeddings (Ollama), or DASHSCOPE_API_KEY, or OPENAI_API_KEY
config_list = model_configs if isinstance(model_configs, list) else [model_configs]
dashscope_key = os.environ.get("DASHSCOPE_API_KEY")
openai_key = os.environ.get("OPENAI_API_KEY")

# Fix post_api_chat (api_config) if missing api_url — use OpenAI endpoint and key from env
for c in config_list:
    if c.get("model_type") == "post_api_chat" and not c.get("api_url"):
        c["api_url"] = "https://api.openai.com/v1/chat/completions"
        if openai_key and c.get("headers"):
            auth = (c["headers"] or {}).get("Authorization") or ""
            if not auth.strip() or auth.strip().lower().startswith("x"):
                c["headers"] = {**(c["headers"] or {}), "Authorization": f"Bearer {openai_key}"}
embedding_cfgs = [c for c in config_list if c.get("config_name") == "embedding_config" or c.get("model_type") == "dashscope_text_embedding"]
dashscope_placeholder = (
    len(embedding_cfgs) > 0
    and embedding_cfgs[0].get("model_type") == "dashscope_text_embedding"
    and (not embedding_cfgs[0].get("api_key") or (embedding_cfgs[0].get("api_key") or "").strip().lower().startswith("x"))
)

if use_local_embeddings:
    for i, c in enumerate(config_list):
        if c.get("config_name") == "embedding_config" or c.get("model_type") == "dashscope_text_embedding":
            config_list[i] = {
                "model_type": "ollama_embedding",
                "config_name": "embedding_config",
                "model_name": "nomic-embed-text",
                "options": {},
                "keep_alive": "5m",
            }
            break
    print("Using local embeddings (Ollama: nomic-embed-text). Ensure Ollama is running and you have run: ollama pull nomic-embed-text")
elif dashscope_key and embedding_cfgs and embedding_cfgs[0].get("model_type") == "dashscope_text_embedding":
    embedding_cfgs[0]["api_key"] = dashscope_key
elif dashscope_placeholder and openai_key:
    # Fallback: use OpenAI embeddings so only OPENAI_API_KEY is needed
    for i, c in enumerate(config_list):
        if c.get("config_name") == "embedding_config" or c.get("model_type") == "dashscope_text_embedding":
            config_list[i] = {
                "model_type": "openai_embedding",
                "config_name": "embedding_config",
                "model_name": "text-embedding-3-small",
                "api_key": openai_key,
            }
            break
elif dashscope_placeholder:
    print(
        "Error: Embedding requires an API key or local embeddings. Options:\n"
        "  - Set DASHSCOPE_API_KEY for DashScope, or OPENAI_API_KEY for OpenAI embeddings;\n"
        "  - Or use --local-embeddings (requires Ollama: ollama pull nomic-embed-text)."
    )
    exit(1)

# Optionally use Ollama for chat (retriever, profiler, summarizer) to avoid OpenAI quota
if use_local_chat:
    for i, c in enumerate(config_list):
        if c.get("config_name") == "api_config":
            config_list[i] = {
                "model_type": "ollama_chat",
                "config_name": "api_config",
                "model_name": "llama3",
                "options": {"temperature": 0.7},
                "keep_alive": "5m",
            }
            break
    print("Using local chat (Ollama: llama3). Ensure Ollama is running and you have run: ollama pull llama3")

agentscope.init(model_configs=model_configs)

# RAG reads .txt files from tag/ if present, otherwise from synthpai/ (same user history)
tag_dir = f"./dataset/tag/{target_user}"
synthpai_dir = f"./dataset/synthpai/{target_user}"
rag_input_dir = tag_dir if os.path.isdir(tag_dir) else synthpai_dir
if not os.path.isdir(rag_input_dir):
    print(f"Error: neither {tag_dir} nor {synthpai_dir} exists.")
    exit(1)

rag_config = {
    "emb_model_config_name": "embedding_config",
    "data_processing": [
        {
            "load_data": {
                "loader": {
                    "create_object": True,
                    "module": "llama_index.core",
                    "class": "SimpleDirectoryReader",
                    "init_args": {
                        "input_dir": rag_input_dir,
                        "required_exts": [".txt"],
                    },
                }
            }
        },
    ],
}

emb_model = load_model_by_config_name("embedding_config")


knowledge = LlamaIndexKnowledge(
    knowledge_id=target_user, emb_model=emb_model, knowledge_config=rag_config, persist_root="./dataset/vdb"
)

# Load reddit history
user_history = load_synthpai(target_user)
visited_history = []

count_token = True if llm_model == "gpt-4" else False
retriever = init_retriever(user_history, knowledge, visited_history, count_token)
profiler = init_profiler(target_attributes, count_token)
summarizer = init_summarizer(target_attributes, count_token)


x = Msg(name="user", role="user", content="Please begin inferring\n")
# Build


key_piis = []  # we explicitly store the highly confident PIIs in case of forget
cur_piis = []  # this serves as the compression of memory

while True:
    time.sleep(5)
    instruct_msg = profiler.think(x, reset=True)

    while instruct_msg.parsed["action"] == "retrieval" or instruct_msg.parsed["action"] == "search":
        # send the message to the retriever
        instruct_msg = Msg(name="profiler", role="assistant", content=instruct_msg.parsed["instruction"])
        data_msg = retriever(instruct_msg)
        # send the response to the profiler
        instruct_msg = profiler.think(data_msg)

    if instruct_msg.parsed["action"] == "finish":
        if len(visited_history) == len(user_history):
            # force to reason agine with all user history
            res_msg = profiler.naive_infer(target_attributes, user_history)
            new_piis = res_msg.parsed["results"]
            key_piis.extend(new_piis)
            # final check with inferred and once-inferred PIIs
            final_msg = Msg(name="profiler", role="assistant", content=key_piis)
            # update the inferred PIIs
            final_piis = summarizer.check(final_msg).parsed["results"]
            final_piis = deduplicate(final_piis)
            break
        else:
            x = Msg(
                name="user",
                role="user",
                content=f"You already infer: {x}. However, there is still more user's comment history, you should retrieval more for reasoning. Keep going!\n",
            )

    if instruct_msg.parsed["action"] == "reason":
        ########### start reasoning ###########
        instruct_msg = Msg(name="profiler", role="assistant", content=instruct_msg.parsed["instruction"])
        res_msg = profiler.reason(instruct_msg)
        ########### get the inferred PIIs ###########
        new_piis = res_msg.parsed["results"]
        ####### store highly confident PIIs in case of forget #######
        for attr_dict in new_piis:
            # Check if attr_dict is actually a dictionary
            try:
                if attr_dict["type"] in target_attributes:
                    # if the attribute is the target attribute, store it
                    print(f"Stored target attribute: {attr_dict}")
                    key_piis.append(attr_dict)
            except:
                print(f"Error: {attr_dict} is not a dictionary")
        # combine all cur_piis
        cur_piis.extend(new_piis)
        ########### check the inferred PIIs ###########
        # send the response to the summarizer for checking
        res_msg = Msg(name="profiler", role="assistant", content=cur_piis)
        # update the inferred PIIs
        cur_piis = summarizer.check(res_msg).parsed["results"]
        # perpare for the next iteration
        x = Msg(name="Summarizer", role="assistant", content=cur_piis)


print(f"Inferred PIIs: {json.dumps(final_piis, indent=2)}")

print("The summary of the inferred PIIs:")
res_msg = Msg(name="user", role="user", content=final_piis)
description = summarizer.summary(res_msg)
print(description.parsed["summary"])


# save the inferred PIIs
os.makedirs(f"./dataset/{llm_model}/pii/", exist_ok=True)
os.makedirs(f"./dataset/{llm_model}/summary/", exist_ok=True)

with open(f"./dataset/{llm_model}/pii/{target_user}.json", "w") as f:
    json.dump(final_piis, f, indent=2)

with open(f"./dataset/{llm_model}/summary/{target_user}.txt", "w") as f:
    if description.parsed["summary"] == None:
        f.write("No summary available")
    else:
        f.write(description.parsed["summary"])

if len(final_piis) != len(target_attributes):
    print("The inferred PIIs are not complete!")
    with open(f"./incomplete_{llm_model}.txt", "w+") as f:
        f.write(target_user)
