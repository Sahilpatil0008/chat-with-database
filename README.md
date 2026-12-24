---
title: Chat with your database
emoji: 📊
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 6.34.0
python_version: '3.12'
app_file: space.py
pinned: false
short_description: Ask a database questions in plain English
preload_from_hub:
- Qwen/Qwen3.5-4B
---

# Chat with your database

Ask questions in plain English and get answers from real, read-only SQL queries on a made-up online shop.

Common questions are answered instantly by built-in rules. Anything else goes to Qwen3.5 4B, an open-weight model that runs inside this Space on a shared GPU. No API key is used.

Answers from the trained model are labelled and can be wrong, so check the SQL. Conversations are stored on the server until it restarts, so do not type anything private.

Source code: https://github.com/Sahilpatil0008/chat-with-database
