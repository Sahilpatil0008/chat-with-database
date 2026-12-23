---
title: Chat with your database
emoji: 📊
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 8501
pinned: false
short_description: Ask a database questions in plain English, no API key
---

# Chat with your database

Ask questions in plain English and get answers from real, read-only SQL queries on a made-up online shop.

Common questions are answered instantly by built-in rules. Anything else goes to Qwen3.5 4B, an open-weight model that runs inside this Space. No API key is used.

- The first unusual question after the Space wakes up can take a few minutes, because the model has to load. One model answer is generated at a time.
- Answers from the trained model are labelled. They can be wrong, so check the SQL tab.
- Conversations are stored on the server until the Space restarts. Do not type anything private.
