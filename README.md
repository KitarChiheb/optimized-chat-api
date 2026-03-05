# optimized-chat-api

## What this project does (Day 10 focus)
This tiny terminal app shows how token streaming and response caching work together when calling OpenRouter's `arcee-ai/trinity-large-preview:free` model. You will see live tokens print out, then a cached response instantly on repeat questions. The goal is to reinforce Day 10 concepts: streaming keeps latency low, while caching prevents repeated spending.

## Architecture overview
```
+-------------------+
|      app.py       |
| Input loop        |
| Cache orchestration|
+---------+---------+
          |
          v
+-------------------+        +-------------------+
|   cache.py        |<------>|   llm_client.py   |
| InMemoryCache     |        | OpenAI SDK wrapper|
| TTL + store logic |        | Streams tokens    |
+-------------------+        +-------------------+
```

## How to install and run
1. Create a virtual environment (recommended):
   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Create a `.env` file in the project root with your key:
   ```
   OPENROUTER_API_KEY=sk-your-key-here
   ```
4. Run the chat loop:
   ```bash
   python app.py
   ```

## Example output (showing cache miss then hit)
```
Welcome to optimized-chat-api!
Ask the model anything, or type 'exit' to quit.
The program shows whether each answer comes from the cache.

You> What is token streaming?
[CACHE MISS] Streaming a fresh answer from the model...
Token streaming lets the model send small chunks as soon as they are ready...
Saved the new answer in the cache for the next identical request.

You> What is token streaming?
[CACHE HIT] Returned a stored response instantly.
Token streaming lets the model send small chunks as soon as they are ready...
```

## Cache-aside pattern explained in three sentences
With cache-aside, the application checks the cache before asking the slower data source. If the cache is empty, the app fetches the data, stores it, and then returns it to the caller. Later requests reuse the cached value until it expires, which keeps the hot path fast.
