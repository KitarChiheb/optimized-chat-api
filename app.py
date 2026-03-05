"""Entry point that ties streaming and caching together for the learning demo."""

from __future__ import annotations

from typing import Set

from cache import InMemoryCache
from llm_client import LLMClient

EXIT_COMMANDS: Set[str] = {"exit", "quit"}


def display_intro() -> None:
    """Print friendly instructions for the interactive loop.

    Returns:
        None. The function only writes guidance to stdout for the learner.
    """
    print("\nWelcome to optimized-chat-api!")
    print("Ask the model anything, or type 'exit' to quit.")
    print("The program shows whether each answer comes from the cache.\n")


def process_prompt(prompt: str, client: LLMClient, cache: InMemoryCache) -> None:
    """Handle a single prompt by checking the cache and possibly streaming.

    Args:
        prompt: User provided instruction that the model should answer.
        client: Configured LLM client that knows how to talk to OpenRouter.
        cache: Cache instance that stores full responses for later reuse.

    Returns:
        None. All user-facing information is printed directly to the console.
    """
    cached_response = cache.get(client.model, client.temperature, prompt)

    if cached_response is not None:
        print("[CACHE HIT] Returned a stored response instantly.\n")
        print(cached_response)
        return

    print("[CACHE MISS] Streaming a fresh answer from the model...\n")

    tokens: list[str] = []
    try:
        for token in client.stream_prompt(prompt):
            # flush=True pushes each token to the terminal immediately so beginners
            # can literally see the streaming behavior they just implemented.
            print(token, end="", flush=True)
            tokens.append(token)  # Keep tokens so we can cache only after the stream ends.
    except RuntimeError as error:
        print(f"\nEncountered a recoverable error: {error}\n")
        return
    except Exception as error:  # pragma: no cover - defensive layer for unexpected SDK quirks
        print(f"\nUnexpected streaming error: {error}\n")
        return

    print("\n")  # Blank line separates the streamed answer from the next prompt nicely.

    full_response = "".join(tokens).strip()
    if not full_response:
        # Without text there is nothing to cache, so we simply stop here.
        print("The model returned an empty response, so nothing was cached.\n")
        return

    cache.set(client.model, client.temperature, prompt, full_response)
    print("Saved the new answer in the cache for the next identical request.\n")


def main() -> None:
    """Run the terminal chat loop until the user quits.

    Returns:
        None. The function blocks in a loop until an exit signal or command arrives.
    """
    try:
        client = LLMClient()
    except ValueError as error:
        print(f"Configuration error: {error}")
        return

    cache = InMemoryCache()

    display_intro()

    while True:
        try:
            # strip() prevents caching accidental whitespace-only prompts.
            prompt = input("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nSession ended. Goodbye!")
            break

        if not prompt:
            print("Please enter a question or type 'exit'.\n")
            continue

        if prompt.lower() in EXIT_COMMANDS:
            print("Goodbye! Thanks for exploring caching and streaming.")
            break

        process_prompt(prompt, client, cache)


if __name__ == "__main__":
    main()
